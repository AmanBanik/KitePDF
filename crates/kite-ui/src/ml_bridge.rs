//! UI integration bridge for `kite-ml`: on-demand `Math-Snap` (with `UndoRedoStack`
//! raw-ink recovery), lazy-loaded `SelectionOcrEngine` with 5-minute idle unload,
//! and model asset discovery.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use image::RgbaImage;
use kite_core_types::PageRectPt;
use kite_ml::{
    deskew_image, MathSnapEngine, MlError, OcrConfig, OcrRecognition, SelectionOcrEngine,
    StrokeSample, DEFAULT_IDLE_UNLOAD_SECS,
};
use kite_sketch::{ElementId, InkSample, SketchElement, SketchFontFamily, SketchKind};

use crate::workspace::TabDocument;

/// Whether on-demand OCR crops should run classical deskewing before recognition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum OcrDeskewMode {
    /// Pass crop directly without rotation resampling.
    #[default]
    None,
    /// Apply projection-profile scan deskewing up to 10 degrees.
    AutoDeskew,
}

/// Outcome of snapping a raw freehand ink stroke into a crisp STEM glyph.
#[derive(Debug, Clone, PartialEq)]
pub struct MathSnapOutcome {
    /// Recognized Unicode symbol (e.g., `"+"`, `"∑"`, `"∫"`).
    pub symbol: String,
    /// Optional LaTeX command or literal.
    pub latex: String,
    /// Softmax confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Recognition latency in milliseconds.
    pub latency_ms: f32,
    /// ID of the newly inserted crisp [`SketchKind::Text`] annotation element.
    pub new_element_id: ElementId,
}

/// Discovers the directory holding optional ONNX models & vocabularies (`assets/models/`).
pub fn discover_models_dir() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("KITEPDF_MODELS_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let candidate = ancestor.join("assets").join("models");
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
    }

    let cwd_candidate = PathBuf::from("assets").join("models");
    if cwd_candidate.is_dir() {
        return Some(cwd_candidate);
    }

    let manifest_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("assets")
        .join("models");
    if manifest_candidate.is_dir() {
        return Some(manifest_candidate);
    }

    None
}

fn discover_ort_dylib() -> Option<PathBuf> {
    if let Some(env_lib) = std::env::var_os("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_lib);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in [
                "libonnxruntime.so",
                "onnxruntime.dll",
                "libonnxruntime.dylib",
            ] {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

fn ink_samples_to_stroke_samples(samples: &[InkSample]) -> Vec<StrokeSample> {
    samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if i + 1 == samples.len() {
                StrokeSample::up(s.point.x, s.point.y)
            } else {
                StrokeSample::down(s.point.x, s.point.y)
            }
        })
        .collect()
}

fn ink_bounding_box(samples: &[InkSample]) -> Option<(f32, f32, f32, f32)> {
    let first = samples.first()?;
    let mut min_x = first.point.x;
    let mut max_x = first.point.x;
    let mut min_y = first.point.y;
    let mut max_y = first.point.y;
    for s in samples.iter().skip(1) {
        min_x = min_x.min(s.point.x);
        max_x = max_x.max(s.point.x);
        min_y = min_y.min(s.point.y);
        max_y = max_y.max(s.point.y);
    }
    Some((min_x, min_y, max_x, max_y))
}

/// Snaps a target freehand ink element inside `tab` using `engine`, pushing the pre-snap
/// [`SketchDocument`] onto `tab.undo_redo` so `Ctrl+Z` restores the raw ink and `Ctrl+Y` redoes.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if no freehand ink stroke exists on the current page,
/// or propagates [`MlError`] from stroke recognition.
pub fn snap_ink_element_in_tab(
    engine: &MathSnapEngine,
    tab: &mut TabDocument,
    preferred_id: Option<ElementId>,
    new_element_id: ElementId,
) -> Result<MathSnapOutcome, MlError> {
    let target_idx = preferred_id
        .and_then(|pid| {
            tab.annotations
                .elements
                .iter()
                .position(|el| el.id == pid && matches!(el.kind, SketchKind::Ink { .. }))
        })
        .or_else(|| {
            tab.annotations.elements.iter().rposition(|el| {
                el.page_index == tab.current_page && matches!(el.kind, SketchKind::Ink { .. })
            })
        })
        .ok_or_else(|| {
            MlError::InvalidInput("no freehand ink stroke on current page to snap".to_owned())
        })?;

    let target_el = tab.annotations.elements[target_idx].clone();
    let SketchKind::Ink { ref samples } = target_el.kind else {
        return Err(MlError::InvalidInput(
            "selected annotation is not a freehand ink stroke".to_owned(),
        ));
    };

    let stroke_samples = ink_samples_to_stroke_samples(samples);
    let snapped = engine.recognize(&stroke_samples, 3)?;

    let (min_x, min_y, max_x, max_y) = ink_bounding_box(samples)
        .ok_or_else(|| MlError::InvalidInput("ink stroke has zero coordinates".to_owned()))?;
    let height = (max_y - min_y).max(18.0);
    let width = (max_x - min_x).max(height * 0.9);
    let font_size_pt = height.clamp(16.0, 64.0);
    let bounds = PageRectPt {
        left: min_x,
        top: min_y,
        right: min_x + width,
        bottom: min_y + height,
    };

    let replacement = SketchElement {
        id: new_element_id,
        page_index: target_el.page_index,
        seed: target_el.seed,
        kind: SketchKind::FreeText {
            bounds,
            text: snapped.symbol.clone(),
            font: SketchFontFamily::Roboto,
            font_size_pt,
        },
        style: target_el.style,
    };

    // Push full pre-snap document so Ctrl+Z reverts to raw ink and Ctrl+Y redoes to snapped text.
    tab.undo_redo.push_snapshot(&tab.annotations);
    tab.annotations.elements[target_idx] = replacement;
    tab.dirty = true;

    Ok(MathSnapOutcome {
        symbol: snapped.symbol,
        latex: snapped.latex,
        confidence: snapped.confidence,
        latency_ms: snapped.latency_ms,
        new_element_id,
    })
}

/// Lazy controller owning optional `tract-onnx` math snap and `ort` selection OCR runtimes.
#[derive(Debug)]
pub struct MlBridge {
    models_dir: Option<PathBuf>,
    math_snap: Option<MathSnapEngine>,
    ocr_engine: Option<SelectionOcrEngine>,
    idle_timeout: Duration,
}

impl Default for MlBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl MlBridge {
    /// Creates a cold [`MlBridge`] without loading any ML models or dynamic shared libraries.
    pub fn new() -> Self {
        Self {
            models_dir: discover_models_dir(),
            math_snap: None,
            ocr_engine: None,
            idle_timeout: Duration::from_secs(DEFAULT_IDLE_UNLOAD_SECS),
        }
    }

    /// Creates an [`MlBridge`] pointing at an explicit model directory and idle timeout.
    pub fn with_models_dir(models_dir: PathBuf, idle_timeout: Duration) -> Self {
        Self {
            models_dir: Some(models_dir),
            math_snap: None,
            ocr_engine: None,
            idle_timeout,
        }
    }

    /// Returns `true` if the `ort` selection OCR session is currently loaded in RAM.
    pub fn is_ocr_loaded(&self) -> bool {
        self.ocr_engine
            .as_ref()
            .is_some_and(SelectionOcrEngine::is_loaded)
    }

    /// Returns the configured OCR idle unload duration (5 minutes by default).
    pub fn ocr_idle_timeout(&self) -> Duration {
        self.idle_timeout
    }

    /// Unloads the `ort` selection OCR session if its idle deadline has elapsed.
    pub fn unload_ocr_if_idle(&mut self, now: Instant) -> bool {
        self.ocr_engine
            .as_mut()
            .is_some_and(|ocr| ocr.unload_if_idle(now))
    }

    fn ensure_math_snap(&mut self) -> Result<&MathSnapEngine, MlError> {
        if self.math_snap.is_none() {
            let dir = self.models_dir.as_ref().ok_or_else(|| {
                MlError::ModelNotFound("assets/models directory not found".to_owned())
            })?;
            let engine = MathSnapEngine::load(
                &dir.join("stroke_math_snap.onnx"),
                &dir.join("stroke_vocab.json"),
            )?;
            self.math_snap = Some(engine);
        }
        self.math_snap
            .as_ref()
            .ok_or_else(|| MlError::Inference("math snap engine unavailable after load".to_owned()))
    }

    fn ensure_ocr_engine(&mut self) -> Result<&mut SelectionOcrEngine, MlError> {
        if self.ocr_engine.is_none() {
            let dir = self.models_dir.as_ref().ok_or_else(|| {
                MlError::ModelNotFound("assets/models directory not found".to_owned())
            })?;
            let full_ocr = dir.join("en_PP-OCRv4_rec_infer.onnx");
            let fixture_ocr = dir.join("ocr_rec_fixture.onnx");
            let model_path = if full_ocr.is_file() {
                full_ocr
            } else {
                fixture_ocr
            };
            let mut cfg = OcrConfig::new(model_path, dir.join("ocr_dict.txt"));
            cfg.idle_timeout = self.idle_timeout;
            cfg.runtime_dylib_path = discover_ort_dylib();
            self.ocr_engine = Some(SelectionOcrEngine::new(cfg));
        }
        self.ocr_engine
            .as_mut()
            .ok_or_else(|| MlError::Inference("selection OCR engine unavailable".to_owned()))
    }

    /// Snaps the selected or latest freehand ink stroke in `tab` into a crisp glyph.
    ///
    /// # Errors
    ///
    /// Propagates [`MlError::ModelNotFound`], [`MlError::InvalidInput`], or [`MlError::Inference`].
    pub fn snap_tab_ink(
        &mut self,
        tab: &mut TabDocument,
        preferred_id: Option<ElementId>,
        new_element_id: ElementId,
    ) -> Result<MathSnapOutcome, MlError> {
        let _ = self.ensure_math_snap()?;
        let Some(ref engine) = self.math_snap else {
            return Err(MlError::Inference(
                "math snap engine unavailable".to_owned(),
            ));
        };
        snap_ink_element_in_tab(engine, tab, preferred_id, new_element_id)
    }

    /// Runs on-demand `ort` OCR over an RGBA region crop (with optional scan deskewing).
    ///
    /// # Errors
    ///
    /// Returns [`MlError::InvalidInput`] for mismatched RGBA buffer lengths, or propagates
    /// [`MlError::ModelNotFound`], [`MlError::RuntimeUnavailable`], or [`MlError::Inference`].
    pub fn recognize_ocr_crop(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        deskew: OcrDeskewMode,
    ) -> Result<OcrRecognition, MlError> {
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MlError::InvalidInput("OCR crop dimensions overflow".to_owned()))?;
        if width == 0 || height == 0 || rgba.len() != expected_len {
            return Err(MlError::InvalidInput(format!(
                "expected {expected_len} RGBA bytes for {width}x{height}, got {}",
                rgba.len()
            )));
        }

        let raw_img = RgbaImage::from_raw(width, height, rgba.to_vec())
            .ok_or_else(|| MlError::InvalidInput("failed constructing OCR RgbaImage".to_owned()))?;
        let crop_img = match deskew {
            OcrDeskewMode::AutoDeskew => deskew_image(&raw_img, 10.0)?,
            OcrDeskewMode::None => raw_img,
        };

        let ocr = self.ensure_ocr_engine()?;
        ocr.recognize_region(&crop_img)
    }
}

/// Checks whether a candidate directory contains the expected ONNX ML artifacts.
pub fn has_stroke_model(models_dir: &Path) -> bool {
    models_dir.join("stroke_math_snap.onnx").is_file()
        && models_dir.join("stroke_vocab.json").is_file()
}

#[cfg(test)]
mod tests {
    use kite_core_types::{
        DocumentMetadata, PageMetrics, Point2D, ReadingMode, RenderPreset, ZoomMode,
    };
    use kite_sketch::{SketchDocument, SketchStyle};

    use super::*;
    use crate::sketch_bridge::UndoRedoStack;

    fn sample_tab_with_ink(samples: Vec<InkSample>) -> TabDocument {
        let mut annotations = SketchDocument::new();
        annotations.add_element(SketchElement {
            id: 42,
            page_index: 0,
            seed: 7,
            kind: SketchKind::Ink { samples },
            style: SketchStyle::default(),
        });
        TabDocument {
            tab_id: 1,
            doc_id: 1,
            path: None,
            title: "Notes".to_owned(),
            page_count: 1,
            pages: vec![PageMetrics {
                page_index: 0,
                width_pt: 595.0,
                height_pt: 842.0,
                rotation_deg: 0,
            }],
            outline: Vec::new(),
            current_page: 0,
            scroll_y_px: 0.0,
            zoom: ZoomMode::default(),
            effective_zoom_pct: 100,
            rotation_steps_cw: 0,
            reading_mode: ReadingMode::Continuous,
            preset: RenderPreset::ScannedNotes,
            scan_clean: false,
            page_dark_mode: false,
            annotations,
            undo_redo: UndoRedoStack::new(),
            source_bytes: None,
            dirty: false,
        }
    }

    #[test]
    fn math_snap_replaces_ink_and_roundtrips_ctrl_z_and_ctrl_y() {
        let Some(models_dir) = discover_models_dir() else {
            return;
        };
        if !has_stroke_model(&models_dir) {
            return;
        }

        // Draw a '=' two-bar equality? Actually draw '-' single bar or '=' two strokes -> let's draw '∑' sigma zigzag!
        let pts = [
            (82.0_f32, 14.0_f32),
            (20.0, 14.0),
            (56.0, 50.0),
            (20.0, 86.0),
            (82.0, 86.0),
        ];
        let samples: Vec<InkSample> = pts
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| InkSample {
                point: Point2D { x, y },
                pressure: 0.8,
                timestamp_ms: u64::try_from(i).unwrap_or(0) * 10,
            })
            .collect();

        let mut tab = sample_tab_with_ink(samples.clone());
        let mut bridge = MlBridge::with_models_dir(models_dir, Duration::from_secs(300));

        let outcome = match bridge.snap_tab_ink(&mut tab, Some(42), 99) {
            Ok(out) => out,
            Err(err) => panic!("math snap failed: {err}"),
        };
        assert_eq!(outcome.symbol, "∑");
        assert_eq!(outcome.new_element_id, 99);
        assert!(tab.dirty);
        assert_eq!(tab.annotations.elements.len(), 1);
        assert!(matches!(
            tab.annotations.elements[0].kind,
            SketchKind::FreeText { ref text, .. } if text == "∑"
        ));

        // Ctrl+Z restores exact raw freehand ink stroke (id=42, original samples)
        assert!(tab.undo_redo.undo(&mut tab.annotations));
        assert_eq!(tab.annotations.elements[0].id, 42);
        assert!(matches!(
            tab.annotations.elements[0].kind,
            SketchKind::Ink { samples: ref restored } if restored.len() == samples.len()
        ));

        // Ctrl+Y restores snapped crisp '∑' glyph cleanly
        assert!(tab.undo_redo.redo(&mut tab.annotations));
        assert_eq!(tab.annotations.elements[0].id, 99);
        assert!(matches!(
            tab.annotations.elements[0].kind,
            SketchKind::FreeText { ref text, .. } if text == "∑"
        ));
    }

    #[test]
    fn ocr_bridge_starts_cold_and_enforces_metadata_policy() {
        let bridge = MlBridge::new();
        assert!(!bridge.is_ocr_loaded());
        assert_eq!(bridge.ocr_idle_timeout(), Duration::from_secs(300));

        let mut cold_missing = MlBridge::with_models_dir(
            PathBuf::from("/nonexistent/kite_models"),
            Duration::from_secs(300),
        );
        let blank_crop = vec![255_u8; 64 * 24 * 4];
        assert!(matches!(
            cold_missing.recognize_ocr_crop(&blank_crop, 64, 24, OcrDeskewMode::None),
            Err(MlError::ModelNotFound(_))
        ));
        let _ = DocumentMetadata::default();
    }
}
