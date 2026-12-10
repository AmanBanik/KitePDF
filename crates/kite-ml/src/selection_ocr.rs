//! On-demand, lazy-loaded `ort` (ONNX Runtime) selection OCR engine.
//!
//! Strictly avoids loading any model on startup or background pages. Initializes an
//! `ort::Session` only when the user explicitly requests OCR over a lassoed region and
//! drops the session after `idle_timeout` (5 minutes by default) to reclaim RAM.

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use image::imageops::{resize, FilterType};
use image::RgbaImage;
use ndarray::{Array4, ArrayViewD};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use tracing::{debug, info};

use crate::MlError;

/// Default idle duration (`5 minutes`) before dropping the selection OCR session.
pub const DEFAULT_IDLE_UNLOAD_SECS: u64 = 300;

const OCR_TARGET_HEIGHT: u32 = 48;
const OCR_MIN_WIDTH: u32 = 32;
const OCR_MAX_WIDTH: u32 = 1024;
const MAX_OCR_MODEL_BYTES: u64 = 40 * 1024 * 1024;

/// Configuration for lazy-loaded selection OCR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrConfig {
    /// Path to the ONNX recognition model (e.g., `en_PP-OCRv4_rec_infer.onnx`).
    pub model_path: PathBuf,
    /// Path to the line-delimited character dictionary (`ocr_dict.txt`).
    pub dict_path: PathBuf,
    /// Optional explicit path to the dynamically loaded ONNX Runtime library (`libonnxruntime.so` / `onnxruntime.dll`).
    pub runtime_dylib_path: Option<PathBuf>,
    /// Idle period after the last OCR call before freeing the `ort::Session`.
    pub idle_timeout: Duration,
    /// Intra-op CPU thread limit (`1..=4`).
    pub intra_threads: usize,
}

impl OcrConfig {
    /// Creates an [`OcrConfig`] with the standard 5-minute idle unload policy.
    pub fn new(model_path: PathBuf, dict_path: PathBuf) -> Self {
        Self {
            model_path,
            dict_path,
            runtime_dylib_path: None,
            idle_timeout: Duration::from_secs(DEFAULT_IDLE_UNLOAD_SECS),
            intra_threads: 2,
        }
    }
}

/// Text recognized from a user-selected PDF crop.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrRecognition {
    /// Decoded UTF-8 text string.
    pub text: String,
    /// Mean softmax confidence across emitted characters in `[0.0, 1.0]`.
    pub confidence: f32,
    /// End-to-end preprocessing + inference duration in milliseconds.
    pub latency_ms: f32,
    /// `true` if this call triggered lazy ONNX Runtime session initialization.
    pub model_was_cold_loaded: bool,
}

/// Lazy-loaded ONNX Runtime selection OCR controller with deterministic idle unloading.
#[derive(Debug)]
pub struct SelectionOcrEngine {
    config: OcrConfig,
    env: Option<Environment>,
    session: Option<Session>,
    dict: Vec<String>,
    last_used: Option<Instant>,
}

impl SelectionOcrEngine {
    /// Constructs a cold [`SelectionOcrEngine`] without loading `ort` or reading model weights.
    pub fn new(config: OcrConfig) -> Self {
        Self {
            config,
            env: None,
            session: None,
            dict: Vec::new(),
            last_used: None,
        }
    }

    /// Returns `true` if the underlying `ort::Session` is currently loaded in RAM.
    pub fn is_loaded(&self) -> bool {
        self.session.is_some()
    }

    /// Returns the timestamp of the last completed recognition, if active.
    pub fn last_used_at(&self) -> Option<Instant> {
        self.last_used
    }

    /// Immediately drops the loaded `ort::Session` (if any) to release native memory.
    pub fn unload(&mut self) -> bool {
        let was_loaded = self.session.take().is_some();
        self.last_used = None;
        if was_loaded {
            info!("unloaded selection OCR session from RAM");
        }
        was_loaded
    }

    /// Drops the loaded `ort::Session` when `now - last_used >= idle_timeout`.
    pub fn unload_if_idle(&mut self, now: Instant) -> bool {
        let Some(last) = self.last_used else {
            return false;
        };
        if now.saturating_duration_since(last) >= self.config.idle_timeout {
            return self.unload();
        }
        false
    }

    fn build_environment(&mut self) -> Result<Environment, MlError> {
        if let Some(ref existing) = self.env {
            return Ok(existing.clone());
        }

        let builder = if let Some(ref dylib_path) = self.config.runtime_dylib_path {
            if !dylib_path.is_file() {
                return Err(MlError::RuntimeUnavailable(format!(
                    "ONNX Runtime library missing at {}",
                    dylib_path.display()
                )));
            }
            ort::init_from(dylib_path).map_err(|err| {
                MlError::RuntimeUnavailable(format!(
                    "failed loading ONNX Runtime from {}: {err}",
                    dylib_path.display()
                ))
            })?
        } else {
            ort::init()
        };

        let env = builder
            .with_name("KitePDF-SelectionOCR")
            .build()
            .map_err(|err| {
                MlError::RuntimeUnavailable(format!("failed initializing ONNX Runtime: {err}"))
            })?;
        self.env = Some(env.clone());
        Ok(env)
    }

    /// Ensures the dictionary and `ort::Session` are loaded on demand.
    ///
    /// Returns `Ok(true)` if the session was cold-loaded during this call.
    ///
    /// # Errors
    ///
    /// Returns [`MlError::ModelNotFound`] when model/dict assets are absent,
    /// [`MlError::RuntimeUnavailable`] when dynamic ONNX Runtime cannot be loaded, or
    /// [`MlError::Inference`] if ONNX session compilation fails.
    pub fn ensure_loaded(&mut self) -> Result<bool, MlError> {
        if self.session.is_some() {
            return Ok(false);
        }

        if !self.config.model_path.is_file() {
            return Err(MlError::ModelNotFound(format!(
                "OCR ONNX model not found at {}",
                self.config.model_path.display()
            )));
        }
        let meta = fs::metadata(&self.config.model_path)
            .map_err(|err| MlError::Inference(format!("failed inspecting OCR model: {err}")))?;
        if meta.len() == 0 || meta.len() > MAX_OCR_MODEL_BYTES {
            return Err(MlError::ModelNotFound(format!(
                "OCR ONNX model size {} outside (0, {MAX_OCR_MODEL_BYTES}]",
                meta.len()
            )));
        }

        if !self.config.dict_path.is_file() {
            return Err(MlError::ModelNotFound(format!(
                "OCR dictionary not found at {}",
                self.config.dict_path.display()
            )));
        }
        let dict_raw = fs::read_to_string(&self.config.dict_path)
            .map_err(|err| MlError::Inference(format!("failed reading OCR dictionary: {err}")))?;
        let dict: Vec<String> = dict_raw
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        if dict.is_empty() {
            return Err(MlError::Inference(
                "OCR dictionary contains zero entries".to_owned(),
            ));
        }

        let env = self.build_environment()?;
        let threads = self.config.intra_threads.clamp(1, 4);
        let session = Session::builder(&env)
            .map_err(|err| MlError::RuntimeUnavailable(format!("session builder failed: {err}")))?
            .with_intra_threads(threads)
            .map_err(|err| MlError::Inference(format!("failed setting intra threads: {err}")))?
            .commit_from_file(&self.config.model_path)
            .map_err(|err| {
                MlError::Inference(format!(
                    "failed loading OCR model {}: {err}",
                    self.config.model_path.display()
                ))
            })?;

        self.dict = dict;
        self.session = Some(session);
        self.last_used = Some(Instant::now());
        info!(
            model = %self.config.model_path.display(),
            dict_entries = self.dict.len(),
            "lazy-loaded selection OCR session"
        );
        Ok(true)
    }

    /// Runs OCR strictly on a user-selected `region` crop, lazily initializing `ort` if idle.
    ///
    /// # Errors
    ///
    /// Propagates [`MlError::InvalidInput`], [`MlError::ModelNotFound`],
    /// [`MlError::RuntimeUnavailable`], or [`MlError::Inference`].
    pub fn recognize_region(&mut self, region: &RgbaImage) -> Result<OcrRecognition, MlError> {
        let started = Instant::now();
        let cold_loaded = self.ensure_loaded()?;
        let patch = preprocess_ocr_patch(region)?;

        let input_tensor = TensorRef::from_array_view(&patch)
            .map_err(|err| MlError::Inference(format!("failed creating ort TensorRef: {err}")))?;

        let (text, confidence) = {
            let session = self
                .session
                .as_mut()
                .ok_or_else(|| MlError::Inference("OCR session missing after load".to_owned()))?;
            let outputs = session
                .run(ort::inputs![input_tensor])
                .map_err(|err| MlError::Inference(format!("ort execution failed: {err}")))?;
            if outputs.len() == 0 {
                return Err(MlError::Inference(
                    "OCR model produced zero outputs".to_owned(),
                ));
            }
            let logits = outputs[0].try_extract_array::<f32>().map_err(|err| {
                MlError::Inference(format!("failed extracting OCR f32 logits: {err}"))
            })?;
            ctc_greedy_decode(&logits, &self.dict)?
        };

        self.last_used = Some(Instant::now());
        let latency_ms = started.elapsed().as_secs_f32() * 1000.0;
        debug!(
            chars = text.len(),
            confidence, latency_ms, "selection OCR completed"
        );

        Ok(OcrRecognition {
            text,
            confidence,
            latency_ms,
            model_was_cold_loaded: cold_loaded,
        })
    }
}

/// Resizes an RGBA selection crop to height `48` with width aligned to a multiple of `4`
/// (`32..=1024`), producing normalized `[-1.0, 1.0]` CHW tensor `[1, 3, 48, W]`.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if `region` has zero width or height.
pub fn preprocess_ocr_patch(region: &RgbaImage) -> Result<Array4<f32>, MlError> {
    let (w, h) = region.dimensions();
    if w == 0 || h == 0 {
        return Err(MlError::InvalidInput(
            "OCR crop dimensions must be non-zero".to_owned(),
        ));
    }

    let ratio = f32::from(u16::try_from(w).unwrap_or(u16::MAX))
        / f32::from(u16::try_from(h).unwrap_or(u16::MAX));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ratio is strictly positive and clamped to OCR_MIN_WIDTH..=OCR_MAX_WIDTH"
    )]
    let resized_w = (ratio * 48.0).round().clamp(32.0, 1024.0) as u32;
    let aligned_w = resized_w
        .clamp(OCR_MIN_WIDTH, OCR_MAX_WIDTH)
        .next_multiple_of(4)
        .min(OCR_MAX_WIDTH);

    let resized = resize(region, resized_w, OCR_TARGET_HEIGHT, FilterType::Triangle);
    let mut tensor = Array4::<f32>::from_elem(
        (1, 3, OCR_TARGET_HEIGHT as usize, aligned_w as usize),
        1.0_f32,
    );

    for y in 0..OCR_TARGET_HEIGHT as usize {
        for x in 0..resized_w.min(aligned_w) as usize {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "loop indices are strictly bounded by OCR_MAX_WIDTH (1024) and height (48)"
            )]
            let px = resized.get_pixel(x as u32, y as u32);
            tensor[[0, 0, y, x]] = (f32::from(px[0]) / 255.0 - 0.5) * 2.0;
            tensor[[0, 1, y, x]] = (f32::from(px[1]) / 255.0 - 0.5) * 2.0;
            tensor[[0, 2, y, x]] = (f32::from(px[2]) / 255.0 - 0.5) * 2.0;
        }
    }

    Ok(tensor)
}

/// Performs CTC greedy decoding over `[1, T, V]` logits (index `0` reserved for blank).
///
/// # Errors
///
/// Returns [`MlError::Inference`] if `logits` is not rank-3 or if its class dimension is
/// smaller than `dict.len() + 1`.
pub fn ctc_greedy_decode(
    logits: &ArrayViewD<'_, f32>,
    dict: &[String],
) -> Result<(String, f32), MlError> {
    let shape = logits.shape();
    if shape.len() != 3 || shape[0] == 0 {
        return Err(MlError::Inference(format!(
            "expected [1, T, V] OCR logits, got shape {shape:?}"
        )));
    }
    let steps = shape[1];
    let classes = shape[2];
    if classes < dict.len() + 1 {
        return Err(MlError::Inference(format!(
            "OCR logit classes ({classes}) smaller than blank + dict ({})",
            dict.len() + 1
        )));
    }

    let mut decoded = String::new();
    let mut prev_idx: Option<usize> = None;
    let mut prob_sum = 0.0_f32;
    let mut emitted_count = 0_u32;

    for t in 0..steps {
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for c in 0..classes {
            let v = logits[[0, t, c]];
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }

        if best_idx > 0 && Some(best_idx) != prev_idx {
            if let Some(token) = dict.get(best_idx - 1) {
                let exp_sum: f32 = (0..classes)
                    .map(|c| (logits[[0, t, c]] - best_val).exp())
                    .sum::<f32>()
                    .max(1e-12);
                prob_sum += 1.0 / exp_sum;
                emitted_count += 1;
                decoded.push_str(token);
            }
        }
        prev_idx = Some(best_idx);
    }

    let confidence = if emitted_count == 0 {
        0.0
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "emitted token count fits in f32"
        )]
        {
            prob_sum / (emitted_count as f32)
        }
    };
    Ok((decoded, confidence))
}

#[cfg(test)]
mod tests {
    use image::Rgba;
    use ndarray::Array3;

    use super::*;

    fn workspace_models_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("assets")
            .join("models")
    }

    #[test]
    fn engine_starts_unloaded_and_respects_5min_idle_timeout() {
        let models_dir = workspace_models_dir();
        let cfg = OcrConfig::new(
            models_dir.join("ocr_rec_fixture.onnx"),
            models_dir.join("ocr_dict.txt"),
        );
        assert_eq!(cfg.idle_timeout, Duration::from_secs(300));

        let mut engine = SelectionOcrEngine::new(cfg);
        assert!(!engine.is_loaded(), "engine must start cold");

        let now = Instant::now();
        engine.last_used = Some(now);
        assert!(
            !engine.unload_if_idle(now + Duration::from_secs(299)),
            "must stay active before 5m timeout"
        );
        // After 300s, unload_if_idle drops last_used (and any loaded session).
        let _ = engine.unload_if_idle(now + Duration::from_secs(300));
        assert!(engine.last_used_at().is_none());
    }

    #[test]
    fn preprocess_ocr_patch_produces_normalized_48px_chw_tensor() {
        let img = RgbaImage::from_pixel(100, 25, Rgba([0, 128, 255, 255]));
        let tensor = match preprocess_ocr_patch(&img) {
            Ok(t) => t,
            Err(err) => panic!("preprocess failed: {err}"),
        };
        assert_eq!(tensor.shape()[0], 1);
        assert_eq!(tensor.shape()[1], 3);
        assert_eq!(tensor.shape()[2], 48);
        assert_eq!(tensor.shape()[3] % 4, 0);
        // Channel 0 was 0 -> -1.0; channel 2 was 255 -> +1.0
        assert!((tensor[[0, 0, 0, 0]] - (-1.0)).abs() < 0.05);
        assert!((tensor[[0, 2, 0, 0]] - 1.0).abs() < 0.05);
    }

    #[test]
    fn ctc_greedy_decode_collapses_repeats_and_strips_blanks() {
        let dict = vec!["A".to_owned(), "B".to_owned(), "+".to_owned()];
        // Sequence: [A, A, blank, A, +, B, blank] -> "AA+B"
        let seq = [1_usize, 1, 0, 1, 3, 2, 0];
        let mut logits = Array3::<f32>::from_elem((1, seq.len(), 4), -4.0);
        for (t, &cls) in seq.iter().enumerate() {
            logits[[0, t, cls]] = 6.0;
        }
        let (text, conf) = match ctc_greedy_decode(&logits.into_dyn().view(), &dict) {
            Ok(v) => v,
            Err(err) => panic!("ctc decode failed: {err}"),
        };
        assert_eq!(text, "AA+B");
        assert!(conf > 0.95);
    }

    #[test]
    fn missing_model_returns_model_not_found_without_panic() {
        let mut engine = SelectionOcrEngine::new(OcrConfig::new(
            PathBuf::from("/nonexistent/ocr.onnx"),
            PathBuf::from("/nonexistent/dict.txt"),
        ));
        let crop = RgbaImage::from_pixel(64, 24, Rgba([255, 255, 255, 255]));
        assert!(matches!(
            engine.recognize_region(&crop),
            Err(MlError::ModelNotFound(_))
        ));
    }

    #[test]
    fn optional_ort_fixture_executes_and_unloads_when_ort_dylib_configured() {
        let Ok(dylib) = std::env::var("ORT_DYLIB_PATH") else {
            return;
        };
        let models_dir = workspace_models_dir();
        let model_path = models_dir.join("ocr_rec_fixture.onnx");
        let dict_path = models_dir.join("ocr_dict.txt");
        if !model_path.is_file() || !dict_path.is_file() {
            return;
        }

        let mut cfg = OcrConfig::new(model_path, dict_path);
        cfg.runtime_dylib_path = Some(PathBuf::from(dylib));
        cfg.idle_timeout = Duration::from_secs(0);

        let mut engine = SelectionOcrEngine::new(cfg);
        assert!(!engine.is_loaded());

        let crop = RgbaImage::from_pixel(120, 32, Rgba([240, 240, 240, 255]));
        let res = match engine.recognize_region(&crop) {
            Ok(r) => r,
            Err(err) => panic!("ort fixture execution failed: {err}"),
        };
        assert!(res.model_was_cold_loaded);
        assert!(engine.is_loaded());
        assert!(engine.unload_if_idle(Instant::now()));
        assert!(!engine.is_loaded());
    }
}
