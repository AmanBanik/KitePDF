//! Integration tests for `kite-ui` Sketch-Vector overlay, 2-in-1 stylus/touch
//! separation, undo/redo history, and portable ISO 32000 PDF `/AP` + `/KiteMeta` saves.

#![expect(
    clippy::expect_used,
    reason = "Integration tests use expect with descriptive failure messages"
)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use kite_core_types::{PageMetrics, PageRectPt, Point2D, ReadingMode, Rgba8};
use kite_sketch::{
    pdf_export::import_annotations_from_pdf_bytes, FillStyle, InkSample, SketchDocument,
    SketchElement, SketchFontFamily, SketchKind, SketchStyle,
};
use kite_ui::compositor::compute_page_layouts;
use kite_ui::sketch_bridge::{
    build_pane_sketch_overlays, build_shape_element, save_tab_annotations_to_path,
    LiveSketchPreview, UndoRedoStack,
};
use kite_ui::stylus::{
    select_radial_slice, PointerKind, PointerPhase, PointerSample, SketchTool, StylusAction,
    StylusRouter,
};
use lopdf::content::{Content, Operation};
use lopdf::dictionary;
use lopdf::{Document, Object, Stream};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("kitepdf_sketch_ui_{tag}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp test directory");
    dir
}

fn build_synthetic_pdf_bytes() -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_root_id = doc.new_object_id();
    let content = Content {
        operations: vec![
            Operation::new("rg", vec![0.95.into(), 0.95.into(), 0.95.into()]),
            Operation::new(
                "re",
                vec![36.0.into(), 36.0.into(), 520.0.into(), 720.0.into()],
            ),
            Operation::new("f", vec![]),
        ],
    };
    let encoded = content.encode().expect("encode PDF stream");
    let content_id = doc.add_object(Stream::new(dictionary! {}, encoded));
    let leaf_page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_root_id,
        "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
        "Contents" => content_id,
    });
    doc.objects.insert(
        pages_root_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![Object::from(leaf_page_id)],
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_root_id,
    });
    doc.trailer.set("Root", catalog_id);
    let mut out = Vec::new();
    doc.save_to(&mut out).expect("serialize synthetic PDF");
    out
}

fn sample_sketch_style() -> SketchStyle {
    SketchStyle {
        stroke: Rgba8::new(10, 132, 255, 255),
        fill: Some(Rgba8::new(10, 132, 255, 64)),
        fill_style: FillStyle::Hachure,
        stroke_width_pt: 2.5,
        ..SketchStyle::default()
    }
}

fn make_sample(
    kind: PointerKind,
    phase: PointerPhase,
    vp_x: f32,
    vp_y: f32,
    pt: Option<Point2D>,
    timestamp_ms: u64,
) -> PointerSample {
    PointerSample {
        kind,
        phase,
        viewport_x_px: vp_x,
        viewport_y_px: vp_y,
        page_index: pt.map(|_| 0),
        page_pt: pt,
        pressure: 0.75,
        timestamp_ms,
    }
}

#[test]
fn stylus_ink_prediction_and_palm_rejection() {
    let mut router = StylusRouter::new();
    let mut doc = SketchDocument::new();

    let _ = router.handle_pointer(
        make_sample(
            PointerKind::PenNib,
            PointerPhase::Down,
            120.0,
            140.0,
            Some(Point2D { x: 80.0, y: 100.0 }),
            10,
        ),
        &mut doc,
        10.0,
    );
    let move_action = router.handle_pointer(
        make_sample(
            PointerKind::PenNib,
            PointerPhase::Move,
            150.0,
            155.0,
            Some(Point2D { x: 110.0, y: 115.0 }),
            26,
        ),
        &mut doc,
        10.0,
    );
    assert!(
        matches!(
            move_action,
            StylusAction::InkStrokeUpdated {
                predicted_tip_pt: Some(_),
                ..
            }
        ),
        "live pen movement yields 1-frame prediction"
    );

    let palm = router.handle_pointer(
        make_sample(
            PointerKind::Touch,
            PointerPhase::Down,
            300.0,
            300.0,
            None,
            28,
        ),
        &mut doc,
        10.0,
    );
    assert_eq!(
        palm,
        StylusAction::SuppressedPalmTouch,
        "touch rejected while pen active"
    );

    let committed = router.handle_pointer(
        make_sample(
            PointerKind::PenNib,
            PointerPhase::Up,
            170.0,
            165.0,
            Some(Point2D { x: 130.0, y: 125.0 }),
            42,
        ),
        &mut doc,
        10.0,
    );
    assert!(
        matches!(committed, StylusAction::InkStrokeCommitted { .. }),
        "pen up commits ink stroke"
    );
}

#[test]
fn overlay_builds_committed_and_live_shape_preview_paths() {
    let style = sample_sketch_style();
    let mut doc = SketchDocument::new();
    doc.add_element(SketchElement {
        id: 1,
        page_index: 0,
        seed: 7,
        kind: SketchKind::Ink {
            samples: vec![
                InkSample {
                    point: Point2D { x: 80.0, y: 100.0 },
                    pressure: 0.7,
                    timestamp_ms: 10,
                },
                InkSample {
                    point: Point2D { x: 130.0, y: 125.0 },
                    pressure: 0.6,
                    timestamp_ms: 42,
                },
            ],
        },
        style: style.clone(),
    });

    let pages = [PageMetrics {
        page_index: 0,
        width_pt: 595.0,
        height_pt: 842.0,
        rotation_deg: 0,
    }];
    let (layouts, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
    let (overlay, live_paths) = build_pane_sketch_overlays(
        &doc,
        &layouts,
        0.0,
        720.0,
        0,
        Some(LiveSketchPreview {
            live_ink: None,
            live_shape: Some((
                SketchTool::Arrow,
                0,
                Point2D { x: 40.0, y: 40.0 },
                Point2D { x: 100.0, y: 90.0 },
                &style,
                11,
            )),
        }),
    );
    assert!(
        !overlay.paths.is_empty(),
        "committed sketch paths generated"
    );
    assert!(!live_paths.is_empty(), "live arrow preview generated");
    assert_eq!(select_radial_slice(0.0, -40.0), Some(SketchTool::Ink));
    assert_eq!(select_radial_slice(-40.0, -40.0), Some(SketchTool::Eraser));
}

#[test]
fn undo_redo_and_portable_iso32000_pdf_save_roundtrip() {
    let mut doc = SketchDocument::new();
    let mut undo = UndoRedoStack::new();
    let style = sample_sketch_style();

    undo.push_snapshot(&doc);
    let box_el = build_shape_element(
        1,
        0,
        8,
        SketchTool::Box,
        Point2D { x: 180.0, y: 180.0 },
        Point2D { x: 320.0, y: 260.0 },
        &style,
    )
    .expect("box shape builds");
    doc.add_element(box_el);
    doc.add_element(SketchElement {
        id: 2,
        page_index: 0,
        seed: 9,
        kind: SketchKind::FreeText {
            bounds: PageRectPt {
                left: 190.0,
                top: 200.0,
                right: 310.0,
                bottom: 240.0,
            },
            text: String::from("Key Lemma"),
            font: SketchFontFamily::HandLettered,
            font_size_pt: 14.0,
        },
        style,
    });

    assert_eq!(doc.elements.len(), 2, "two elements present");
    assert!(undo.undo(&mut doc), "undo restores empty doc");
    assert_eq!(doc.elements.len(), 0, "document empty after undo");
    assert!(undo.redo(&mut doc), "redo restores two elements");
    assert_eq!(doc.elements.len(), 2, "two elements restored");

    let dir = temp_test_dir("roundtrip");
    let input_pdf = dir.join("source.pdf");
    let output_pdf = dir.join("annotated.pdf");
    let pdf_bytes = build_synthetic_pdf_bytes();
    fs::write(&input_pdf, &pdf_bytes).expect("write source PDF");

    save_tab_annotations_to_path(Some(&input_pdf), None, &output_pdf, &doc)
        .expect("save annotated PDF from file");
    let saved_bytes = fs::read(&output_pdf).expect("read saved PDF");
    let reimported =
        import_annotations_from_pdf_bytes(&saved_bytes).expect("import KiteMeta from saved PDF");

    assert_eq!(
        reimported.elements.len(),
        doc.elements.len(),
        "reimported annotation count matches saved document"
    );

    let _ = fs::remove_dir_all(&dir);
}
