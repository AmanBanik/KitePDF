//! Adversarial malformed-PDF resilience, FFI boundary stress, and 500-page
//! `PdfEngine` scroll memory-cap tests. All test PDFs are synthesized in memory.

#![expect(
    clippy::expect_used,
    reason = "Integration tests use expect with descriptive failure messages"
)]

use kite_core_types::{DEFAULT_CACHE_BUDGET_BYTES, TILE_BYTES_RGBA8};
use kite_pdf_engine::{
    CacheConfig, EngineError, PdfEngine, PdfEngineConfig, RenderPreset, RenderRequest, TileKey,
    TilePriority,
};
use lopdf::content::{Content, Operation};
use lopdf::dictionary;
use lopdf::{Document, Object, Stream};

fn new_engine(max_bytes: usize, window_radius: u32) -> PdfEngine {
    PdfEngine::new(PdfEngineConfig {
        cache_config: CacheConfig {
            max_bytes,
            window_radius,
        },
        pdfium_dir: None,
    })
    .expect("PDFium engine initializes cleanly")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextMode {
    WithText,
    GeometryOnly,
}

fn build_synthetic_pdf(page_count: usize, text_mode: TextMode) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_tree_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! {
            "F1" => font_id,
        },
    });

    let mut page_ids = Vec::with_capacity(page_count);
    for idx in 0..page_count {
        let mut ops = vec![
            Operation::new("rg", vec![0.1.into(), 0.3.into(), 0.8.into()]),
            Operation::new(
                "re",
                vec![40.0.into(), 40.0.into(), 520.0.into(), 720.0.into()],
            ),
            Operation::new("S", vec![]),
        ];
        if text_mode == TextMode::WithText {
            ops.extend([
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 12.0.into()]),
                Operation::new("Td", vec![72.0.into(), 740.0.into()]),
                Operation::new(
                    "Tj",
                    vec![Object::string_literal(format!("Synthetic Page {idx}"))],
                ),
                Operation::new("ET", vec![]),
            ]);
        }
        let encoded = Content { operations: ops }
            .encode()
            .expect("encode synthetic content");
        let content_id = doc.add_object(Stream::new(dictionary! {}, encoded));
        let leaf_page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_tree_id,
            "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
            "Contents" => content_id,
            "Resources" => resources_id,
        });
        page_ids.push(leaf_page_id);
    }

    let kids: Vec<Object> = page_ids.into_iter().map(Object::from).collect();
    doc.objects.insert(
        pages_tree_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => i64::try_from(page_count).expect("page count fits i64"),
            "Kids" => kids,
        }),
    );

    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_tree_id,
    });
    doc.trailer.set("Root", catalog_id);

    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).expect("serialize synthetic PDF");
    bytes
}

fn assert_clean_open_rejection(engine: &PdfEngine, bytes: Vec<u8>, label: &str) {
    let res = engine.open_bytes(bytes, None);
    assert!(
        matches!(
            res,
            Err(EngineError::MalformedDocument { .. } | EngineError::EncryptedDocument)
        ),
        "expected clean MalformedDocument/EncryptedDocument error for {label}, got {res:?}"
    );
}

#[test]
fn rejects_zero_byte_garbage_and_truncated_pdfs_across_offsets() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    assert_clean_open_rejection(&engine, Vec::new(), "0-byte buffer");
    assert_clean_open_rejection(&engine, vec![0_u8; 64], "64 null bytes");
    assert_clean_open_rejection(&engine, b"   \n\t\r  ".to_vec(), "whitespace only");
    assert_clean_open_rejection(
        &engine,
        b"NOT_A_PDF_HEADER_JUST_RANDOM_BINARY_GARBAGE_1234567890".to_vec(),
        "non-PDF garbage",
    );
    assert_clean_open_rejection(&engine, b"%PDF-1.7\n%%EOF\n".to_vec(), "empty PDF body");

    let valid = build_synthetic_pdf(2, TextMode::WithText);
    let len = valid.len();
    let offsets = [
        1,
        5,
        8,
        16,
        32,
        len / 4,
        len / 2,
        (len * 3) / 4,
        len.saturating_sub(32),
        len.saturating_sub(12),
        len.saturating_sub(1),
    ];

    for offset in offsets {
        if offset < len {
            let truncated = valid[..offset].to_vec();
            let res = engine.open_bytes(truncated, None);
            // Very late truncations (e.g. trimming trailing newline after %%EOF) may still be
            // parseable by PDFium, but must never panic or crash.
            if let Ok((doc_id, meta, _)) = res {
                assert!(meta.page_count >= 1, "opened doc must have >=1 page");
                let _ = engine.get_or_render_tile(RenderRequest {
                    key: TileKey {
                        doc_id,
                        page_index: 0,
                        tile_x: 0,
                        tile_y: 0,
                        zoom_pct: 100,
                        preset: RenderPreset::TypedAcademic,
                    },
                    priority: TilePriority::Visible,
                    preset: RenderPreset::TypedAcademic,
                });
                engine
                    .close_document(doc_id)
                    .expect("closing valid truncated-tail doc succeeds");
            } else {
                assert!(
                    matches!(
                        res,
                        Err(EngineError::MalformedDocument { .. } | EngineError::EncryptedDocument)
                    ),
                    "truncation at offset {offset}/{len} returned unexpected error: {res:?}"
                );
            }
        }
    }
}

#[test]
fn rejects_corrupted_root_and_xref_tables() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    // 1. Missing /Root in trailer.
    let mut no_root =
        Document::load_mem(&build_synthetic_pdf(1, TextMode::WithText)).expect("parse valid");
    no_root.trailer.remove(b"Root");
    let mut no_root_bytes = Vec::new();
    no_root
        .save_to(&mut no_root_bytes)
        .expect("save missing-root pdf");
    assert_clean_open_rejection(&engine, no_root_bytes, "missing /Root");

    // 2. Dangling /Root object reference.
    let mut dangling_root =
        Document::load_mem(&build_synthetic_pdf(1, TextMode::WithText)).expect("parse valid");
    dangling_root
        .trailer
        .set("Root", Object::Reference((9999, 0)));
    let mut dangling_bytes = Vec::new();
    dangling_root
        .save_to(&mut dangling_bytes)
        .expect("save dangling-root pdf");
    assert_clean_open_rejection(&engine, dangling_bytes, "dangling /Root");

    // 3. /Root pointing to a non-Catalog dictionary.
    let mut bad_root_type = Document::with_version("1.7");
    let fake_cat = bad_root_type.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
    });
    bad_root_type.trailer.set("Root", fake_cat);
    let mut bad_root_bytes = Vec::new();
    bad_root_type
        .save_to(&mut bad_root_bytes)
        .expect("save non-catalog root");
    assert_clean_open_rejection(&engine, bad_root_bytes, "non-Catalog /Root");

    // 4. Corrupted xref offsets & startxref pointer: PDFium either rejects or recovers via
    // linear object scan; either way it must never panic or crash across FFI.
    let valid_text =
        String::from_utf8_lossy(&build_synthetic_pdf(1, TextMode::WithText)).into_owned();
    let corrupted_xref = valid_text
        .replace("00000 n", "99999 n")
        .replace("startxref\n", "startxref\n99999999\n%");
    match engine.open_bytes(corrupted_xref.into_bytes(), None) {
        Ok((doc_id, _, _)) => {
            let _ = engine.get_or_render_tile(RenderRequest {
                key: TileKey {
                    doc_id,
                    page_index: 0,
                    tile_x: 0,
                    tile_y: 0,
                    zoom_pct: 100,
                    preset: RenderPreset::TypedAcademic,
                },
                priority: TilePriority::Visible,
                preset: RenderPreset::TypedAcademic,
            });
            engine
                .close_document(doc_id)
                .expect("close recovered xref doc");
        }
        Err(EngineError::MalformedDocument { .. }) => {}
        Err(other) => panic!("corrupted xref returned unexpected error: {other:?}"),
    }

    // 4b. Unrecoverable corrupted xref + invalid trailer must be rejected cleanly.
    let unrecoverable_xref = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\nxref\n0 999999\n9999999999 65535 f \ntrailer\n<< /Size 999999 /Root 999 0 R >>\nstartxref\n999999999\n%%EOF\n".to_vec();
    assert_clean_open_rejection(&engine, unrecoverable_xref, "unrecoverable xref + trailer");
}

#[test]
fn handles_corrupted_flate_content_stream_without_crash() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    // Corrupted FlateDecode stream bytes inside an otherwise valid PDF structure.
    let mut bad_stream_doc = Document::with_version("1.7");
    let pages_tree_id = bad_stream_doc.new_object_id();
    let corrupt_stream_id = bad_stream_doc.add_object(Stream::new(
        dictionary! { "Filter" => "FlateDecode" },
        vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0xFF, 0x13, 0x37],
    ));
    let leaf_page_id = bad_stream_doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_tree_id,
        "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        "Contents" => corrupt_stream_id,
    });
    bad_stream_doc.objects.insert(
        pages_tree_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![leaf_page_id.into()],
        }),
    );
    let cat_id = bad_stream_doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_tree_id,
    });
    bad_stream_doc.trailer.set("Root", cat_id);
    let mut bad_stream_bytes = Vec::new();
    bad_stream_doc
        .save_to(&mut bad_stream_bytes)
        .expect("save corrupt stream pdf");

    if let Ok((doc_id, _, _)) = engine.open_bytes(bad_stream_bytes, None) {
        let _ = engine.get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        });
        let _ = engine.extract_page_text(doc_id, 0);
        engine
            .close_document(doc_id)
            .expect("close corrupt-stream doc");
    }
}

#[test]
fn handles_cyclic_pages_parent_kids_trees_without_hanging_or_crashing() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    // 1. Self-referential /Pages node: /Kids contains itself.
    let mut self_cycle = Document::with_version("1.7");
    let pages_id = self_cycle.new_object_id();
    self_cycle.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![pages_id.into()],
        }),
    );
    let cat_id = self_cycle.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    self_cycle.trailer.set("Root", cat_id);
    let mut self_cycle_bytes = Vec::new();
    self_cycle
        .save_to(&mut self_cycle_bytes)
        .expect("save self-cycle pdf");
    assert_clean_open_rejection(&engine, self_cycle_bytes, "self-cyclic /Pages /Kids");

    // 2. Mutual 2-node /Pages cycle: pages_a <-> pages_b.
    let mut mutual_cycle = Document::with_version("1.7");
    let pages_a = mutual_cycle.new_object_id();
    let pages_b = mutual_cycle.new_object_id();
    mutual_cycle.objects.insert(
        pages_a,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 2,
            "Kids" => vec![pages_b.into()],
        }),
    );
    mutual_cycle.objects.insert(
        pages_b,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Parent" => pages_a,
            "Count" => 2,
            "Kids" => vec![pages_a.into()],
        }),
    );
    let cat_mutual = mutual_cycle.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_a,
    });
    mutual_cycle.trailer.set("Root", cat_mutual);
    let mut mutual_bytes = Vec::new();
    mutual_cycle
        .save_to(&mut mutual_bytes)
        .expect("save mutual-cycle pdf");
    assert_clean_open_rejection(&engine, mutual_bytes, "mutual cyclic /Pages tree");

    // 3. Leaf /Page whose /Parent points to itself while /Pages lists it in /Kids.
    let mut parent_loop = Document::with_version("1.7");
    let root_pages = parent_loop.new_object_id();
    let leaf_page = parent_loop.new_object_id();
    parent_loop.objects.insert(
        leaf_page,
        Object::Dictionary(dictionary! {
            "Type" => "Page",
            "Parent" => leaf_page,
            "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        }),
    );
    parent_loop.objects.insert(
        root_pages,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![leaf_page.into()],
        }),
    );
    let cat_loop = parent_loop.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => root_pages,
    });
    parent_loop.trailer.set("Root", cat_loop);
    let mut parent_loop_bytes = Vec::new();
    parent_loop
        .save_to(&mut parent_loop_bytes)
        .expect("save parent-loop pdf");

    // PDFium may either reject or open safely; if opened, rendering & text ops must terminate cleanly.
    if let Ok((doc_id, meta, _)) = engine.open_bytes(parent_loop_bytes, None) {
        assert_eq!(meta.page_count, 1, "expected 1 page if opened");
        let _ = engine.get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        });
        let _ = engine.outline_tree(doc_id);
        engine
            .close_document(doc_id)
            .expect("close parent-loop doc");
    }
}

fn make_single_page_with_mediabox(mediabox: Option<Vec<Object>>) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_tree_id = doc.new_object_id();
    let mut page_dict = dictionary! {
        "Type" => "Page",
        "Parent" => pages_tree_id,
    };
    if let Some(mb) = mediabox {
        page_dict.set("MediaBox", mb);
    }
    let leaf_page_id = doc.add_object(page_dict);
    doc.objects.insert(
        pages_tree_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![leaf_page_id.into()],
        }),
    );
    let cat_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_tree_id,
    });
    doc.trailer.set("Root", cat_id);
    let mut out = Vec::new();
    doc.save_to(&mut out).expect("save mediabox variant");
    out
}

#[test]
fn handles_zero_negative_inverted_extreme_and_missing_mediabox_variants() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    // Huge out-of-bounds MediaBox (> MAX_PAGE_DIMENSION_PT = 144_000 pt) must be rejected.
    assert_clean_open_rejection(
        &engine,
        make_single_page_with_mediabox(Some(vec![
            0.into(),
            0.into(),
            1_000_000_000.into(),
            1_000_000_000.into(),
        ])),
        "billion-pt extreme MediaBox",
    );

    // Zero-area, negative, inverted, non-numeric, and missing MediaBoxes: PDFium either
    // rejects them or falls back to safe positive bounds (e.g. 612x792 Letter). Either way,
    // open/render must never panic, overflow, or violate finite positive page invariants.
    for (label, mb) in [
        (
            "zero [0, 0, 0, 0]",
            Some(vec![0.into(), 0.into(), 0.into(), 0.into()]),
        ),
        (
            "zero-width [100, 100, 100, 200]",
            Some(vec![100.into(), 100.into(), 100.into(), 200.into()]),
        ),
        (
            "negative [0, 0, -500, -500]",
            Some(vec![0.into(), 0.into(), (-500).into(), (-500).into()]),
        ),
        (
            "all-negative [-500, -500, -100, -100]",
            Some(vec![
                (-500).into(),
                (-500).into(),
                (-100).into(),
                (-100).into(),
            ]),
        ),
        (
            "inverted [600, 800, 0, 0]",
            Some(vec![600.into(), 800.into(), 0.into(), 0.into()]),
        ),
        (
            "non-numeric MediaBox",
            Some(vec![
                0.into(),
                0.into(),
                Object::string_literal("bad"),
                800.into(),
            ]),
        ),
        ("missing MediaBox", None),
    ] {
        let bytes = make_single_page_with_mediabox(mb);
        match engine.open_bytes(bytes, None) {
            Ok((doc_id, _, metrics)) => {
                assert!(
                    metrics[0].width_pt.is_finite() && metrics[0].width_pt > 0.0,
                    "{label}: accepted page width must be finite and positive"
                );
                assert!(
                    metrics[0].height_pt.is_finite() && metrics[0].height_pt > 0.0,
                    "{label}: accepted page height must be finite and positive"
                );
                let _ = engine.get_or_render_tile(RenderRequest {
                    key: TileKey {
                        doc_id,
                        page_index: 0,
                        tile_x: 0,
                        tile_y: 0,
                        zoom_pct: 100,
                        preset: RenderPreset::TypedAcademic,
                    },
                    priority: TilePriority::Visible,
                    preset: RenderPreset::TypedAcademic,
                });
                engine.close_document(doc_id).expect("close valid doc");
            }
            Err(EngineError::MalformedDocument { .. }) => {}
            Err(other) => panic!("{label}: unexpected error variant {other:?}"),
        }
    }
}

#[test]
fn rejects_zero_page_structural_variants() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    let mut no_kids = Document::with_version("1.7");
    let pages_no_kids = no_kids.add_object(dictionary! {
        "Type" => "Pages",
        "Count" => 0,
    });
    let cat_no_kids = no_kids.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_no_kids,
    });
    no_kids.trailer.set("Root", cat_no_kids);
    let mut no_kids_bytes = Vec::new();
    no_kids
        .save_to(&mut no_kids_bytes)
        .expect("save no-kids 0-page pdf");
    assert_clean_open_rejection(&engine, no_kids_bytes, "0-page missing /Kids");

    let mut no_pages_ref = Document::with_version("1.7");
    let cat_no_pages = no_pages_ref.add_object(dictionary! {
        "Type" => "Catalog",
    });
    no_pages_ref.trailer.set("Root", cat_no_pages);
    let mut no_pages_bytes = Vec::new();
    no_pages_ref
        .save_to(&mut no_pages_bytes)
        .expect("save catalog-without-pages pdf");
    assert_clean_open_rejection(&engine, no_pages_bytes, "Catalog missing /Pages");
}

#[test]
fn scrolls_500_page_synthetic_pdf_through_engine_within_48_mib_budget() {
    const TOTAL_PAGES: u32 = 500;
    let engine = new_engine(DEFAULT_CACHE_BUDGET_BYTES, 2);

    let pdf_bytes = build_synthetic_pdf(TOTAL_PAGES as usize, TextMode::GeometryOnly);
    let (doc_id, meta, metrics) = engine
        .open_bytes(pdf_bytes, None)
        .expect("500-page synthetic PDF opens cleanly");
    assert_eq!(meta.page_count, TOTAL_PAGES, "expected 500 pages");
    assert_eq!(metrics.len(), TOTAL_PAGES as usize, "expected 500 metrics");

    // Scroll continuously across all 500 pages using prefetch_window + evict_outside_window.
    // Each 600x800 page at 100% zoom has 4 tiles (~2.5 MiB/page; 500 pages = ~1.25 GiB full doc).
    for page in 0..TOTAL_PAGES {
        let _newly_rendered = engine
            .prefetch_window(doc_id, page, page, 100, RenderPreset::TypedAcademic)
            .expect("prefetch_window succeeds during 500-page scroll");

        let evicted = engine
            .evict_outside_window(doc_id, page, page)
            .expect("evict_outside_window succeeds");
        assert_eq!(
            evicted, 0,
            "prefetch_window already evicts outside viewport ± 2 pages"
        );

        let stats = engine.cache_stats().expect("cache stats succeed");
        assert!(
            stats.current_bytes <= DEFAULT_CACHE_BUDGET_BYTES,
            "page {page}: resident bytes {} exceeded 48 MiB budget ({DEFAULT_CACHE_BUDGET_BYTES})",
            stats.current_bytes
        );
        // Window is at most 5 pages * 4 tiles/page = 20 resident tiles.
        assert!(
            stats.resident_tiles <= 20,
            "page {page}: expected <= 20 resident tiles in ±2 page window, got {}",
            stats.resident_tiles
        );
    }

    // Also stress 200% zoom prefetch (1200x1600 -> 3x4 = 12 tiles/page; 5-page window = 60 tiles
    // > 48 MiB budget) across a jump to prove FIFO budget capping enforces <= 48 MiB.
    for page in [0_u32, 125, 250, 375, 499] {
        let _ = engine
            .prefetch_window(doc_id, page, page, 200, RenderPreset::PresentationGraphics)
            .expect("200% zoom prefetch succeeds");
        let stats = engine.cache_stats().expect("cache stats succeed");
        assert!(
            stats.current_bytes <= DEFAULT_CACHE_BUDGET_BYTES,
            "200% zoom at page {page}: resident bytes {} exceeded 48 MiB budget",
            stats.current_bytes
        );
    }

    engine.close_document(doc_id).expect("close 500-page doc");
    let final_stats = engine.cache_stats().expect("final cache stats");
    assert_eq!(
        final_stats.resident_tiles, 0,
        "closing document must release all resident tiles"
    );
    assert_eq!(
        final_stats.current_bytes, 0,
        "closing document must reset current_bytes to 0"
    );
}
