//! Integration tests for `kite-pdf-engine` exercising real `PDFium` rendering,
//! bounded tile caching, text extraction, search, outline trees, and malformed PDFs.

#![expect(
    clippy::expect_used,
    reason = "Integration tests use expect with descriptive failure messages"
)]

use std::fs;
use std::path::PathBuf;

use kite_pdf_engine::{
    CacheConfig, EngineError, PdfEngine, PdfEngineConfig, RenderPreset, RenderRequest, TileKey,
    TilePriority, MAX_ZOOM_PCT, MIN_ZOOM_PCT, TILE_BYTES_RGBA8, TILE_SIZE_PX,
};
use lopdf::content::{Content, Operation};
use lopdf::dictionary;
use lopdf::{
    Bookmark, Document, EncryptionState, EncryptionVersion, Object, ObjectId, Permissions, Stream,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutlineMode {
    None,
    SampleTree,
}

fn attach_sample_outlines(doc: &mut Document, catalog_id: ObjectId, page_ids: &[ObjectId]) {
    if page_ids.len() < 4 {
        return;
    }
    let ch1 = doc.add_bookmark(
        Bookmark::new(String::from("Chapter 1"), [0.0, 0.0, 0.0], 0, page_ids[0]),
        None,
    );
    doc.add_bookmark(
        Bookmark::new(String::from("Section 1.1"), [0.0, 0.0, 0.0], 0, page_ids[1]),
        Some(ch1),
    );
    doc.add_bookmark(
        Bookmark::new(String::from("Section 1.2"), [0.0, 0.0, 0.0], 0, page_ids[2]),
        Some(ch1),
    );
    doc.add_bookmark(
        Bookmark::new(String::from("Chapter 2"), [0.0, 0.0, 0.0], 0, page_ids[3]),
        None,
    );
    if let Some(outline_id) = doc.build_outline() {
        if let Some(Object::Dictionary(ref mut cat)) = doc.objects.get_mut(&catalog_id) {
            cat.set("Outlines", outline_id);
        }
    }
}

fn build_test_pdf(page_count: usize, outline_mode: OutlineMode) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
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
        let content = Content {
            operations: vec![
                // Draw a solid red rectangle crossing x = 512..540 and y = 200..400 in PDF points
                // (at 100% zoom on 600x800 page, top-down y is 400..600, crossing y=512 too!).
                Operation::new("rg", vec![1.0.into(), 0.0.into(), 0.0.into()]),
                Operation::new(
                    "re",
                    vec![500.0.into(), 200.0.into(), 40.0.into(), 200.0.into()],
                ),
                Operation::new("f", vec![]),
                // Text near the top of the page (y = 750 pt -> top-down y ~ 50 pt).
                Operation::new("BT", vec![]),
                Operation::new("rg", vec![0.0.into(), 0.0.into(), 0.0.into()]),
                Operation::new("Tf", vec!["F1".into(), 14.0.into()]),
                Operation::new("Td", vec![72.0.into(), 750.0.into()]),
                Operation::new(
                    "Tj",
                    vec![Object::string_literal(format!(
                        "KitePDF Page {idx} Vector Engine"
                    ))],
                ),
                Operation::new("ET", vec![]),
                // Second line lower down (y = 650 pt -> top-down y ~ 150 pt).
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 12.0.into()]),
                Operation::new("Td", vec![72.0.into(), 650.0.into()]),
                Operation::new(
                    "Tj",
                    vec![Object::string_literal("CaseInsensitive search needle")],
                ),
                Operation::new("ET", vec![]),
            ],
        };
        let encoded = content.encode().expect("encode PDF content stream");
        let content_id = doc.add_object(Stream::new(dictionary! {}, encoded));
        let leaf_page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
            "Contents" => content_id,
            "Resources" => resources_id,
        });
        page_ids.push(leaf_page_id);
    }

    let kids: Vec<Object> = page_ids.iter().copied().map(Object::from).collect();
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => i64::try_from(page_count).expect("page count fits i64"),
            "Kids" => kids,
        }),
    );

    let info_id = doc.add_object(dictionary! {
        "Title" => Object::string_literal("KitePDF Integration Test"),
        "Author" => Object::string_literal("Systems Architect"),
    });

    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    doc.trailer.set("Info", info_id);

    if outline_mode == OutlineMode::SampleTree {
        attach_sample_outlines(&mut doc, catalog_id, &page_ids);
    }

    let mut out = Vec::new();
    doc.save_to(&mut out).expect("serialize test PDF");
    out
}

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

fn temp_test_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("kitepdf-test-{}-{name}", std::process::id()))
}

#[test]
fn opens_renders_tiles_and_verifies_600_pct_tile_alignment() {
    let engine = new_engine(16 * TILE_BYTES_RGBA8, 2);
    let pdf_bytes = build_test_pdf(4, OutlineMode::SampleTree);

    let (doc_id, meta, metrics) = engine.open_bytes(pdf_bytes, None).expect("valid PDF opens");
    assert_eq!(meta.title.as_deref(), Some("KitePDF Integration Test"));
    assert_eq!(meta.author.as_deref(), Some("Systems Architect"));
    assert_eq!(meta.page_count, 4);
    assert_eq!(metrics.len(), 4);
    assert!((metrics[0].width_pt - 600.0).abs() < 0.01);
    assert!((metrics[0].height_pt - 800.0).abs() < 0.01);
    assert_eq!(metrics[0].rotation_deg, 0);

    // Render all 4 tiles at 100% zoom (600x800 -> 2x2 tiles: 512x512, 88x512, 512x288, 88x288).
    let mut tile_00 = None;
    let mut tile_10 = None;
    let mut tile_01 = None;
    let mut tile_11 = None;

    for (tx, ty, expected_w, expected_h, preset) in [
        (0_u16, 0_u16, 512_u32, 512_u32, RenderPreset::TypedAcademic),
        (1, 0, 88, 512, RenderPreset::PresentationGraphics),
        (0, 1, 512, 288, RenderPreset::ScannedNotes),
        (1, 1, 88, 288, RenderPreset::TypedAcademic),
    ] {
        let req = RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: tx,
                tile_y: ty,
                zoom_pct: 100,
            },
            priority: TilePriority::Visible,
            preset,
        };
        let bmp = engine.get_or_render_tile(req).expect("tile renders");
        assert_eq!(bmp.width(), expected_w);
        assert_eq!(bmp.height(), expected_h);
        assert_eq!(
            bmp.byte_len(),
            usize::try_from(expected_w * expected_h * 4).expect("fits usize")
        );

        match (tx, ty) {
            (0, 0) => tile_00 = Some(bmp),
            (1, 0) => tile_10 = Some(bmp),
            (0, 1) => tile_01 = Some(bmp),
            (1, 1) => tile_11 = Some(bmp),
            _ => unreachable!(),
        }
    }

    let t00 = tile_00.expect("t00");
    let t10 = tile_10.expect("t10");
    let t01 = tile_01.expect("t01");
    let t11 = tile_11.expect("t11");

    // Verify red rectangle at PDF x=500..540, top-down y=400..600 crosses tile boundaries seamlessly:
    // - At (505, 450) inside t00 -> red (R>200, G<40, B<40)
    let p_t00 = ((450 * 512 + 505) * 4) as usize;
    assert!(t00.rgba()[p_t00] > 200 && t00.rgba()[p_t00 + 1] < 40 && t00.rgba()[p_t00 + 2] < 40);

    // - At x=520 -> local x=8 inside t10, y=450 -> red
    let p_t10 = ((450 * 88 + 8) * 4) as usize;
    assert!(t10.rgba()[p_t10] > 200 && t10.rgba()[p_t10 + 1] < 40 && t10.rgba()[p_t10 + 2] < 40);

    // - At x=505, y=550 -> local y=38 inside t01 -> red
    let p_t01 = ((38 * 512 + 505) * 4) as usize;
    assert!(t01.rgba()[p_t01] > 200 && t01.rgba()[p_t01 + 1] < 40 && t01.rgba()[p_t01 + 2] < 40);

    // - At x=520, y=550 -> local (8, 38) inside t11 -> red
    let p_t11 = ((38 * 88 + 8) * 4) as usize;
    assert!(t11.rgba()[p_t11] > 200 && t11.rgba()[p_t11 + 1] < 40 && t11.rgba()[p_t11 + 2] < 40);

    // Cache hit verification: second fetch of tile (0, 0) hits cache.
    let before_stats = engine.cache_stats().expect("stats");
    let _hit = engine
        .get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        })
        .expect("cached tile returns");
    let after_stats = engine.cache_stats().expect("stats");
    assert_eq!(after_stats.hits, before_stats.hits + 1);

    // 600% zoom tile rendering: 600x800 pt -> 3600x4800 px; ONLY a single <=512x512 tile is allocated.
    let high_zoom_tile = engine
        .get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 5,
                tile_y: 4,
                zoom_pct: MAX_ZOOM_PCT,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        })
        .expect("600% tile renders");
    assert_eq!(high_zoom_tile.width(), TILE_SIZE_PX);
    assert_eq!(high_zoom_tile.height(), TILE_SIZE_PX);
    assert_eq!(high_zoom_tile.byte_len(), TILE_BYTES_RGBA8);

    // Close document clears its tiles.
    engine.close_document(doc_id).expect("close succeeds");
    assert_eq!(engine.cache_stats().expect("stats").resident_tiles, 0);
}

#[test]
fn extracts_top_down_text_searches_and_builds_outline_tree() {
    let engine = new_engine(8 * TILE_BYTES_RGBA8, 2);
    let pdf_bytes = build_test_pdf(4, OutlineMode::SampleTree);

    let file_path = temp_test_path("doc.pdf");
    fs::write(&file_path, &pdf_bytes).expect("write temp PDF");

    let (doc_id, _, _) = engine
        .open_file(&file_path, None)
        .expect("open_file succeeds");
    let _ = fs::remove_file(&file_path);

    let chars = engine
        .extract_page_text(doc_id, 0)
        .expect("text extraction succeeds");
    let extracted: String = chars.iter().map(|c| c.ch).collect();
    assert!(extracted.contains("KitePDF Page 0 Vector Engine"));
    assert!(extracted.contains("CaseInsensitive search needle"));

    // Verify top-down coordinates: first line ("KitePDF") is closer to top (smaller y) than second line ("CaseInsensitive").
    let first_line_y = chars
        .iter()
        .find(|c| c.ch == 'K')
        .expect("find K")
        .bounds_pt
        .top;
    let second_line_y = chars
        .iter()
        .find(|c| c.ch == 'C')
        .expect("find C")
        .bounds_pt
        .top;
    assert!(first_line_y < second_line_y);
    for ch in &chars {
        assert!(ch.bounds_pt.left <= ch.bounds_pt.right);
        assert!(ch.bounds_pt.top <= ch.bounds_pt.bottom);
    }

    // Search case-insensitively across all 4 pages, bounded by max_hits.
    let hits = engine
        .search_text(doc_id, "caseinsensitive", 2)
        .expect("search succeeds");
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].page_index, 0);
    assert_eq!(hits[1].page_index, 1);
    assert_ne!(hits[0].rects_pt.len(), 0);
    assert!(hits[0]
        .snippet
        .to_ascii_lowercase()
        .contains("caseinsensitive"));

    // Empty query returns empty vec cleanly.
    assert_eq!(
        engine
            .search_text(doc_id, "", 10)
            .expect("empty query ok")
            .len(),
        0
    );

    // Outline tree preserves hierarchy and page destinations.
    let outline = engine.outline_tree(doc_id).expect("outline succeeds");
    assert_eq!(outline.len(), 2);
    assert_eq!(outline[0].title, "Chapter 1");
    assert_eq!(outline[0].page_index, Some(0));
    assert_eq!(outline[0].children.len(), 2);
    assert_eq!(outline[0].children[0].title, "Section 1.1");
    assert_eq!(outline[0].children[0].page_index, Some(1));
    assert_eq!(outline[0].children[1].title, "Section 1.2");
    assert_eq!(outline[0].children[1].page_index, Some(2));
    assert_eq!(outline[1].title, "Chapter 2");
    assert_eq!(outline[1].page_index, Some(3));
}

#[test]
fn prefetches_sliding_window_and_sheds_inactive_tabs_within_budget() {
    let budget = 16 * TILE_BYTES_RGBA8;
    let engine = new_engine(budget, 1);

    let (doc1, _, _) = engine
        .open_bytes(build_test_pdf(8, OutlineMode::None), None)
        .expect("open doc1");
    let (doc2, _, _) = engine
        .open_bytes(build_test_pdf(3, OutlineMode::None), None)
        .expect("open doc2");

    // Prefetch doc1 around page 4 with radius 1 -> pages 3, 4, 5 (4 tiles per page = 12 tiles <= 16 budget).
    let rendered = engine
        .prefetch_window(doc1, 4, 4, 100, RenderPreset::TypedAcademic)
        .expect("prefetch doc1");
    assert_eq!(rendered, 12);
    let stats = engine.cache_stats().expect("stats");
    assert!(stats.current_bytes <= budget);
    assert_eq!(stats.resident_tiles, 12);

    // Move viewport to page 7 -> pages outside 6..=8 (i.e. 3, 4, 5 = 12 tiles) evicted.
    let evicted = engine
        .evict_outside_window(doc1, 7, 7)
        .expect("evict outside window");
    assert_eq!(evicted, 12);

    // Render 2 tiles on doc2, then shed keeping only page 0 thumbnail.
    for tx in [0_u16, 1] {
        let _ = engine
            .get_or_render_tile(RenderRequest {
                key: TileKey {
                    doc_id: doc2,
                    page_index: 0,
                    tile_x: tx,
                    tile_y: 0,
                    zoom_pct: 100,
                },
                priority: TilePriority::Visible,
                preset: RenderPreset::TypedAcademic,
            })
            .expect("doc2 tile");
    }
    let shed = engine
        .shed_inactive_doc(doc2, Some(0))
        .expect("shed inactive doc keeping thumbnail");
    assert_eq!(shed, 1);
    assert_eq!(engine.cache_stats().expect("stats").resident_tiles, 1);

    let shed_all = engine
        .shed_inactive_doc(doc2, None)
        .expect("shed remaining thumbnail");
    assert_eq!(shed_all, 1);
    assert_eq!(engine.cache_stats().expect("stats").resident_tiles, 0);
}

fn build_zero_page_pdf() -> Vec<u8> {
    let mut zero_page_doc = Document::with_version("1.7");
    let pages_id = zero_page_doc.add_object(dictionary! {
        "Type" => "Pages",
        "Count" => 0,
        "Kids" => Vec::<Object>::new(),
    });
    let cat_id = zero_page_doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    zero_page_doc.trailer.set("Root", cat_id);
    let mut zero_bytes = Vec::new();
    zero_page_doc
        .save_to(&mut zero_bytes)
        .expect("save zero-page pdf");
    zero_bytes
}

fn build_extreme_mediabox_pdf() -> Vec<u8> {
    let mut huge_doc = Document::with_version("1.7");
    let huge_pages = huge_doc.new_object_id();
    let huge_page = huge_doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => huge_pages,
        "MediaBox" => vec![0.into(), 0.into(), 10_000_000.into(), 10_000_000.into()],
    });
    huge_doc.objects.insert(
        huge_pages,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![huge_page.into()],
        }),
    );
    let huge_cat = huge_doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => huge_pages,
    });
    huge_doc.trailer.set("Root", huge_cat);
    let mut huge_bytes = Vec::new();
    huge_doc.save_to(&mut huge_bytes).expect("save huge pdf");
    huge_bytes
}

#[test]
fn handles_malformed_encrypted_and_out_of_bounds_inputs_without_panicking() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    assert!(matches!(
        engine.open_bytes(Vec::new(), None),
        Err(EngineError::MalformedDocument { .. })
    ));

    let empty_file = temp_test_path("empty.pdf");
    fs::write(&empty_file, b"").expect("write empty file");
    let empty_res = engine.open_file(&empty_file, None);
    let _ = fs::remove_file(&empty_file);
    assert!(matches!(
        empty_res,
        Err(EngineError::MalformedDocument { .. })
    ));

    assert!(matches!(
        engine.open_bytes(b"%PDF-1.7\ngarbage".to_vec(), None),
        Err(EngineError::MalformedDocument { .. })
    ));
    assert!(matches!(
        engine.open_bytes(build_zero_page_pdf(), None),
        Err(EngineError::MalformedDocument { .. })
    ));
    assert!(matches!(
        engine.open_bytes(build_extreme_mediabox_pdf(), None),
        Err(EngineError::MalformedDocument { .. })
    ));

    let mut enc_doc =
        Document::load_mem(&build_test_pdf(1, OutlineMode::None)).expect("reload pdf");
    enc_doc.trailer.set(
        "ID",
        vec![
            Object::string_literal("0123456789abcdef"),
            Object::string_literal("0123456789abcdef"),
        ],
    );
    let enc_state = EncryptionState::try_from(EncryptionVersion::V2 {
        document: &enc_doc,
        key_length: 128,
        owner_password: "owner_secret_password",
        user_password: "user123",
        permissions: Permissions::all(),
    })
    .expect("create encryption state");
    enc_doc.encrypt(&enc_state).expect("encrypt pdf");
    let mut enc_bytes = Vec::new();
    enc_doc.save_to(&mut enc_bytes).expect("save encrypted pdf");

    assert!(matches!(
        engine.open_bytes(enc_bytes.clone(), None),
        Err(EngineError::EncryptedDocument)
    ));
    assert!(matches!(
        engine.open_bytes(enc_bytes.clone(), Some("wrong")),
        Err(EngineError::EncryptedDocument)
    ));
    let (enc_id, _, _) = engine
        .open_bytes(enc_bytes, Some("user123"))
        .expect("correct password unlocks PDF");

    // Out-of-bounds page / zoom / unknown doc checks.
    assert!(matches!(
        engine.extract_page_text(enc_id, 99),
        Err(EngineError::InvalidPageIndex { .. })
    ));
    assert!(matches!(
        engine.get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id: enc_id,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: MIN_ZOOM_PCT - 1,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        }),
        Err(EngineError::UnsupportedZoom { .. })
    ));
    assert!(matches!(
        engine.close_document(999_999),
        Err(EngineError::UnknownDocument { .. })
    ));
}

#[test]
fn handles_rotated_pages_and_cyclic_outlines_safely() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let content_id = doc.add_object(Stream::new(dictionary! {}, Vec::new()));
    let rotated_page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        "Rotate" => 90,
        "Contents" => content_id,
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![rotated_page_id.into()],
        }),
    );

    // Build a cyclic outline where node1 -> Next -> node2 -> Next -> node1.
    let outlines_id = doc.new_object_id();
    let node1_id = doc.new_object_id();
    let node2_id = doc.new_object_id();
    doc.objects.insert(
        node1_id,
        Object::Dictionary(dictionary! {
            "Title" => Object::string_literal("Loop A"),
            "Parent" => outlines_id,
            "Next" => node2_id,
            "Dest" => vec![rotated_page_id.into(), Object::Name("Fit".into())],
        }),
    );
    doc.objects.insert(
        node2_id,
        Object::Dictionary(dictionary! {
            "Title" => Object::string_literal("Loop B"),
            "Parent" => outlines_id,
            "Next" => node1_id,
            "Dest" => vec![rotated_page_id.into(), Object::Name("Fit".into())],
        }),
    );
    doc.objects.insert(
        outlines_id,
        Object::Dictionary(dictionary! {
            "Type" => "Outlines",
            "First" => node1_id,
            "Last" => node2_id,
            "Count" => 2,
        }),
    );
    let cat_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
        "Outlines" => outlines_id,
    });
    doc.trailer.set("Root", cat_id);

    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).expect("save rotated/cyclic pdf");

    let (doc_id, _, metrics) = engine
        .open_bytes(bytes, None)
        .expect("rotated/cyclic PDF opens safely");
    assert_eq!(metrics[0].rotation_deg, 90);
    assert!((metrics[0].width_pt - 800.0).abs() < 0.01);
    assert!((metrics[0].height_pt - 600.0).abs() < 0.01);

    let outline = engine
        .outline_tree(doc_id)
        .expect("cyclic outline terminates cleanly");
    assert_eq!(outline.len(), 2);
    assert_eq!(outline[0].title, "Loop A");
    assert_eq!(outline[1].title, "Loop B");

    // Edge tile (1, 1) on rotated 800x600 page -> 288x88 px.
    let tile = engine
        .get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 1,
                tile_y: 1,
                zoom_pct: 100,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        })
        .expect("rotated edge tile renders");
    assert_eq!(tile.width(), 288);
    assert_eq!(tile.height(), 88);
}
