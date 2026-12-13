//! Integration tests for `kite-utils` offline document toolkit:
//! PDF merge & page surgery, images-to-PDF & batch page image export,
//! and PDF-to-PPTX export in both lossless visual and editable layout modes.

#![expect(
    clippy::expect_used,
    reason = "Integration tests use expect with descriptive failure messages"
)]

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use image::{ExtendedColorType, GenericImageView, ImageEncoder, Rgb, RgbImage, Rgba, RgbaImage};
use kite_core_types::{
    CacheConfig, DocId, PageIndex, RenderPreset, RenderRequest, TileKey, TilePriority,
    TILE_BYTES_RGBA8,
};
use kite_pdf_engine::{PdfEngine, PdfEngineConfig};
use kite_utils::{
    export_pages_as_images, export_pdf_to_pptx, images_to_pdf, merge_pdfs, render_page_at_dpi_rgba,
    reorder_split_delete_pages, split_pdf_ranges, ExportImageFormat, ExportPagesOptions,
    ImageInput, ImagesToPdfOptions, MergeSource, PageEditOp, PageSizePreset, PptxExportMode,
    UtilsError,
};
use lopdf::content::{Content, Operation};
use lopdf::{dictionary, Bookmark, Document, Object, ObjectId, Stream};
use zip::ZipArchive;

static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(0);

const REQUIRED_OOXML_ENTRIES: [&str; 10] = [
    "[Content_Types].xml",
    "_rels/.rels",
    "ppt/presentation.xml",
    "ppt/_rels/presentation.xml.rels",
    "ppt/slideMasters/slideMaster1.xml",
    "ppt/slideLayouts/slideLayout1.xml",
    "ppt/theme/theme1.xml",
    "ppt/slides/slide1.xml",
    "ppt/slides/_rels/slide1.xml.rels",
    "ppt/media/image1.png",
];

fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = if ext.is_empty() {
        format!("kitepdf_m4_{prefix}_{}_{nanos}_{seq}", std::process::id())
    } else {
        format!(
            "kitepdf_m4_{prefix}_{}_{nanos}_{seq}.{ext}",
            std::process::id()
        )
    };
    std::env::temp_dir().join(file_name)
}

fn new_test_engine() -> PdfEngine {
    PdfEngine::new(PdfEngineConfig {
        cache_config: CacheConfig {
            max_bytes: 16 * TILE_BYTES_RGBA8,
            window_radius: 1,
        },
        pdfium_dir: None,
    })
    .expect("PDFium engine must initialize for integration tests")
}

fn has_non_white_pixels(rgba: &[u8]) -> bool {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[0] < 245 || px[1] < 245 || px[2] < 245)
}

fn assert_page_renders_non_white(engine: &PdfEngine, doc_id: DocId, page_index: PageIndex) {
    let tile = engine
        .get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        })
        .expect("PdfEngine must render page tile");
    assert!(
        has_non_white_pixels(tile.rgba()),
        "rendered tile on page {page_index} must contain non-white content"
    );
}

fn build_synthetic_annotated_pdf(
    page_labels: &[&str],
    bookmark_prefix: &str,
    accent_rgb: (f32, f32, f32),
) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_root_id = doc.new_object_id();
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

    let mut page_ids = Vec::with_capacity(page_labels.len());
    for (idx, label) in page_labels.iter().enumerate() {
        let content = Content {
            operations: vec![
                Operation::new(
                    "rg",
                    vec![
                        accent_rgb.0.into(),
                        accent_rgb.1.into(),
                        accent_rgb.2.into(),
                    ],
                ),
                Operation::new(
                    "re",
                    vec![72.0.into(), 300.0.into(), 220.0.into(), 180.0.into()],
                ),
                Operation::new("f", vec![]),
                Operation::new("BT", vec![]),
                Operation::new("rg", vec![0.0.into(), 0.0.into(), 0.0.into()]),
                Operation::new("Tf", vec!["F1".into(), 16.0.into()]),
                Operation::new("Td", vec![72.0.into(), 700.0.into()]),
                Operation::new("Tj", vec![Object::string_literal(*label)]),
                Operation::new("ET", vec![]),
            ],
        };
        let encoded = content.encode().expect("encode PDF page content");
        let content_id = doc.add_object(Stream::new(dictionary! {}, encoded));

        let annot_id = doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Text",
            "Rect" => vec![90.into(), 90.into(), 130.into(), 130.into()],
            "Contents" => Object::string_literal(format!("{bookmark_prefix}-Note-{idx}")),
        });

        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_root_id,
            "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
            "Contents" => content_id,
            "Resources" => resources_id,
            "Annots" => vec![Object::Reference(annot_id)],
        });
        page_ids.push(page_id);
    }

    let kids: Vec<Object> = page_ids.iter().copied().map(Object::Reference).collect();
    doc.set_object(
        pages_root_id,
        dictionary! {
            "Type" => "Pages",
            "Count" => i64::try_from(page_ids.len()).unwrap_or(0),
            "Kids" => kids,
        },
    );

    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_root_id,
    });
    doc.trailer.set("Root", catalog_id);

    for (idx, label) in page_labels.iter().enumerate() {
        doc.add_bookmark(
            Bookmark::new(
                format!("{bookmark_prefix}:{label}"),
                [0.0, 0.0, 0.0],
                0,
                page_ids[idx],
            ),
            None,
        );
    }
    if let Some(outline_id) = doc.build_outline() {
        if let Ok(cat) = doc.get_dictionary_mut(catalog_id) {
            cat.set("Outlines", outline_id);
        }
    }

    let mut out = Vec::new();
    doc.save_to(&mut out).expect("save synthetic PDF");
    out
}

fn verify_merged_pdf(engine: &PdfEngine, merged: &[u8]) {
    let merged_doc = Document::load_mem(merged).expect("merged PDF must parse via lopdf");
    let merged_pages: Vec<ObjectId> = merged_doc.page_iter().collect();
    assert_eq!(
        merged_pages.len(),
        4,
        "merged PDF must contain 2 pages from DocA + 2 selected pages from DocB"
    );
    for (idx, page_id) in merged_pages.iter().enumerate() {
        let annots = merged_doc
            .get_page_annotations(*page_id)
            .expect("merged page must preserve annotations");
        assert_eq!(
            annots.len(),
            1,
            "merged page {idx} must keep its single annotation"
        );
    }

    let (doc_id, _meta, metrics) = engine
        .open_bytes(merged.to_vec(), None)
        .expect("PdfEngine must open merged PDF");
    assert_eq!(
        metrics.len(),
        4,
        "PdfEngine must report 4 pages in merged PDF"
    );

    let outlines = engine
        .outline_tree(doc_id)
        .expect("PdfEngine must extract remapped outlines from merged PDF");
    let outline_titles: Vec<&str> = outlines.iter().map(|n| n.title.as_str()).collect();
    assert_eq!(
        outline_titles,
        vec![
            "DocA:AlphaOne",
            "DocA:AlphaTwo",
            "DocB:BetaOne",
            "DocB:BetaThree"
        ],
        "merged PDF outlines must remap kept destinations in order"
    );
    for node in &outlines {
        assert!(
            node.page_index.is_some_and(|p| p < 4),
            "outline '{}' must point to a valid merged page index",
            node.title
        );
    }

    for page_index in 0..4_u32 {
        assert_page_renders_non_white(engine, doc_id, page_index);
    }
    let search_hits = engine
        .search_text(doc_id, "BetaThree", 16)
        .expect("search_text must succeed on merged PDF");
    assert!(
        search_hits.iter().any(|h| h.page_index == 2),
        "merged page 2 must preserve selected DocB page 3 text"
    );
    engine.close_document(doc_id).expect("close merged doc");
}

fn verify_surgery_and_splits(engine: &PdfEngine, merged: &[u8]) {
    let edited = reorder_split_delete_pages(
        merged,
        &[
            PageEditOp {
                page_index: 3,
                rotate_cw_deg: 90,
            },
            PageEditOp {
                page_index: 0,
                rotate_cw_deg: 180,
            },
            PageEditOp {
                page_index: 2,
                rotate_cw_deg: 270,
            },
        ],
    )
    .expect("reorder_split_delete_pages must succeed");

    let edited_lopdf = Document::load_mem(&edited).expect("edited PDF must load via lopdf");
    let edited_pages: Vec<ObjectId> = edited_lopdf.page_iter().collect();
    assert_eq!(
        edited_pages.len(),
        3,
        "edited PDF must have 3 kept pages after deleting page index 1"
    );
    for (idx, page_id) in edited_pages.iter().enumerate() {
        assert_eq!(
            edited_lopdf
                .get_page_annotations(*page_id)
                .expect("edited page annotations")
                .len(),
            1,
            "edited page {idx} must preserve annotation after surgery"
        );
    }

    let (edited_doc_id, _meta, edited_metrics) = engine
        .open_bytes(edited, None)
        .expect("PdfEngine must open edited PDF");
    assert_eq!(
        edited_metrics.len(),
        3,
        "PdfEngine must report 3 pages after surgery"
    );
    assert_eq!(
        edited_metrics[0].rotation_deg, 90,
        "page 0 rotation must be 90"
    );
    assert_eq!(
        edited_metrics[1].rotation_deg, 180,
        "page 1 rotation must be 180"
    );
    assert_eq!(
        edited_metrics[2].rotation_deg, 270,
        "page 2 rotation must be 270"
    );

    let edited_outlines = engine
        .outline_tree(edited_doc_id)
        .expect("outline_tree must extract surviving outlines");
    let kept_titles: HashSet<&str> = edited_outlines.iter().map(|n| n.title.as_str()).collect();
    assert!(
        kept_titles.contains("DocA:AlphaOne")
            && kept_titles.contains("DocB:BetaOne")
            && kept_titles.contains("DocB:BetaThree")
            && !kept_titles.contains("DocA:AlphaTwo"),
        "deleted page bookmark must be pruned while kept bookmarks survive: {kept_titles:?}"
    );
    assert_page_renders_non_white(engine, edited_doc_id, 0);
    engine
        .close_document(edited_doc_id)
        .expect("close edited doc");

    let split_parts =
        split_pdf_ranges(merged, &[(0, 1), (2, 3)]).expect("split_pdf_ranges must succeed");
    assert_eq!(split_parts.len(), 2, "must produce 2 split PDFs");
    for (idx, part_bytes) in split_parts.iter().enumerate() {
        let (part_id, _meta, part_metrics) = engine
            .open_bytes(part_bytes.clone(), None)
            .expect("split PDF part must open in PdfEngine");
        assert_eq!(
            part_metrics.len(),
            2,
            "split part {idx} must contain exactly 2 pages"
        );
        assert_page_renders_non_white(engine, part_id, 0);
        engine.close_document(part_id).expect("close split part");
    }
}

fn verify_merge_surgery_errors(pdf_a: Vec<u8>, merged: &[u8]) {
    assert!(
        matches!(merge_pdfs(&[]), Err(UtilsError::EmptyInput(_))),
        "empty merge sources must return UtilsError::EmptyInput"
    );
    assert!(
        matches!(
            merge_pdfs(&[MergeSource {
                pdf_bytes: pdf_a,
                pages: Some(vec![99]),
            }]),
            Err(UtilsError::InvalidPageIndex {
                page_index: 99,
                page_count: 2
            })
        ),
        "out-of-bounds merge page index must return UtilsError::InvalidPageIndex"
    );
    assert!(
        matches!(
            reorder_split_delete_pages(
                merged,
                &[PageEditOp {
                    page_index: 4,
                    rotate_cw_deg: 0,
                }]
            ),
            Err(UtilsError::InvalidPageIndex {
                page_index: 4,
                page_count: 4
            })
        ),
        "out-of-bounds surgery page index must return UtilsError::InvalidPageIndex"
    );
    assert!(
        matches!(
            split_pdf_ranges(merged, &[(2, 1)]),
            Err(UtilsError::InvalidRange {
                start_page: 2,
                end_page: 1,
                page_count: 4
            })
        ),
        "inverted split range must return UtilsError::InvalidRange"
    );
    assert!(
        matches!(
            split_pdf_ranges(merged, &[(0, 4)]),
            Err(UtilsError::InvalidRange {
                start_page: 0,
                end_page: 4,
                page_count: 4
            })
        ),
        "out-of-bounds split range must return UtilsError::InvalidRange"
    );
}

#[test]
fn merge_and_page_surgery_preserve_content_outlines_and_annotations() {
    let pdf_a = build_synthetic_annotated_pdf(&["AlphaOne", "AlphaTwo"], "DocA", (0.85, 0.2, 0.2));
    let pdf_b = build_synthetic_annotated_pdf(
        &["BetaOne", "BetaTwo", "BetaThree"],
        "DocB",
        (0.15, 0.45, 0.85),
    );

    let merged = merge_pdfs(&[
        MergeSource {
            pdf_bytes: pdf_a.clone(),
            pages: None,
        },
        MergeSource {
            pdf_bytes: pdf_b,
            pages: Some(vec![2, 0]),
        },
    ])
    .expect("merge_pdfs must combine two multi-page PDFs");

    let engine = new_test_engine();
    verify_merged_pdf(&engine, &merged);
    verify_surgery_and_splits(&engine, &merged);
    verify_merge_surgery_errors(pdf_a, &merged);
}

fn encode_png_rgba(width: u32, height: u32) -> Vec<u8> {
    let mut img = RgbaImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = if (x + y) % 3 == 0 {
            Rgba([220, 45, 60, 180])
        } else {
            Rgba([30, 90, 210, 255])
        };
    }
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(img.as_raw(), width, height, ExtendedColorType::Rgba8)
        .expect("encode synthetic PNG");
    out
}

fn encode_jpeg_rgb(width: u32, height: u32) -> Vec<u8> {
    let mut img = RgbImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = u8::try_from((x * 7 + 40) % 256).unwrap_or(0);
        let g = u8::try_from((y * 11 + 30) % 256).unwrap_or(0);
        *px = Rgb([r, g, 190]);
    }
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 88)
        .encode(img.as_raw(), width, height, ExtendedColorType::Rgb8)
        .expect("encode synthetic JPEG");
    out
}

fn encode_webp_rgba(width: u32, height: u32) -> Vec<u8> {
    let mut img = RgbaImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let g = u8::try_from(((x + y) * 5 + 50) % 256).unwrap_or(0);
        *px = Rgba([20, g, 140, 255]);
    }
    let mut out = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut out)
        .encode(img.as_raw(), width, height, ExtendedColorType::Rgba8)
        .expect("encode synthetic WebP");
    out
}

fn verify_compiled_preset(
    engine: &PdfEngine,
    inputs: &[ImageInput],
    preset: PageSizePreset,
    margin_pt: f32,
) -> Vec<u8> {
    let pdf_bytes = images_to_pdf(
        inputs,
        &ImagesToPdfOptions {
            page_size: preset,
            margin_pt,
        },
    )
    .expect("images_to_pdf must compile PNG + JPEG + WebP into PDF");

    let (doc_id, _meta, pages) = engine
        .open_bytes(pdf_bytes.clone(), None)
        .expect("PdfEngine must open compiled image PDF");
    assert_eq!(
        pages.len(),
        3,
        "compiled PDF for {preset:?} must have page_count == 3"
    );

    match preset {
        PageSizePreset::FitImage => {
            assert!(
                (pages[0].width_pt - 120.0).abs() < 0.2 && (pages[0].height_pt - 90.0).abs() < 0.2,
                "FitImage page 0 dimensions must match 160x120 px at 96->72pt"
            );
        }
        PageSizePreset::A4 => {
            assert!(
                (pages[0].width_pt - 595.28).abs() < 0.5
                    && (pages[0].height_pt - 841.89).abs() < 0.5,
                "A4 preset must produce A4 page dimensions"
            );
        }
        PageSizePreset::Letter => {
            assert!(
                (pages[0].width_pt - 612.0).abs() < 0.5 && (pages[0].height_pt - 792.0).abs() < 0.5,
                "Letter preset must produce Letter page dimensions"
            );
        }
        _ => unreachable!("unexpected preset"),
    }

    for page_index in 0..3_u32 {
        assert_page_renders_non_white(engine, doc_id, page_index);
    }
    engine
        .close_document(doc_id)
        .expect("close compiled image PDF");
    pdf_bytes
}

fn verify_batch_export_at_dpi(
    engine: &PdfEngine,
    doc_id: DocId,
    export_root: &Path,
    dpi: u16,
    format: ExportImageFormat,
    subdir: &str,
    expected_ext: &str,
) {
    let out_dir = export_root.join(format!("{dpi}dpi_{subdir}"));
    let paths = export_pages_as_images(
        engine,
        doc_id,
        &ExportPagesOptions {
            pages: vec![0, 1, 2],
            dpi,
            format,
            jpeg_quality: 90,
        },
        &out_dir,
    )
    .expect("batch export_pages_as_images must succeed");

    assert_eq!(
        paths.len(),
        3,
        "batch export at {dpi} DPI ({format:?}) must write 3 files"
    );

    let mut page0_width = 0_u32;
    for (idx, path) in paths.iter().enumerate() {
        assert_eq!(
            path.extension().and_then(|e| e.to_str()),
            Some(expected_ext),
            "exported path must have .{expected_ext} extension"
        );
        let bytes = fs::read(path).expect("read exported image file");
        let decoded = image::load_from_memory(&bytes)
            .expect("exported image file must decode via image crate");
        let (w, h) = decoded.dimensions();
        assert!(
            w > 0 && h > 0,
            "exported page {idx} at {dpi} DPI must have non-zero dimensions"
        );
        assert!(
            has_non_white_pixels(decoded.to_rgba8().as_raw()),
            "exported page {idx} at {dpi} DPI ({format:?}) must contain non-white pixels"
        );
        if idx == 0 {
            page0_width = w;
        }
    }

    if dpi == 300 {
        assert!(
            page0_width >= 490,
            "page 0 (120 pt) at 300 DPI must be ~500 px wide, got {page0_width}"
        );
    } else {
        assert!(
            (240..=260).contains(&page0_width),
            "page 0 (120 pt) at 150 DPI must be ~250 px wide, got {page0_width}"
        );
    }
}

#[test]
fn images_to_pdf_and_batch_page_export_roundtrip() {
    let inputs = vec![
        ImageInput {
            bytes: encode_png_rgba(160, 120),
            label: String::from("sample.png"),
        },
        ImageInput {
            bytes: encode_jpeg_rgb(200, 150),
            label: String::from("sample.jpg"),
        },
        ImageInput {
            bytes: encode_webp_rgba(128, 128),
            label: String::from("sample.webp"),
        },
    ];

    let engine = new_test_engine();
    let fit_pdf_bytes = verify_compiled_preset(&engine, &inputs, PageSizePreset::FitImage, 0.0);
    let _ = verify_compiled_preset(&engine, &inputs, PageSizePreset::A4, 18.0);
    let _ = verify_compiled_preset(&engine, &inputs, PageSizePreset::Letter, 24.0);

    let (doc_id, _meta, _pages) = engine
        .open_bytes(fit_pdf_bytes, None)
        .expect("reopen FitImage PDF for batch export");
    let export_root = unique_temp_path("img_export", "");

    for dpi in [150_u16, 300_u16] {
        for (format, subdir, expected_ext) in [
            (ExportImageFormat::Png, "png", "png"),
            (ExportImageFormat::Webp, "webp", "webp"),
            (ExportImageFormat::Jpeg, "jpeg", "jpg"),
        ] {
            verify_batch_export_at_dpi(
                &engine,
                doc_id,
                &export_root,
                dpi,
                format,
                subdir,
                expected_ext,
            );
        }
    }

    assert!(
        matches!(
            export_pages_as_images(
                &engine,
                doc_id,
                &ExportPagesOptions {
                    pages: vec![0],
                    dpi: 71,
                    format: ExportImageFormat::Png,
                    jpeg_quality: 90,
                },
                &export_root,
            ),
            Err(UtilsError::UnsupportedDpi(71))
        ),
        "DPI below 72 must return UtilsError::UnsupportedDpi"
    );

    let _ = fs::remove_dir_all(&export_root);
    engine.close_document(doc_id).expect("close FitImage PDF");
}

fn build_text_and_image_pdf() -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_root_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });

    let mut rgb_pixels = Vec::with_capacity(16 * 16 * 3);
    for y in 0..16_u8 {
        for x in 0..16_u8 {
            rgb_pixels.extend_from_slice(&[x.saturating_mul(16), y.saturating_mul(16), 210]);
        }
    }
    let mut img_stream = Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Image",
            "Width" => 16,
            "Height" => 16,
            "ColorSpace" => "DeviceRGB",
            "BitsPerComponent" => 8,
        },
        rgb_pixels,
    );
    let _ = img_stream.compress();
    let img_id = doc.add_object(img_stream);

    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! { "F1" => font_id },
        "XObject" => dictionary! { "Im0" => img_id },
    });

    let content = Content {
        operations: vec![
            Operation::new("q", vec![]),
            Operation::new(
                "cm",
                vec![
                    144.0.into(),
                    0.0.into(),
                    0.0.into(),
                    144.0.into(),
                    72.0.into(),
                    360.0.into(),
                ],
            ),
            Operation::new("Do", vec!["Im0".into()]),
            Operation::new("Q", vec![]),
            Operation::new("BT", vec![]),
            Operation::new("Tf", vec!["F1".into(), 18.0.into()]),
            Operation::new("Td", vec![72.0.into(), 700.0.into()]),
            Operation::new("Tj", vec![Object::string_literal("KitePDF M4 PPTX Audit")]),
            Operation::new("ET", vec![]),
        ],
    };
    let content_id = doc.add_object(Stream::new(
        dictionary! {},
        content.encode().expect("encode PPTX test content"),
    ));
    let page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_root_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Contents" => content_id,
        "Resources" => resources_id,
    });

    doc.set_object(
        pages_root_id,
        dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![Object::Reference(page_id)],
        },
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_root_id,
    });
    doc.trailer.set("Root", catalog_id);

    let mut out = Vec::new();
    doc.save_to(&mut out)
        .expect("save synthetic text+image PDF");
    out
}

fn read_pptx_slide_and_media(pptx_path: &Path) -> (String, image::DynamicImage) {
    let file = File::open(pptx_path).expect("open .pptx archive");
    let mut archive = ZipArchive::new(file).expect(".pptx must be a valid ZIP archive");
    for entry in REQUIRED_OOXML_ENTRIES {
        assert!(
            archive.by_name(entry).is_ok(),
            ".pptx missing required OOXML entry '{entry}'"
        );
    }

    let mut slide_xml = String::new();
    archive
        .by_name("ppt/slides/slide1.xml")
        .expect("slide1.xml exists")
        .read_to_string(&mut slide_xml)
        .expect("read slide1.xml");

    let mut media_bytes = Vec::new();
    archive
        .by_name("ppt/media/image1.png")
        .expect("media/image1.png exists")
        .read_to_end(&mut media_bytes)
        .expect("read ppt/media/image1.png");
    let decoded = image::load_from_memory(&media_bytes)
        .expect("ppt/media/image1.png must decode as a valid PNG");

    (slide_xml, decoded)
}

#[test]
fn pdf_to_pptx_both_modes_produce_valid_ooxml_archives() {
    let pdf_bytes = build_text_and_image_pdf();
    let engine = new_test_engine();
    let (doc_id, _meta, pages) = engine
        .open_bytes(pdf_bytes.clone(), None)
        .expect("PdfEngine must open synthetic text+image PDF");
    assert_eq!(pages.len(), 1, "PPTX test PDF must have 1 page");

    let visual_path = unique_temp_path("visual", "pptx");
    export_pdf_to_pptx(
        &engine,
        doc_id,
        &pdf_bytes,
        PptxExportMode::LosslessVisualSlides,
        150,
        &visual_path,
    )
    .expect("LosslessVisualSlides PPTX export must succeed");
    let (visual_xml, visual_png) = read_pptx_slide_and_media(&visual_path);
    assert!(
        visual_xml.contains("<p:pic>") && visual_xml.contains("r:embed=\"rId2\""),
        "LosslessVisualSlides slide1.xml must contain <p:pic> referencing rId2"
    );
    assert!(
        visual_png.width() > 0 && visual_png.height() > 0,
        "visual slide PNG must have non-zero dimensions"
    );

    let editable_path = unique_temp_path("editable", "pptx");
    export_pdf_to_pptx(
        &engine,
        doc_id,
        &pdf_bytes,
        PptxExportMode::EditableLayoutBlocks,
        150,
        &editable_path,
    )
    .expect("EditableLayoutBlocks PPTX export must succeed");
    let (editable_xml, editable_png) = read_pptx_slide_and_media(&editable_path);
    assert!(
        editable_xml.contains("<a:t>KitePDF M4 PPTX Audit</a:t>"),
        "EditableLayoutBlocks slide1.xml must contain editable <a:t> text run: {editable_xml}"
    );
    assert!(
        editable_xml.contains("<p:pic>") && editable_xml.contains("<a:blip r:embed="),
        "EditableLayoutBlocks slide1.xml must contain embedded <p:pic> image"
    );
    assert_eq!(
        editable_png.dimensions(),
        (16, 16),
        "extracted embedded image in editable .pptx must preserve 16x16 dimensions"
    );

    let _ = fs::remove_file(&visual_path);
    let _ = fs::remove_file(&editable_path);
    engine.close_document(doc_id).expect("close PPTX test PDF");
}

fn build_oversized_page_pdf(width_pt: i64, height_pt: i64) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_root_id = doc.new_object_id();
    let content_id = doc.add_object(Stream::new(dictionary! {}, Vec::new()));
    let page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_root_id,
        "MediaBox" => vec![0.into(), 0.into(), width_pt.into(), height_pt.into()],
        "Contents" => content_id,
    });
    doc.set_object(
        pages_root_id,
        dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![Object::Reference(page_id)],
        },
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_root_id,
    });
    doc.trailer.set("Root", catalog_id);

    let mut out = Vec::new();
    doc.save_to(&mut out).expect("save oversized synthetic PDF");
    out
}

fn build_oversized_embedded_image_pdf(img_width: i64, img_height: i64) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_root_id = doc.new_object_id();
    let img_stream = Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Image",
            "Width" => img_width,
            "Height" => img_height,
            "ColorSpace" => "DeviceRGB",
            "BitsPerComponent" => 8,
        },
        vec![0_u8; 16],
    );
    let img_id = doc.add_object(img_stream);
    let resources_id = doc.add_object(dictionary! {
        "XObject" => dictionary! { "Im0" => img_id },
    });
    let content_id = doc.add_object(Stream::new(dictionary! {}, Vec::new()));
    let page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_root_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Contents" => content_id,
        "Resources" => resources_id,
    });
    doc.set_object(
        pages_root_id,
        dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![Object::Reference(page_id)],
        },
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_root_id,
    });
    doc.trailer.set("Root", catalog_id);

    let mut out = Vec::new();
    doc.save_to(&mut out)
        .expect("save synthetic PDF with oversized image XObject");
    out
}

#[test]
fn oversized_page_exports_fail_gracefully_with_image_encode_error() {
    let engine = new_test_engine();

    let huge_pdf = build_oversized_page_pdf(144_000, 144_000);
    let (huge_doc_id, _meta, _pages) = engine
        .open_bytes(huge_pdf.clone(), None)
        .expect("PdfEngine must open 144_000 x 144_000 pt synthetic PDF");

    assert!(
        matches!(
            render_page_at_dpi_rgba(&engine, huge_doc_id, 0, 72),
            Err(UtilsError::ImageEncode(_))
        ),
        "144_000 x 144_000 pt page at 72 DPI must fail with UtilsError::ImageEncode"
    );
    assert!(
        matches!(
            render_page_at_dpi_rgba(&engine, huge_doc_id, 0, 600),
            Err(UtilsError::ImageEncode(_))
        ),
        "144_000 x 144_000 pt page at 600 DPI must fail with UtilsError::ImageEncode"
    );

    let export_dir = unique_temp_path("oom_guard_imgs", "");
    assert!(
        matches!(
            export_pages_as_images(
                &engine,
                huge_doc_id,
                &ExportPagesOptions {
                    pages: vec![0],
                    dpi: 72,
                    format: ExportImageFormat::Png,
                    jpeg_quality: 90,
                },
                &export_dir,
            ),
            Err(UtilsError::ImageEncode(_))
        ),
        "export_pages_as_images on 144_000 x 144_000 pt page must fail with UtilsError::ImageEncode"
    );
    assert!(
        !export_dir.join("page_1.png").exists(),
        "failed oversized image export must not emit page_1.png"
    );

    let lossless_pptx = unique_temp_path("oom_guard_lossless", "pptx");
    assert!(
        matches!(
            export_pdf_to_pptx(
                &engine,
                huge_doc_id,
                &huge_pdf,
                PptxExportMode::LosslessVisualSlides,
                72,
                &lossless_pptx,
            ),
            Err(UtilsError::ImageEncode(_))
        ),
        "LosslessVisualSlides PPTX export on 144_000 x 144_000 pt page must fail with UtilsError::ImageEncode"
    );
    assert!(
        !lossless_pptx.exists(),
        "failed LosslessVisualSlides PPTX export must not leave an output file"
    );
    let _ = fs::remove_dir_all(&export_dir);
    let _ = fs::remove_file(&lossless_pptx);
    engine
        .close_document(huge_doc_id)
        .expect("close oversized page PDF");
}

#[test]
fn oversized_upscale_and_embedded_image_fail_gracefully_with_image_encode_error() {
    let engine = new_test_engine();

    // 1350 x 1350 pt at 432 DPI is 8100 x 8100 px (~250 MiB, under 256 MiB),
    // but upscaling to 600 DPI would be 11250 x 11250 px (~483 MiB, over 256 MiB).
    let upscale_pdf = build_oversized_page_pdf(1_350, 1_350);
    let (upscale_doc_id, _meta, _pages) = engine
        .open_bytes(upscale_pdf, None)
        .expect("PdfEngine must open 1350 x 1350 pt synthetic PDF");
    assert!(
        matches!(
            render_page_at_dpi_rgba(&engine, upscale_doc_id, 0, 600),
            Err(UtilsError::ImageEncode(_))
        ),
        "600 DPI upscale exceeding 256 MiB must fail with UtilsError::ImageEncode before Lanczos3"
    );
    engine
        .close_document(upscale_doc_id)
        .expect("close upscale boundary PDF");

    let huge_img_pdf = build_oversized_embedded_image_pdf(9_000, 9_000);
    let (img_doc_id, _meta, _pages) = engine
        .open_bytes(huge_img_pdf.clone(), None)
        .expect("PdfEngine must open PDF with oversized embedded image XObject");
    let editable_pptx = unique_temp_path("oom_guard_editable", "pptx");
    assert!(
        matches!(
            export_pdf_to_pptx(
                &engine,
                img_doc_id,
                &huge_img_pdf,
                PptxExportMode::EditableLayoutBlocks,
                150,
                &editable_pptx,
            ),
            Err(UtilsError::ImageEncode(_))
        ),
        "EditableLayoutBlocks PPTX export with 9000 x 9000 embedded image must fail with UtilsError::ImageEncode"
    );
    let _ = fs::remove_file(&editable_pptx);
    engine
        .close_document(img_doc_id)
        .expect("close oversized image XObject PDF");
}
