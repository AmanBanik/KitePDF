//! Exporting PDF pages to ECMA-376 `OpenXML` `.pptx` presentations.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufWriter, Cursor, Write};
use std::path::Path;

use image::{DynamicImage, GrayImage, ImageReader, RgbImage};
use kite_core_types::{DocId, PageIndex, PageRectPt, TextCharBox, MAX_ZOOM_PCT, MIN_ZOOM_PCT};
use kite_pdf_engine::PdfEngine;
use lopdf::content::Content;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::images_to_pdf::{bounded_decode_limits, MAX_DECODE_DIMENSION_PX};
use crate::page_export::{
    create_exclusive_temp_file, encode_png_rgba, render_page_at_dpi_rgba,
    validate_export_rgba_bytes,
};
use crate::UtilsError;

const EMU_PER_PT: f64 = 12_700.0;
const MIN_EXPORT_DPI: u16 = 72;
const MAX_EXPORT_DPI: u16 = 600;
const MAX_IMAGE_STREAM_BYTES: usize = 64 * 1024 * 1024;
const MAX_PARENT_HOPS: usize = 64;

/// Presentation generation mode for [`export_pdf_to_pptx`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PptxExportMode {
    /// Renders each PDF page as a crisp full-bleed `PNG` slide image (`<p:pic>`).
    #[default]
    LosslessVisualSlides,
    /// Reconstructs editable text boxes (`<p:sp>`) from extracted text runs and embeds
    /// decodable PDF raster image `XObjects` (`<p:pic>`).
    EditableLayoutBlocks,
}

#[derive(Debug, Clone)]
struct TextSpan {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    avg_height: f32,
    text: String,
}

#[derive(Debug, Clone)]
struct TextBlock {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    avg_height: f32,
    lines: Vec<String>,
}

#[derive(Debug, Clone)]
struct ExtractedImageAsset {
    png_bytes: Vec<u8>,
    rect_pt: PageRectPt,
}

/// Exports an opened PDF document to an ECMA-376 `.pptx` presentation archive at `output_path`.
///
/// Supports both [`PptxExportMode::LosslessVisualSlides`] (single-page bounded PNG rendering)
/// and [`PptxExportMode::EditableLayoutBlocks`] (grouped editable text boxes plus extracted
/// raster image `XObjects`).
///
/// # Errors
/// Returns [`UtilsError::EmptyInput`] if `pdf_bytes` is empty;
/// [`UtilsError::UnsupportedDpi`] if `dpi` is outside `72..=600`;
/// [`UtilsError::PdfParse`] if `pdf_bytes` cannot be parsed or has zero pages;
/// [`UtilsError::Engine`] if `PDFium` rendering or text extraction fails;
/// [`UtilsError::ImageEncode`] if PNG encoding fails;
/// [`UtilsError::ArchiveWrite`] if writing the `.pptx` ZIP entries fails; or
/// [`UtilsError::Io`] if creating or writing `output_path` fails.
pub fn export_pdf_to_pptx(
    engine: &PdfEngine,
    doc_id: DocId,
    pdf_bytes: &[u8],
    mode: PptxExportMode,
    dpi: u16,
    output_path: &Path,
) -> Result<(), UtilsError> {
    if pdf_bytes.is_empty() {
        return Err(UtilsError::EmptyInput("pdf_bytes must not be empty"));
    }
    if !(MIN_EXPORT_DPI..=MAX_EXPORT_DPI).contains(&dpi) {
        return Err(UtilsError::UnsupportedDpi(dpi));
    }

    let doc = Document::load_mem(pdf_bytes).map_err(|err| UtilsError::PdfParse(err.to_string()))?;
    let page_ids: Vec<ObjectId> = doc.page_iter().collect();
    if page_ids.is_empty() {
        return Err(UtilsError::PdfParse(String::from(
            "PDF contains zero pages",
        )));
    }

    let page_sizes: Vec<(f64, f64)> = page_ids
        .iter()
        .map(|&page_id| resolve_page_dimensions_pt(&doc, page_id))
        .collect();
    if mode == PptxExportMode::LosslessVisualSlides {
        for &(w_pt, h_pt) in &page_sizes {
            validate_lossless_slide_budget(w_pt, h_pt, dpi)?;
        }
    }
    let (first_width_pt, first_height_pt) = page_sizes[0];
    let slide_width_emu = pt_to_emu_i64(first_width_pt).max(12_700);
    let slide_height_emu = pt_to_emu_i64(first_height_pt).max(12_700);

    let parent_dir = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let (tmp_path, file) = create_exclusive_temp_file(parent_dir, "kitepdf-pptx")?;

    let write_result = write_pptx_archive(
        file,
        engine,
        doc_id,
        &doc,
        &page_ids,
        &page_sizes,
        mode,
        dpi,
        (slide_width_emu, slide_height_emu),
    );

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, output_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(UtilsError::Io(err));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Archive writer helper threads PDF engine, parsed doc, slide sizes, and target file cleanly"
)]
fn write_pptx_archive(
    file: fs::File,
    engine: &PdfEngine,
    doc_id: DocId,
    doc: &Document,
    page_ids: &[ObjectId],
    page_sizes: &[(f64, f64)],
    mode: PptxExportMode,
    dpi: u16,
    (slide_width_emu, slide_height_emu): (i64, i64),
) -> Result<(), UtilsError> {
    let writer = BufWriter::new(file);
    let mut zip = ZipWriter::new(writer);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    write_static_package_parts(&mut zip, options)?;

    let mut media_counter: usize = 0;
    let slide_count = page_ids.len();

    for (idx, (&page_id, &(page_width_pt, page_height_pt))) in
        page_ids.iter().zip(page_sizes.iter()).enumerate()
    {
        let page_index = PageIndex::try_from(idx)
            .map_err(|_| UtilsError::PdfParse(String::from("page count exceeds u32")))?;
        let slide_num = idx.saturating_add(1);

        let slide_rels_start = vec![(
            String::from("rId1"),
            String::from(
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout",
            ),
            String::from("../slideLayouts/slideLayout1.xml"),
        )];

        let (shape_xml, slide_rels) = match mode {
            PptxExportMode::LosslessVisualSlides => build_lossless_slide(
                engine,
                doc_id,
                page_index,
                slide_num,
                dpi,
                (page_width_pt, page_height_pt),
                (slide_width_emu, slide_height_emu),
                &mut media_counter,
                &mut zip,
                options,
                slide_rels_start,
            )?,
            PptxExportMode::EditableLayoutBlocks => build_editable_slide(
                engine,
                doc_id,
                doc,
                page_id,
                page_index,
                (page_width_pt, page_height_pt),
                (slide_width_emu, slide_height_emu),
                &mut media_counter,
                &mut zip,
                options,
                slide_rels_start,
            )?,
        };

        let slide_xml = build_slide_xml(&shape_xml);
        let slide_rels_xml = build_rels_xml(&slide_rels);
        write_zip_entry(
            &mut zip,
            &format!("ppt/slides/slide{slide_num}.xml"),
            slide_xml.as_bytes(),
            options,
        )?;
        write_zip_entry(
            &mut zip,
            &format!("ppt/slides/_rels/slide{slide_num}.xml.rels"),
            slide_rels_xml.as_bytes(),
            options,
        )?;
    }

    write_presentation_manifest(
        &mut zip,
        options,
        slide_count,
        slide_width_emu,
        slide_height_emu,
    )?;
    let buf_writer = zip
        .finish()
        .map_err(|err| UtilsError::ArchiveWrite(err.to_string()))?;
    let finished_file = buf_writer
        .into_inner()
        .map_err(|err| UtilsError::Io(err.into_error()))?;
    finished_file.sync_all()?;
    Ok(())
}

fn write_presentation_manifest<W: Write + std::io::Seek>(
    zip: &mut ZipWriter<W>,
    options: SimpleFileOptions,
    slide_count: usize,
    slide_width_emu: i64,
    slide_height_emu: i64,
) -> Result<(), UtilsError> {
    let pres_xml = build_presentation_xml(slide_count, slide_width_emu, slide_height_emu);
    let pres_rels_xml = build_presentation_rels_xml(slide_count);
    let content_types_xml = build_content_types_xml(slide_count);

    write_zip_entry(zip, "ppt/presentation.xml", pres_xml.as_bytes(), options)?;
    write_zip_entry(
        zip,
        "ppt/_rels/presentation.xml.rels",
        pres_rels_xml.as_bytes(),
        options,
    )?;
    write_zip_entry(
        zip,
        "[Content_Types].xml",
        content_types_xml.as_bytes(),
        options,
    )?;
    Ok(())
}

type RelEntry = (String, String, String);

#[expect(
    clippy::too_many_arguments,
    reason = "Slide builder threads ZIP archive, media counter, and slide geometry cleanly"
)]
fn build_lossless_slide<W: Write + std::io::Seek>(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    slide_num: usize,
    dpi: u16,
    (page_width_pt, page_height_pt): (f64, f64),
    (slide_width_emu, slide_height_emu): (i64, i64),
    media_counter: &mut usize,
    zip: &mut ZipWriter<W>,
    options: SimpleFileOptions,
    mut slide_rels: Vec<RelEntry>,
) -> Result<(String, Vec<RelEntry>), UtilsError> {
    validate_lossless_slide_budget(page_width_pt, page_height_pt, dpi)?;
    let (w_px, h_px, rgba) = render_page_at_dpi_rgba(engine, doc_id, page_index, dpi)?;
    let png_bytes = encode_png_rgba(&rgba, w_px, h_px)?;
    drop(rgba);

    *media_counter = media_counter.saturating_add(1);
    let media_num = *media_counter;
    let media_path = format!("ppt/media/image{media_num}.png");
    write_zip_entry(zip, &media_path, &png_bytes, options)?;
    drop(png_bytes);

    let rel_id = String::from("rId2");
    slide_rels.push((
        rel_id.clone(),
        String::from("http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"),
        format!("../media/image{media_num}.png"),
    ));

    let (offset_x, offset_y, extent_w, extent_h) = fit_page_in_slide_emu(
        page_width_pt,
        page_height_pt,
        slide_width_emu,
        slide_height_emu,
    );
    let mut shape_xml = String::new();
    append_pic_xml(
        &mut shape_xml,
        2,
        &format!("SlideImage{slide_num}"),
        &rel_id,
        offset_x,
        offset_y,
        extent_w,
        extent_h,
    );
    Ok((shape_xml, slide_rels))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Slide builder threads ZIP archive, PDF doc, media counter, and slide geometry cleanly"
)]
fn build_editable_slide<W: Write + std::io::Seek>(
    engine: &PdfEngine,
    doc_id: DocId,
    doc: &Document,
    page_id: ObjectId,
    page_index: PageIndex,
    (page_width_pt, page_height_pt): (f64, f64),
    (slide_width_emu, slide_height_emu): (i64, i64),
    media_counter: &mut usize,
    zip: &mut ZipWriter<W>,
    options: SimpleFileOptions,
    mut slide_rels: Vec<RelEntry>,
) -> Result<(String, Vec<RelEntry>), UtilsError> {
    let chars = engine.extract_page_text(doc_id, page_index)?;
    let blocks = group_chars_into_blocks(&chars);
    let images = extract_page_images_for_slide(doc, page_id, page_width_pt, page_height_pt)?;

    let mut shape_xml = String::new();
    let mut next_shape_id: u32 = 2;
    let mut next_rel_idx: usize = 2;

    for asset in images {
        *media_counter = media_counter.saturating_add(1);
        let media_num = *media_counter;
        let media_path = format!("ppt/media/image{media_num}.png");
        write_zip_entry(zip, &media_path, &asset.png_bytes, options)?;

        let rel_id = format!("rId{next_rel_idx}");
        next_rel_idx = next_rel_idx.saturating_add(1);
        slide_rels.push((
            rel_id.clone(),
            String::from(
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            ),
            format!("../media/image{media_num}.png"),
        ));

        let (offset_x, offset_y, extent_w, extent_h) = map_rect_pt_to_slide_emu(
            asset.rect_pt,
            page_width_pt,
            page_height_pt,
            slide_width_emu,
            slide_height_emu,
        );
        append_pic_xml(
            &mut shape_xml,
            next_shape_id,
            &format!("Image{media_num}"),
            &rel_id,
            offset_x,
            offset_y,
            extent_w,
            extent_h,
        );
        next_shape_id = next_shape_id.saturating_add(1);
    }

    for (block_idx, block) in blocks.iter().enumerate() {
        let rect = PageRectPt {
            left: block.left,
            top: block.top,
            right: block.right,
            bottom: block.bottom,
        };
        let (offset_x, offset_y, extent_w, extent_h) = map_rect_pt_to_slide_emu(
            rect,
            page_width_pt,
            page_height_pt,
            slide_width_emu,
            slide_height_emu,
        );
        append_textbox_xml(
            &mut shape_xml,
            next_shape_id,
            &format!("TextBox{}", block_idx.saturating_add(1)),
            offset_x,
            offset_y,
            extent_w,
            extent_h,
            block,
        );
        next_shape_id = next_shape_id.saturating_add(1);
    }

    Ok((shape_xml, slide_rels))
}

fn write_zip_entry<W: Write + std::io::Seek>(
    zip: &mut ZipWriter<W>,
    name: &str,
    data: &[u8],
    options: SimpleFileOptions,
) -> Result<(), UtilsError> {
    zip.start_file(name, options)
        .map_err(|err| UtilsError::ArchiveWrite(format!("{name}: {err}")))?;
    zip.write_all(data)?;
    Ok(())
}

fn write_static_package_parts<W: Write + std::io::Seek>(
    zip: &mut ZipWriter<W>,
    options: SimpleFileOptions,
) -> Result<(), UtilsError> {
    let root_rels = build_rels_xml(&[(
        String::from("rId1"),
        String::from(
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
        ),
        String::from("ppt/presentation.xml"),
    )]);
    write_zip_entry(zip, "_rels/.rels", root_rels.as_bytes(), options)?;

    write_zip_entry(
        zip,
        "ppt/slideMasters/slideMaster1.xml",
        SLIDE_MASTER_XML.as_bytes(),
        options,
    )?;
    let master_rels = build_rels_xml(&[
        (
            String::from("rId1"),
            String::from(
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout",
            ),
            String::from("../slideLayouts/slideLayout1.xml"),
        ),
        (
            String::from("rId2"),
            String::from(
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme",
            ),
            String::from("../theme/theme1.xml"),
        ),
    ]);
    write_zip_entry(
        zip,
        "ppt/slideMasters/_rels/slideMaster1.xml.rels",
        master_rels.as_bytes(),
        options,
    )?;

    write_zip_entry(
        zip,
        "ppt/slideLayouts/slideLayout1.xml",
        SLIDE_LAYOUT_XML.as_bytes(),
        options,
    )?;
    let layout_rels = build_rels_xml(&[(
        String::from("rId1"),
        String::from(
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster",
        ),
        String::from("../slideMasters/slideMaster1.xml"),
    )]);
    write_zip_entry(
        zip,
        "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
        layout_rels.as_bytes(),
        options,
    )?;

    write_zip_entry(zip, "ppt/theme/theme1.xml", THEME_XML.as_bytes(), options)?;
    Ok(())
}

fn resolve_page_dimensions_pt(doc: &Document, page_id: ObjectId) -> (f64, f64) {
    let Ok(page_dict) = doc.get_dictionary(page_id) else {
        return (612.0, 792.0);
    };

    let box_obj = find_inherited_attr(doc, page_dict, b"CropBox")
        .or_else(|| find_inherited_attr(doc, page_dict, b"MediaBox"));
    let (mut w, mut h) = box_obj
        .and_then(|obj| parse_rect_pt(doc, &obj))
        .unwrap_or((612.0, 792.0));

    let rotate = find_inherited_attr(doc, page_dict, b"Rotate")
        .and_then(|obj| {
            doc.dereference(&obj)
                .ok()
                .and_then(|(_, o)| o.as_i64().ok())
        })
        .unwrap_or(0)
        .rem_euclid(360);
    if rotate == 90 || rotate == 270 {
        std::mem::swap(&mut w, &mut h);
    }

    (w.max(1.0), h.max(1.0))
}

fn find_inherited_attr(doc: &Document, page_dict: &Dictionary, key: &[u8]) -> Option<Object> {
    if let Ok(val) = page_dict.get(key) {
        return Some(val.clone());
    }
    let mut cur = page_dict
        .get(b"Parent")
        .ok()
        .and_then(|o| o.as_reference().ok());
    let mut visited = HashSet::new();
    while let Some(parent_id) = cur {
        if !visited.insert(parent_id) || visited.len() > MAX_PARENT_HOPS {
            break;
        }
        let Ok(parent) = doc.get_dictionary(parent_id) else {
            break;
        };
        if let Ok(val) = parent.get(key) {
            return Some(val.clone());
        }
        cur = parent
            .get(b"Parent")
            .ok()
            .and_then(|o| o.as_reference().ok());
    }
    None
}

fn parse_rect_pt(doc: &Document, obj: &Object) -> Option<(f64, f64)> {
    let arr = doc.dereference(obj).ok()?.1.as_array().ok()?;
    if arr.len() < 4 {
        return None;
    }
    let x1 = obj_as_f64(doc, &arr[0])?;
    let y1 = obj_as_f64(doc, &arr[1])?;
    let x2 = obj_as_f64(doc, &arr[2])?;
    let y2 = obj_as_f64(doc, &arr[3])?;
    let w = (x2 - x1).abs();
    let h = (y2 - y1).abs();
    if w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0 {
        Some((w, h))
    } else {
        None
    }
}

fn obj_as_f64(doc: &Document, obj: &Object) -> Option<f64> {
    match doc.dereference(obj).ok()?.1 {
        Object::Integer(v) =>
        {
            #[expect(
                clippy::cast_precision_loss,
                reason = "PDF page coordinate integers fit within f64 exact or near-exact range"
            )]
            Some(*v as f64)
        }
        Object::Real(v) => Some(*v),
        _ => None,
    }
}

fn pt_to_emu_i64(pt: f64) -> i64 {
    let raw = (pt * EMU_PER_PT).round();
    if !raw.is_finite() {
        return 0;
    }
    let clamped = raw.clamp(-1_000_000_000.0, 1_000_000_000.0);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped is finite and strictly within i64 range"
    )]
    {
        clamped as i64
    }
}

fn fit_page_in_slide_emu(
    page_width_pt: f64,
    page_height_pt: f64,
    slide_width_emu: i64,
    slide_height_emu: i64,
) -> (i64, i64, i64, i64) {
    #[expect(
        clippy::cast_precision_loss,
        reason = "slide EMU dimensions (< 10^9) convert losslessly to f64"
    )]
    let (scx, scy) = (slide_width_emu as f64, slide_height_emu as f64);
    let scale = (scx / page_width_pt).min(scy / page_height_pt);
    let extent_w = rounded_emu(page_width_pt * scale)
        .max(12_700)
        .min(slide_width_emu);
    let extent_h = rounded_emu(page_height_pt * scale)
        .max(12_700)
        .min(slide_height_emu);
    let offset_x = (slide_width_emu - extent_w) / 2;
    let offset_y = (slide_height_emu - extent_h) / 2;
    (offset_x, offset_y, extent_w, extent_h)
}

fn map_rect_pt_to_slide_emu(
    rect: PageRectPt,
    page_width_pt: f64,
    page_height_pt: f64,
    slide_width_emu: i64,
    slide_height_emu: i64,
) -> (i64, i64, i64, i64) {
    #[expect(
        clippy::cast_precision_loss,
        reason = "slide EMU dimensions (< 10^9) convert losslessly to f64"
    )]
    let (scx, scy) = (slide_width_emu as f64, slide_height_emu as f64);
    let scale = (scx / page_width_pt).min(scy / page_height_pt);
    let page_off_x = (scx - page_width_pt * scale) * 0.5;
    let page_off_y = (scy - page_height_pt * scale) * 0.5;

    let left = f64::from(rect.left.min(rect.right)).clamp(0.0, page_width_pt);
    let top = f64::from(rect.top.min(rect.bottom)).clamp(0.0, page_height_pt);
    let right = f64::from(rect.left.max(rect.right)).clamp(left, page_width_pt);
    let bottom = f64::from(rect.top.max(rect.bottom)).clamp(top, page_height_pt);

    let offset_x = rounded_emu(page_off_x + left * scale);
    let offset_y = rounded_emu(page_off_y + top * scale);
    let extent_w = rounded_emu((right - left) * scale).max(12_700);
    let extent_h = rounded_emu((bottom - top) * scale).max(12_700);
    (offset_x, offset_y, extent_w, extent_h)
}

fn rounded_emu(val: f64) -> i64 {
    if !val.is_finite() {
        return 0;
    }
    let clamped = val.round().clamp(-1_000_000_000.0, 1_000_000_000.0);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped is finite and strictly within i64 range"
    )]
    {
        clamped as i64
    }
}

fn group_chars_into_blocks(chars: &[TextCharBox]) -> Vec<TextBlock> {
    let mut valid: Vec<TextCharBox> = chars
        .iter()
        .copied()
        .filter(|c| {
            c.ch != '\0'
                && (!c.ch.is_control() || c.ch == ' ' || c.ch == '\t')
                && c.bounds_pt.left.is_finite()
                && c.bounds_pt.top.is_finite()
                && c.bounds_pt.right.is_finite()
                && c.bounds_pt.bottom.is_finite()
        })
        .collect();

    if valid.is_empty() {
        return Vec::new();
    }

    let raw_bands = partition_into_line_bands(&mut valid);
    let mut spans: Vec<TextSpan> = Vec::new();
    for mut band in raw_bands {
        band.sort_by(|a, b| a.bounds_pt.left.total_cmp(&b.bounds_pt.left));

        let mut cur_chars: Vec<TextCharBox> = Vec::new();
        for ch in band {
            if let Some(prev) = cur_chars.last().copied() {
                let prev_h = (prev.bounds_pt.bottom - prev.bounds_pt.top).abs().max(6.0);
                let gap = ch.bounds_pt.left - prev.bounds_pt.right;
                if gap > prev_h * 2.5 {
                    if let Some(span) = build_span(&cur_chars) {
                        spans.push(span);
                    }
                    cur_chars.clear();
                }
            }
            cur_chars.push(ch);
        }
        if let Some(span) = build_span(&cur_chars) {
            spans.push(span);
        }
    }

    spans.sort_by(|a, b| {
        a.top
            .total_cmp(&b.top)
            .then_with(|| a.left.total_cmp(&b.left))
    });
    merge_spans_into_blocks(spans)
}

fn partition_into_line_bands(valid: &mut [TextCharBox]) -> Vec<Vec<TextCharBox>> {
    valid.sort_by(|a, b| {
        let cy_a = f32::midpoint(a.bounds_pt.top, a.bounds_pt.bottom);
        let cy_b = f32::midpoint(b.bounds_pt.top, b.bounds_pt.bottom);
        cy_a.total_cmp(&cy_b)
            .then_with(|| a.bounds_pt.left.total_cmp(&b.bounds_pt.left))
    });

    let mut raw_bands: Vec<Vec<TextCharBox>> = Vec::new();
    for &ch in valid.iter() {
        let ch_cy = f32::midpoint(ch.bounds_pt.top, ch.bounds_pt.bottom);
        let ch_h = (ch.bounds_pt.bottom - ch.bounds_pt.top).abs().max(4.0);
        let placed = if let Some(last_band) = raw_bands.last_mut() {
            let count =
                f32::from(u16::try_from(last_band.len().min(usize::from(u16::MAX))).unwrap_or(1));
            let band_cy = last_band
                .iter()
                .map(|c| f32::midpoint(c.bounds_pt.top, c.bounds_pt.bottom))
                .sum::<f32>()
                / count;
            let band_h = last_band
                .iter()
                .map(|c| (c.bounds_pt.bottom - c.bounds_pt.top).abs().max(4.0))
                .sum::<f32>()
                / count;
            if (ch_cy - band_cy).abs() <= 0.55 * ch_h.min(band_h) {
                last_band.push(ch);
                true
            } else {
                false
            }
        } else {
            false
        };
        if !placed {
            raw_bands.push(vec![ch]);
        }
    }
    raw_bands
}

fn merge_spans_into_blocks(spans: Vec<TextSpan>) -> Vec<TextBlock> {
    let mut blocks: Vec<TextBlock> = Vec::new();
    for span in spans {
        let mut merged = false;
        for block in blocks.iter_mut().rev() {
            let line_h = block.avg_height.max(span.avg_height).max(6.0);
            let v_gap = span.top - block.bottom;
            let horiz_overlap =
                span.left <= block.right + line_h * 2.0 && span.right >= block.left - line_h * 2.0;
            let left_aligned = (span.left - block.left).abs() <= line_h * 2.5;
            if v_gap >= -0.5 * line_h && v_gap <= 0.9 * line_h && (horiz_overlap || left_aligned) {
                block.left = block.left.min(span.left);
                block.top = block.top.min(span.top);
                block.right = block.right.max(span.right);
                block.bottom = block.bottom.max(span.bottom);
                let n = f32::from(
                    u16::try_from(block.lines.len().min(usize::from(u16::MAX))).unwrap_or(1),
                );
                block.avg_height = (block.avg_height * n + span.avg_height) / (n + 1.0);
                block.lines.push(span.text.clone());
                merged = true;
                break;
            }
        }
        if !merged {
            blocks.push(TextBlock {
                left: span.left,
                top: span.top,
                right: span.right,
                bottom: span.bottom,
                avg_height: span.avg_height,
                lines: vec![span.text],
            });
        }
    }
    blocks
}

fn build_span(chars: &[TextCharBox]) -> Option<TextSpan> {
    if chars.is_empty() {
        return None;
    }
    let mut text = String::new();
    let mut left = f32::INFINITY;
    let mut top = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    let mut bottom = f32::NEG_INFINITY;
    let mut height_sum = 0.0_f32;
    let mut prev_right: Option<f32> = None;
    let mut prev_ch: Option<char> = None;

    for c in chars {
        let h = (c.bounds_pt.bottom - c.bounds_pt.top).abs().max(4.0);
        if let (Some(pr), Some(pc)) = (prev_right, prev_ch) {
            let gap = c.bounds_pt.left - pr;
            if gap > h * 0.22 && !pc.is_whitespace() && !c.ch.is_whitespace() {
                text.push(' ');
            }
        }
        text.push(c.ch);
        left = left.min(c.bounds_pt.left);
        top = top.min(c.bounds_pt.top);
        right = right.max(c.bounds_pt.right);
        bottom = bottom.max(c.bounds_pt.bottom);
        height_sum += h;
        prev_right = Some(c.bounds_pt.right);
        prev_ch = Some(c.ch);
    }

    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let count = f32::from(u16::try_from(chars.len().min(usize::from(u16::MAX))).unwrap_or(1));
    Some(TextSpan {
        left,
        top,
        right: right.max(left + 1.0),
        bottom: bottom.max(top + 1.0),
        avg_height: height_sum / count,
        text: trimmed.to_owned(),
    })
}

fn validate_lossless_slide_budget(
    width_pt: f64,
    height_pt: f64,
    dpi: u16,
) -> Result<(), UtilsError> {
    if !width_pt.is_finite() || !height_pt.is_finite() || width_pt <= 0.0 || height_pt <= 0.0 {
        return Err(UtilsError::ImageEncode(format!(
            "invalid page dimensions ({width_pt} x {height_pt} pt) for raster slide export"
        )));
    }
    let raw_zoom = (u32::from(dpi) * 100 + 36) / 72;
    let clamped_zoom = raw_zoom.clamp(u32::from(MIN_ZOOM_PCT), u32::from(MAX_ZOOM_PCT));
    let base_scale = f64::from(clamped_zoom) / 100.0;
    let upscale = if u32::from(dpi) > 432 {
        f64::from(dpi) / 432.0
    } else {
        1.0
    };
    let est_w = conservative_scaled_px(width_pt * base_scale * upscale)?;
    let est_h = conservative_scaled_px(height_pt * base_scale * upscale)?;
    let _ = validate_export_rgba_bytes(est_w, est_h)?;
    Ok(())
}

fn conservative_scaled_px(raw: f64) -> Result<u32, UtilsError> {
    if !raw.is_finite() || raw <= 0.0 || raw > f64::from(u32::MAX) {
        return Err(UtilsError::ImageEncode(String::from(
            "estimated slide pixel dimensions exceed supported RGBA bounds",
        )));
    }
    let floored = raw.floor().max(1.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "floored is verified finite and strictly within 1.0..=u32::MAX"
    )]
    Ok(floored as u32)
}

fn extract_page_images_for_slide(
    doc: &Document,
    page_id: ObjectId,
    page_width_pt: f64,
    page_height_pt: f64,
) -> Result<Vec<ExtractedImageAsset>, UtilsError> {
    let Ok(page_dict) = doc.get_dictionary(page_id) else {
        return Ok(Vec::new());
    };
    let Some(res_obj) = find_inherited_attr(doc, page_dict, b"Resources") else {
        return Ok(Vec::new());
    };
    let Ok((_, Object::Dictionary(resources))) = doc.dereference(&res_obj) else {
        return Ok(Vec::new());
    };
    let Ok(xobject_dict) = doc.get_dict_in_dict(resources, b"XObject") else {
        return Ok(Vec::new());
    };

    let placements = extract_image_placements(doc, page_id, page_height_pt);
    let mut assets = Vec::new();

    for (name_bytes, xval) in xobject_dict {
        let Ok((_, Object::Stream(stream))) = doc.dereference(xval) else {
            continue;
        };
        if stream.dict.get(b"Subtype").and_then(Object::as_name).ok() != Some(b"Image") {
            continue;
        }
        let Some((img_w, img_h, png_bytes)) = decode_pdf_image_stream_to_png(stream)? else {
            continue;
        };

        let rect_pt = placements.get(name_bytes).copied().unwrap_or_else(|| {
            let nat_w = f64::from(img_w) * 72.0 / 96.0;
            let nat_h = f64::from(img_h) * 72.0 / 96.0;
            let scale = (page_width_pt / nat_w).min(page_height_pt / nat_h).min(1.0);
            let dw = nat_w * scale;
            let dh = nat_h * scale;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "fallback page coordinates in points fit comfortably in f32"
            )]
            let rect = {
                let left = ((page_width_pt - dw) * 0.5) as f32;
                let top = ((page_height_pt - dh) * 0.5) as f32;
                PageRectPt {
                    left,
                    top,
                    right: left + dw as f32,
                    bottom: top + dh as f32,
                }
            };
            rect
        });

        assets.push(ExtractedImageAsset { png_bytes, rect_pt });
    }

    Ok(assets)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "page coordinates in points fit comfortably in f32"
)]
fn extract_image_placements(
    doc: &Document,
    page_id: ObjectId,
    page_h_pt: f64,
) -> HashMap<Vec<u8>, PageRectPt> {
    let mut map = HashMap::new();
    let Ok(raw_content) = doc.get_page_content_with_limit(page_id, 16 * 1024 * 1024) else {
        return map;
    };
    let Ok(content) = Content::decode(&raw_content) else {
        return map;
    };

    let mut stack: Vec<[f64; 6]> = Vec::new();
    let mut ctm = [1.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0];

    for op in &content.operations {
        match op.operator.as_str() {
            "q" => stack.push(ctm),
            "Q" => {
                if let Some(prev) = stack.pop() {
                    ctm = prev;
                }
            }
            "cm" if op.operands.len() == 6 => {
                if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) = (
                    op.operands[0].as_float().ok().map(f64::from),
                    op.operands[1].as_float().ok().map(f64::from),
                    op.operands[2].as_float().ok().map(f64::from),
                    op.operands[3].as_float().ok().map(f64::from),
                    op.operands[4].as_float().ok().map(f64::from),
                    op.operands[5].as_float().ok().map(f64::from),
                ) {
                    ctm = mul_matrix([a, b, c, d, e, f], ctm);
                }
            }
            "Do" if !op.operands.is_empty() => {
                if let Ok(name) = op.operands[0].as_name() {
                    let corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
                    let mut min_x = f64::INFINITY;
                    let mut max_x = f64::NEG_INFINITY;
                    let mut min_y = f64::INFINITY;
                    let mut max_y = f64::NEG_INFINITY;
                    for (ux, uy) in corners {
                        let px = ctm[0] * ux + ctm[2] * uy + ctm[4];
                        let py = ctm[1] * ux + ctm[3] * uy + ctm[5];
                        min_x = min_x.min(px);
                        max_x = max_x.max(px);
                        min_y = min_y.min(py);
                        max_y = max_y.max(py);
                    }
                    let top = page_h_pt - max_y;
                    let bottom = page_h_pt - min_y;
                    if max_x > min_x && bottom > top {
                        map.entry(name.to_vec()).or_insert(PageRectPt {
                            left: min_x as f32,
                            top: top as f32,
                            right: max_x as f32,
                            bottom: bottom as f32,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    map
}

fn mul_matrix(m1: [f64; 6], m2: [f64; 6]) -> [f64; 6] {
    [
        m1[0] * m2[0] + m1[1] * m2[2],
        m1[0] * m2[1] + m1[1] * m2[3],
        m1[2] * m2[0] + m1[3] * m2[2],
        m1[2] * m2[1] + m1[3] * m2[3],
        m1[4] * m2[0] + m1[5] * m2[2] + m2[4],
        m1[4] * m2[1] + m1[5] * m2[3] + m2[5],
    ]
}

fn parse_optional_positive_dim(dict: &Dictionary, key: &[u8]) -> Result<Option<u32>, UtilsError> {
    let Ok(obj) = dict.get(key) else {
        return Ok(None);
    };
    let Some(val) = obj
        .as_i64()
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    else {
        return Err(UtilsError::ImageDecode(String::from(
            "PDF image dictionary contains non-positive or invalid dimension",
        )));
    };
    if val > MAX_DECODE_DIMENSION_PX {
        return Err(UtilsError::ImageEncode(format!(
            "PDF image dictionary dimension {val} exceeds {MAX_DECODE_DIMENSION_PX}px limit"
        )));
    }
    Ok(Some(val))
}

fn decode_pdf_image_stream_to_png(
    stream: &Stream,
) -> Result<Option<(u32, u32, Vec<u8>)>, UtilsError> {
    let dict_width = match parse_optional_positive_dim(&stream.dict, b"Width") {
        Ok(val) => val,
        Err(UtilsError::ImageDecode(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    let dict_height = match parse_optional_positive_dim(&stream.dict, b"Height") {
        Ok(val) => val,
        Err(UtilsError::ImageDecode(_)) => return Ok(None),
        Err(err) => return Err(err),
    };

    if let (Some(w), Some(h)) = (dict_width, dict_height) {
        let _ = validate_export_rgba_bytes(w, h)?;
    }

    let filters = stream.filters().unwrap_or_default();
    if filters == [b"DCTDecode".as_slice()] {
        let limits = bounded_decode_limits();
        let Ok(mut dim_reader) =
            ImageReader::new(Cursor::new(&stream.content)).with_guessed_format()
        else {
            return Ok(None);
        };
        dim_reader.limits(limits.clone());
        let Ok((actual_w, actual_h)) = dim_reader.into_dimensions() else {
            return Ok(None);
        };
        if actual_w == 0 || actual_h == 0 {
            return Ok(None);
        }
        let _ = validate_export_rgba_bytes(actual_w, actual_h)?;

        let Ok(mut reader) = ImageReader::new(Cursor::new(&stream.content)).with_guessed_format()
        else {
            return Ok(None);
        };
        reader.limits(limits);
        let Ok(img) = reader.decode() else {
            return Ok(None);
        };
        let rgba = img.to_rgba8();
        let (decoded_w, decoded_h) = rgba.dimensions();
        if decoded_w == 0 || decoded_h == 0 {
            return Ok(None);
        }
        let _ = validate_export_rgba_bytes(decoded_w, decoded_h)?;
        let png = encode_png_rgba(rgba.as_raw(), decoded_w, decoded_h)?;
        return Ok(Some((decoded_w, decoded_h, png)));
    }

    let (Some(width), Some(height)) = (dict_width, dict_height) else {
        return Ok(None);
    };

    let bpc = stream
        .dict
        .get(b"BitsPerComponent")
        .and_then(Object::as_i64)
        .unwrap_or(8);
    if bpc != 8 {
        return Ok(None);
    }

    let Ok(raw) = stream.decompressed_content_with_limit(MAX_IMAGE_STREAM_BYTES) else {
        return Ok(None);
    };
    let Ok(cs) = stream.dict.get(b"ColorSpace").and_then(Object::as_name) else {
        return Ok(None);
    };

    let (Some(w_usize), Some(h_usize)) =
        (usize::try_from(width).ok(), usize::try_from(height).ok())
    else {
        return Ok(None);
    };
    let Some(px_count) = w_usize.checked_mul(h_usize) else {
        return Ok(None);
    };
    let dyn_img = match cs {
        b"DeviceRGB" if px_count.checked_mul(3) == Some(raw.len()) => {
            let Some(rgb) = RgbImage::from_raw(width, height, raw) else {
                return Ok(None);
            };
            DynamicImage::ImageRgb8(rgb)
        }
        b"DeviceGray" if raw.len() == px_count => {
            let Some(gray) = GrayImage::from_raw(width, height, raw) else {
                return Ok(None);
            };
            DynamicImage::ImageLuma8(gray)
        }
        _ => return Ok(None),
    };

    let rgba = dyn_img.to_rgba8();
    let (decoded_w, decoded_h) = rgba.dimensions();
    let _ = validate_export_rgba_bytes(decoded_w, decoded_h)?;
    let png = encode_png_rgba(rgba.as_raw(), decoded_w, decoded_h)?;
    Ok(Some((decoded_w, decoded_h, png)))
}

#[expect(
    clippy::too_many_arguments,
    reason = "DrawingML picture node requires explicit shape id, rel id, and EMU transform"
)]
fn append_pic_xml(
    out: &mut String,
    shape_id: u32,
    name: &str,
    rel_id: &str,
    offset_x: i64,
    offset_y: i64,
    extent_w: i64,
    extent_h: i64,
) {
    use std::fmt::Write as _;
    let escaped_name = escape_xml(name);
    let _ = write!(
        out,
        "<p:pic>\
         <p:nvPicPr>\
           <p:cNvPr id=\"{shape_id}\" name=\"{escaped_name}\"/>\
           <p:cNvPicPr><a:picLocks noChangeAspect=\"1\"/></p:cNvPicPr>\
           <p:nvPr/>\
         </p:nvPicPr>\
         <p:blipFill>\
           <a:blip r:embed=\"{rel_id}\"/>\
           <a:stretch><a:fillRect/></a:stretch>\
         </p:blipFill>\
         <p:spPr>\
           <a:xfrm><a:off x=\"{offset_x}\" y=\"{offset_y}\"/><a:ext cx=\"{extent_w}\" cy=\"{extent_h}\"/></a:xfrm>\
           <a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom>\
         </p:spPr>\
         </p:pic>"
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "DrawingML textbox node requires explicit shape id, EMU transform, and block content"
)]
fn append_textbox_xml(
    out: &mut String,
    shape_id: u32,
    name: &str,
    offset_x: i64,
    offset_y: i64,
    extent_w: i64,
    extent_h: i64,
    block: &TextBlock,
) {
    use std::fmt::Write as _;
    let escaped_name = escape_xml(name);
    let font_pt = f64::from(block.avg_height * 0.95).clamp(6.0, 96.0);
    let sz_hundredths = rounded_emu(font_pt * 100.0).clamp(600, 9600);

    let _ = write!(
        out,
        "<p:sp>\
         <p:nvSpPr>\
           <p:cNvPr id=\"{shape_id}\" name=\"{escaped_name}\"/>\
           <p:cNvSpPr txBox=\"1\"/>\
           <p:nvPr/>\
         </p:nvSpPr>\
         <p:spPr>\
           <a:xfrm><a:off x=\"{offset_x}\" y=\"{offset_y}\"/><a:ext cx=\"{extent_w}\" cy=\"{extent_h}\"/></a:xfrm>\
           <a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom>\
           <a:noFill/>\
         </p:spPr>\
         <p:txBody>\
           <a:bodyPr wrap=\"square\" rtlCol=\"0\" lIns=\"0\" tIns=\"0\" rIns=\"0\" bIns=\"0\"/>\
           <a:lstStyle/>"
    );

    for line in &block.lines {
        let escaped_line = escape_xml(line);
        let _ = write!(
            out,
            "<a:p><a:r><a:rPr lang=\"en-US\" sz=\"{sz_hundredths}\" dirty=\"0\"/><a:t>{escaped_line}</a:t></a:r></a:p>"
        );
    }

    out.push_str("</p:txBody></p:sp>");
}

fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' | '\n' | '\r' => out.push(ch),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn build_slide_xml(shapes_xml: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <p:sld xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
                xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
                xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\
           <p:cSld>\
             <p:spTree>\
               <p:nvGrpSpPr>\
                 <p:cNvPr id=\"1\" name=\"\"/>\
                 <p:cNvGrpSpPr/>\
                 <p:nvPr/>\
               </p:nvGrpSpPr>\
               <p:grpSpPr>\
                 <a:xfrm>\
                   <a:off x=\"0\" y=\"0\"/><a:ext cx=\"0\" cy=\"0\"/>\
                   <a:chOff x=\"0\" y=\"0\"/><a:chExt cx=\"0\" cy=\"0\"/>\
                 </a:xfrm>\
               </p:grpSpPr>\
               {shapes_xml}\
             </p:spTree>\
           </p:cSld>\
           <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>\
         </p:sld>"
    )
}

fn build_presentation_xml(
    slide_count: usize,
    slide_width_emu: i64,
    slide_height_emu: i64,
) -> String {
    use std::fmt::Write as _;
    let mut sld_ids = String::new();
    for i in 0..slide_count {
        let sld_id = 256_usize.saturating_add(i);
        let rel_num = i.saturating_add(2);
        let _ = write!(sld_ids, "<p:sldId id=\"{sld_id}\" r:id=\"rId{rel_num}\"/>");
    }

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <p:presentation xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
                         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
                         xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\
           <p:sldMasterIdLst>\
             <p:sldMasterId id=\"2147483648\" r:id=\"rId1\"/>\
           </p:sldMasterIdLst>\
           <p:sldIdLst>{sld_ids}</p:sldIdLst>\
           <p:sldSz cx=\"{slide_width_emu}\" cy=\"{slide_height_emu}\"/>\
           <p:notesSz cx=\"6858000\" cy=\"9144000\"/>\
         </p:presentation>"
    )
}

fn build_presentation_rels_xml(slide_count: usize) -> String {
    let mut rels = vec![(
        String::from("rId1"),
        String::from(
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster",
        ),
        String::from("slideMasters/slideMaster1.xml"),
    )];
    for i in 1..=slide_count {
        rels.push((
            format!("rId{}", i.saturating_add(1)),
            String::from(
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide",
            ),
            format!("slides/slide{i}.xml"),
        ));
    }
    rels.push((
        format!("rId{}", slide_count.saturating_add(2)),
        String::from("http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme"),
        String::from("theme/theme1.xml"),
    ));
    build_rels_xml(&rels)
}

fn build_content_types_xml(slide_count: usize) -> String {
    use std::fmt::Write as _;
    let mut slide_overrides = String::new();
    for i in 1..=slide_count {
        let _ = write!(
            slide_overrides,
            "<Override PartName=\"/ppt/slides/slide{i}.xml\" \
             ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slide+xml\"/>"
        );
    }

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\
           <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
           <Default Extension=\"xml\" ContentType=\"application/xml\"/>\
           <Default Extension=\"png\" ContentType=\"image/png\"/>\
           <Override PartName=\"/ppt/presentation.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml\"/>\
           <Override PartName=\"/ppt/slideMasters/slideMaster1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml\"/>\
           <Override PartName=\"/ppt/slideLayouts/slideLayout1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml\"/>\
           <Override PartName=\"/ppt/theme/theme1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.theme+xml\"/>\
           {slide_overrides}\
         </Types>"
    )
}

fn build_rels_xml(rels: &[(String, String, String)]) -> String {
    use std::fmt::Write as _;
    let mut items = String::new();
    for (id, rel_type, target) in rels {
        let _ = write!(
            items,
            "<Relationship Id=\"{}\" Type=\"{}\" Target=\"{}\"/>",
            escape_xml(id),
            escape_xml(rel_type),
            escape_xml(target)
        );
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\
           {items}\
         </Relationships>"
    )
}

const SLIDE_MASTER_XML: &str = "\
<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
<p:sldMaster xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
             xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
             xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\
  <p:cSld>\
    <p:bg><p:bgRef idx=\"1001\"><a:schemeClr val=\"bg1\"/></p:bgRef></p:bg>\
    <p:spTree>\
      <p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\
      <p:grpSpPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"0\" cy=\"0\"/><a:chOff x=\"0\" y=\"0\"/><a:chExt cx=\"0\" cy=\"0\"/></a:xfrm></p:grpSpPr>\
    </p:spTree>\
  </p:cSld>\
  <p:clrMap bg1=\"lt1\" tx1=\"dk1\" bg2=\"lt2\" tx2=\"dk2\" accent1=\"accent1\" accent2=\"accent2\" accent3=\"accent3\" accent4=\"accent4\" accent5=\"accent5\" accent6=\"accent6\" hlink=\"hlink\" folHlink=\"folHlink\"/>\
  <p:sldLayoutIdLst><p:sldLayoutId id=\"2147483649\" r:id=\"rId1\"/></p:sldLayoutIdLst>\
  <p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles>\
</p:sldMaster>";

const SLIDE_LAYOUT_XML: &str = "\
<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
<p:sldLayout xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
             xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
             xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\" \
             type=\"blank\" preserve=\"1\">\
  <p:cSld name=\"Blank\">\
    <p:spTree>\
      <p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\
      <p:grpSpPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"0\" cy=\"0\"/><a:chOff x=\"0\" y=\"0\"/><a:chExt cx=\"0\" cy=\"0\"/></a:xfrm></p:grpSpPr>\
    </p:spTree>\
  </p:cSld>\
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>\
</p:sldLayout>";

const THEME_XML: &str = "\
<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
<a:theme xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" name=\"KitePDF Theme\">\
  <a:themeElements>\
    <a:clrScheme name=\"KitePDF\">\
      <a:dk1><a:sysClr val=\"windowText\" lastClr=\"000000\"/></a:dk1>\
      <a:lt1><a:sysClr val=\"window\" lastClr=\"FFFFFF\"/></a:lt1>\
      <a:dk2><a:srgbClr val=\"1F2937\"/></a:dk2>\
      <a:lt2><a:srgbClr val=\"F3F4F6\"/></a:lt2>\
      <a:accent1><a:srgbClr val=\"2563EB\"/></a:accent1>\
      <a:accent2><a:srgbClr val=\"10B981\"/></a:accent2>\
      <a:accent3><a:srgbClr val=\"F59E0B\"/></a:accent3>\
      <a:accent4><a:srgbClr val=\"EF4444\"/></a:accent4>\
      <a:accent5><a:srgbClr val=\"8B5CF6\"/></a:accent5>\
      <a:accent6><a:srgbClr val=\"06B6D4\"/></a:accent6>\
      <a:hlink><a:srgbClr val=\"2563EB\"/></a:hlink>\
      <a:folHlink><a:srgbClr val=\"7C3AED\"/></a:folHlink>\
    </a:clrScheme>\
    <a:fontScheme name=\"KitePDF\">\
      <a:majorFont><a:latin typeface=\"Calibri\"/><a:ea typeface=\"\"/><a:cs typeface=\"\"/></a:majorFont>\
      <a:minorFont><a:latin typeface=\"Calibri\"/><a:ea typeface=\"\"/><a:cs typeface=\"\"/></a:minorFont>\
    </a:fontScheme>\
    <a:fmtScheme name=\"KitePDF\">\
      <a:fillStyleLst><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:fillStyleLst>\
      <a:lnStyleLst><a:ln w=\"9525\"><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:ln><a:ln w=\"9525\"><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:ln><a:ln w=\"9525\"><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:ln></a:lnStyleLst>\
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>\
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill><a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill></a:bgFillStyleLst>\
    </a:fmtScheme>\
  </a:themeElements>\
</a:theme>";

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::io::Read;

    use kite_core_types::{CacheConfig, TILE_BYTES_RGBA8};
    use kite_pdf_engine::PdfEngineConfig;
    use lopdf::content::{Content, Operation};
    use lopdf::dictionary;
    use zip::ZipArchive;

    use super::*;

    fn build_pptx_test_pdf() -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let pages_root_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });

        let rgb_pixels = vec![255_u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let mut img_stream = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => 2,
                "Height" => 2,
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
                        120.0.into(),
                        0.0.into(),
                        0.0.into(),
                        120.0.into(),
                        72.0.into(),
                        400.0.into(),
                    ],
                ),
                Operation::new("Do", vec!["Im0".into()]),
                Operation::new("Q", vec![]),
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 16.0.into()]),
                Operation::new("Td", vec![72.0.into(), 700.0.into()]),
                Operation::new("Tj", vec![Object::string_literal("Hello <KitePDF> & PPTX")]),
                Operation::new("ET", vec![]),
            ],
        };
        let content_id = doc.add_object(Stream::new(
            dictionary! {},
            content.encode().unwrap_or_default(),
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
        let cat_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_root_id,
        });
        doc.trailer.set("Root", cat_id);

        let mut out = Vec::new();
        let _ = doc.save_to(&mut out);
        out
    }

    fn new_test_engine() -> PdfEngine {
        PdfEngine::new(PdfEngineConfig {
            cache_config: CacheConfig {
                max_bytes: 16 * TILE_BYTES_RGBA8,
                window_radius: 1,
            },
            pdfium_dir: None,
        })
        .expect("PDFium engine initializes")
    }

    #[test]
    fn exports_lossless_and_editable_pptx_archives() {
        let pdf_bytes = build_pptx_test_pdf();
        let engine = new_test_engine();
        let (doc_id, _meta, _metrics) = engine.open_bytes(pdf_bytes.clone(), None).expect("open");

        let out_lossless =
            std::env::temp_dir().join(format!("kitepdf-lossless-{}.pptx", std::process::id()));
        export_pdf_to_pptx(
            &engine,
            doc_id,
            &pdf_bytes,
            PptxExportMode::LosslessVisualSlides,
            144,
            &out_lossless,
        )
        .expect("lossless export");

        {
            let file = File::open(&out_lossless).expect("open lossless pptx");
            let mut archive = ZipArchive::new(file).expect("zip archive");
            for required in [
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
            ] {
                assert!(
                    archive.by_name(required).is_ok(),
                    "missing archive entry {required}"
                );
            }
            let mut slide_xml = String::new();
            archive
                .by_name("ppt/slides/slide1.xml")
                .expect("slide1")
                .read_to_string(&mut slide_xml)
                .expect("read slide1");
            assert!(slide_xml.contains("<p:pic>"));
        }

        let out_editable =
            std::env::temp_dir().join(format!("kitepdf-editable-{}.pptx", std::process::id()));
        export_pdf_to_pptx(
            &engine,
            doc_id,
            &pdf_bytes,
            PptxExportMode::EditableLayoutBlocks,
            144,
            &out_editable,
        )
        .expect("editable export");

        {
            let file = File::open(&out_editable).expect("open editable pptx");
            let mut archive = ZipArchive::new(file).expect("zip archive");
            let mut slide_xml = String::new();
            archive
                .by_name("ppt/slides/slide1.xml")
                .expect("slide1")
                .read_to_string(&mut slide_xml)
                .expect("read slide1");
            assert!(slide_xml.contains("<p:sp>"));
            assert!(slide_xml.contains("Hello &lt;KitePDF&gt; &amp; PPTX"));
            assert!(slide_xml.contains("<p:pic>"));
            assert!(archive.by_name("ppt/media/image1.png").is_ok());
        }

        let _ = fs::remove_file(&out_lossless);
        let _ = fs::remove_file(&out_editable);
        let _ = engine.close_document(doc_id);
    }

    #[test]
    fn decode_pdf_image_stream_derives_actual_dims_and_rejects_oversized_dims() {
        let mut rgb = RgbImage::new(4, 6);
        for px in rgb.pixels_mut() {
            *px = image::Rgb([30, 140, 210]);
        }
        let mut jpeg_bytes = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg_bytes, 90)
            .encode(rgb.as_raw(), 4, 6, image::ExtendedColorType::Rgb8)
            .expect("jpeg encode");

        // PDF dictionary lies (100x100) while actual JPEG is 4x6: must derive (4, 6) from rgba.dimensions().
        let mismatched_stream = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => 100,
                "Height" => 100,
                "Filter" => "DCTDecode",
            },
            jpeg_bytes.clone(),
        );
        let (w, h, png_bytes) = decode_pdf_image_stream_to_png(&mismatched_stream)
            .expect("decode succeeds")
            .expect("returns PNG");
        assert_eq!((w, h), (4, 6));
        let decoded_png = image::load_from_memory(&png_bytes).expect("valid PNG");
        assert_eq!((decoded_png.width(), decoded_png.height()), (4, 6));

        // Missing /Width & /Height on DCTDecode still derives (4, 6) from decoded image.
        let omitted_dict_dims = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Filter" => "DCTDecode",
            },
            jpeg_bytes,
        );
        let (w2, h2, _) = decode_pdf_image_stream_to_png(&omitted_dict_dims)
            .expect("decode succeeds")
            .expect("returns PNG");
        assert_eq!((w2, h2), (4, 6));

        // Oversized PDF dictionary dimension (> 16_384) fails pre-decode.
        let oversized_dict = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => 16_385,
                "Height" => 1,
                "Filter" => "DCTDecode",
            },
            Vec::new(),
        );
        assert!(matches!(
            decode_pdf_image_stream_to_png(&oversized_dict),
            Err(UtilsError::ImageEncode(_))
        ));
    }
}
