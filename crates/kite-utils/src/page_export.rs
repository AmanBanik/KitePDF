//! Bounded-memory single-page tiled rendering and export to `PNG`, `WebP`, and `JPEG`.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use image::imageops::FilterType;
use image::{ExtendedColorType, ImageEncoder, RgbaImage};
use kite_core_types::{
    DocId, EngineError, PageIndex, RenderPreset, RenderRequest, TileBitmap, TileKey, TilePriority,
    MAX_ZOOM_PCT, MIN_ZOOM_PCT, TILE_SIZE_PX,
};
use kite_pdf_engine::PdfEngine;

use crate::UtilsError;

const MIN_EXPORT_DPI: u16 = 72;
const MAX_EXPORT_DPI: u16 = 600;
const DPI_AT_MAX_ZOOM: f64 = 432.0;

/// Maximum RGBA8 pixel buffer size (`256 MiB`, or `64M` pixels) permitted per exported page or image.
pub const MAX_EXPORT_RGBA_BYTES: usize = 256 * 1024 * 1024;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Target raster image format for [`export_pages_as_images`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportImageFormat {
    /// Lossless Portable Network Graphics (`.png`).
    Png,
    /// Lossless WebP (`.webp`).
    Webp,
    /// Baseline JPEG (`.jpg`) with configurable quality.
    Jpeg,
}

/// Configuration for [`export_pages_as_images`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPagesOptions {
    /// Zero-based page indices to export in sequence.
    pub pages: Vec<PageIndex>,
    /// Target rendering resolution in dots per inch (`72..=600`).
    pub dpi: u16,
    /// Output image encoding format.
    pub format: ExportImageFormat,
    /// JPEG encoder quality in `1..=100` (ignored for `PNG` and `WebP`).
    pub jpeg_quality: u8,
}

/// Renders a single PDF page at `dpi` (`72..=600`) into an RGBA8 pixel buffer.
///
/// Subdivides pages larger than `512x512` pixels into tiles through
/// [`PdfEngine::render_tile_uncached`] and stitches only the requested single page in RAM.
/// For resolutions above `432 DPI` (which corresponds to `600%` [`MAX_ZOOM_PCT`]),
/// renders at `600%` and upscales with `Lanczos3` to the exact `dpi` pixel dimensions.
///
/// # Errors
/// Returns [`UtilsError::UnsupportedDpi`] if `dpi` is outside `72..=600`;
/// [`UtilsError::Engine`] if `doc_id` is unknown, `page_index` is out of bounds, or tile
/// rasterization fails; or [`UtilsError::ImageEncode`] if pixel buffer sizing exceeds
/// [`MAX_EXPORT_RGBA_BYTES`] or scaling fails.
pub fn render_page_at_dpi_rgba(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    dpi: u16,
) -> Result<(u32, u32, Vec<u8>), UtilsError> {
    if !(MIN_EXPORT_DPI..=MAX_EXPORT_DPI).contains(&dpi) {
        return Err(UtilsError::UnsupportedDpi(dpi));
    }

    let raw_zoom = (u32::from(dpi) * 100 + 36) / 72;
    let clamped_zoom = raw_zoom.clamp(u32::from(MIN_ZOOM_PCT), u32::from(MAX_ZOOM_PCT));
    let zoom_pct = u16::try_from(clamped_zoom).unwrap_or(MAX_ZOOM_PCT);

    let grid = probe_page_grid(engine, doc_id, page_index, zoom_pct, dpi)?;
    let total_bytes = validate_export_rgba_bytes(grid.page_w, grid.page_h)?;
    let upscale_dims = if u32::from(dpi) > 432 {
        let scale = f64::from(dpi) / DPI_AT_MAX_ZOOM;
        let target_w = scale_u32_clamped(grid.page_w, scale)?;
        let target_h = scale_u32_clamped(grid.page_h, scale)?;
        let _ = validate_export_rgba_bytes(target_w, target_h)?;
        Some((target_w, target_h))
    } else {
        None
    };

    let mut rgba = vec![0_u8; total_bytes];
    for (tx, ty, tile) in grid.boundary_tiles {
        blit_tile(&mut rgba, grid.page_w, tx, ty, &tile)?;
    }

    for ty in 1..grid.rows {
        for tx in 1..grid.cols {
            let tile = fetch_tile(engine, doc_id, page_index, tx, ty, zoom_pct)?;
            blit_tile(&mut rgba, grid.page_w, tx, ty, &tile)?;
        }
    }

    if let Some((target_w, target_h)) = upscale_dims {
        let _ = validate_export_rgba_bytes(target_w, target_h)?;
        let src_img = RgbaImage::from_raw(grid.page_w, grid.page_h, rgba).ok_or_else(|| {
            UtilsError::ImageEncode(String::from("failed to wrap rendered RGBA buffer"))
        })?;
        let resized = image::imageops::resize(&src_img, target_w, target_h, FilterType::Lanczos3);
        return Ok((target_w, target_h, resized.into_raw()));
    }

    Ok((grid.page_w, grid.page_h, rgba))
}

struct ProbedPageGrid {
    page_w: u32,
    page_h: u32,
    cols: u16,
    rows: u16,
    boundary_tiles: Vec<(u16, u16, TileBitmap)>,
}

fn probe_page_grid(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    zoom_pct: u16,
    dpi: u16,
) -> Result<ProbedPageGrid, UtilsError> {
    let tile_00 = fetch_tile(engine, doc_id, page_index, 0, 0, zoom_pct)?;
    let mut page_w = tile_00.width();
    let first_h = tile_00.height();
    validate_probed_dimensions(page_w, first_h, dpi)?;

    let mut boundary_tiles: Vec<(u16, u16, TileBitmap)> = Vec::new();
    let mut cols: u16 = 1;
    let mut prev_full_w = page_w == TILE_SIZE_PX;
    boundary_tiles.push((0, 0, tile_00));

    while prev_full_w {
        let tx = cols;
        match fetch_tile(engine, doc_id, page_index, tx, 0, zoom_pct) {
            Ok(tile) => {
                let w = tile.width();
                page_w = u32::from(tx)
                    .checked_mul(TILE_SIZE_PX)
                    .and_then(|x| x.checked_add(w))
                    .ok_or_else(|| {
                        UtilsError::ImageEncode(String::from("page width overflowed u32"))
                    })?;
                validate_probed_dimensions(page_w, first_h, dpi)?;
                cols = cols.checked_add(1).ok_or_else(|| {
                    UtilsError::ImageEncode(String::from("tile column count overflowed u16"))
                })?;
                prev_full_w = w == TILE_SIZE_PX;
                boundary_tiles.push((tx, 0, tile));
            }
            Err(UtilsError::Engine(EngineError::InvalidBitmapDimensions { .. })) => break,
            Err(err) => return Err(err),
        }
    }

    let mut page_h = first_h;
    let mut rows: u16 = 1;
    let mut prev_full_h = first_h == TILE_SIZE_PX;

    while prev_full_h {
        let ty = rows;
        match fetch_tile(engine, doc_id, page_index, 0, ty, zoom_pct) {
            Ok(tile) => {
                let h = tile.height();
                page_h = u32::from(ty)
                    .checked_mul(TILE_SIZE_PX)
                    .and_then(|y| y.checked_add(h))
                    .ok_or_else(|| {
                        UtilsError::ImageEncode(String::from("page height overflowed u32"))
                    })?;
                validate_probed_dimensions(page_w, page_h, dpi)?;
                rows = rows.checked_add(1).ok_or_else(|| {
                    UtilsError::ImageEncode(String::from("tile row count overflowed u16"))
                })?;
                prev_full_h = h == TILE_SIZE_PX;
                boundary_tiles.push((0, ty, tile));
            }
            Err(UtilsError::Engine(EngineError::InvalidBitmapDimensions { .. })) => break,
            Err(err) => return Err(err),
        }
    }

    Ok(ProbedPageGrid {
        page_w,
        page_h,
        cols,
        rows,
        boundary_tiles,
    })
}

pub(crate) fn validate_export_rgba_bytes(
    width_px: u32,
    height_px: u32,
) -> Result<usize, UtilsError> {
    let total_bytes = usize::try_from(width_px)
        .ok()
        .and_then(|w| {
            usize::try_from(height_px)
                .ok()
                .and_then(|h| w.checked_mul(h))
        })
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            UtilsError::ImageEncode(format!(
                "export image dimensions {width_px}x{height_px} overflow RGBA buffer size"
            ))
        })?;

    if total_bytes > MAX_EXPORT_RGBA_BYTES {
        return Err(UtilsError::ImageEncode(format!(
            "export image {width_px}x{height_px} ({total_bytes} bytes) exceeds {MAX_EXPORT_RGBA_BYTES}-byte RGBA limit"
        )));
    }

    Ok(total_bytes)
}

fn validate_probed_dimensions(width_px: u32, height_px: u32, dpi: u16) -> Result<(), UtilsError> {
    let _ = validate_export_rgba_bytes(width_px, height_px)?;
    if u32::from(dpi) > 432 {
        let scale = f64::from(dpi) / DPI_AT_MAX_ZOOM;
        let target_w = scale_u32_clamped(width_px, scale)?;
        let target_h = scale_u32_clamped(height_px, scale)?;
        let _ = validate_export_rgba_bytes(target_w, target_h)?;
    }
    Ok(())
}

/// Exports the requested PDF pages one at a time as `PNG`, `WebP`, or `JPEG` files into `out_dir`.
///
/// Output filenames follow `page_<1-based>.<ext>` (`png`, `webp`, or `jpg`).
///
/// # Errors
/// Returns [`UtilsError::EmptyInput`] if `opts.pages` is empty;
/// [`UtilsError::UnsupportedDpi`] if `opts.dpi` is outside `72..=600`;
/// [`UtilsError::Engine`] if rendering any page fails; [`UtilsError::ImageEncode`] if image
/// encoding fails; or [`UtilsError::Io`] if creating `out_dir` or writing files fails.
pub fn export_pages_as_images(
    engine: &PdfEngine,
    doc_id: DocId,
    opts: &ExportPagesOptions,
    out_dir: &Path,
) -> Result<Vec<PathBuf>, UtilsError> {
    if opts.pages.is_empty() {
        return Err(UtilsError::EmptyInput("pages must not be empty"));
    }
    if !(MIN_EXPORT_DPI..=MAX_EXPORT_DPI).contains(&opts.dpi) {
        return Err(UtilsError::UnsupportedDpi(opts.dpi));
    }

    fs::create_dir_all(out_dir)?;

    let ext = match opts.format {
        ExportImageFormat::Png => "png",
        ExportImageFormat::Webp => "webp",
        ExportImageFormat::Jpeg => "jpg",
    };

    let mut seen_pages = HashSet::with_capacity(opts.pages.len());
    let mut written = Vec::with_capacity(opts.pages.len());
    for &page_index in &opts.pages {
        if !seen_pages.insert(page_index) {
            continue;
        }
        let (width, height, rgba) = render_page_at_dpi_rgba(engine, doc_id, page_index, opts.dpi)?;
        let encoded = encode_rgba_buffer(&rgba, width, height, opts.format, opts.jpeg_quality)?;
        let filename = format!("page_{}.{ext}", page_index.saturating_add(1));
        let path = out_dir.join(filename);
        write_bytes_atomically(out_dir, &path, &encoded, "kitepdf-page")?;
        written.push(path);
    }

    Ok(written)
}

pub(crate) fn create_exclusive_temp_file(
    dir: &Path,
    prefix: &str,
) -> std::io::Result<(PathBuf, File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".{prefix}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique temporary file",
    ))
}

fn write_bytes_atomically(
    dir: &Path,
    target_path: &Path,
    bytes: &[u8],
    prefix: &str,
) -> std::io::Result<()> {
    let (tmp_path, mut file) = create_exclusive_temp_file(dir, prefix)?;
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.flush()?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, target_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

pub(crate) fn encode_png_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, UtilsError> {
    let _ = validate_export_rgba_bytes(width, height)?;
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(rgba, width, height, ExtendedColorType::Rgba8)
        .map_err(|err| UtilsError::ImageEncode(err.to_string()))?;
    Ok(out)
}

fn encode_rgba_buffer(
    rgba: &[u8],
    width: u32,
    height: u32,
    format: ExportImageFormat,
    jpeg_quality: u8,
) -> Result<Vec<u8>, UtilsError> {
    let _ = validate_export_rgba_bytes(width, height)?;
    match format {
        ExportImageFormat::Png => encode_png_rgba(rgba, width, height),
        ExportImageFormat::Webp => {
            let mut out = Vec::new();
            image::codecs::webp::WebPEncoder::new_lossless(&mut out)
                .encode(rgba, width, height, ExtendedColorType::Rgba8)
                .map_err(|err| UtilsError::ImageEncode(err.to_string()))?;
            Ok(out)
        }
        ExportImageFormat::Jpeg => {
            let rgb = rgba_to_rgb_over_white(rgba);
            let mut out = Vec::new();
            let quality = jpeg_quality.clamp(1, 100);
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
                .encode(&rgb, width, height, ExtendedColorType::Rgb8)
                .map_err(|err| UtilsError::ImageEncode(err.to_string()))?;
            Ok(out)
        }
    }
}

fn rgba_to_rgb_over_white(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for &[r, g, b, a] in rgba.as_chunks::<4>().0 {
        if a == 255 {
            rgb.extend_from_slice(&[r, g, b]);
        } else if a == 0 {
            rgb.extend_from_slice(&[255, 255, 255]);
        } else {
            let alpha = u16::from(a);
            let inv = 255_u16 - alpha;
            let blend = |ch: u8| -> u8 {
                let val = (u16::from(ch) * alpha + 255_u16 * inv + 127_u16) / 255_u16;
                u8::try_from(val).unwrap_or(255)
            };
            rgb.extend_from_slice(&[blend(r), blend(g), blend(b)]);
        }
    }
    rgb
}

fn fetch_tile(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    tile_x: u16,
    tile_y: u16,
    zoom_pct: u16,
) -> Result<TileBitmap, UtilsError> {
    let req = RenderRequest {
        key: TileKey {
            doc_id,
            page_index,
            tile_x,
            tile_y,
            zoom_pct,
            preset: RenderPreset::PresentationGraphics,
        },
        priority: TilePriority::Visible,
        preset: RenderPreset::PresentationGraphics,
    };
    engine.render_tile_uncached(req).map_err(UtilsError::from)
}

fn blit_tile(
    dst: &mut [u8],
    page_w: u32,
    tile_x: u16,
    tile_y: u16,
    tile: &TileBitmap,
) -> Result<(), UtilsError> {
    let origin_x = u32::from(tile_x).saturating_mul(TILE_SIZE_PX);
    let origin_y = u32::from(tile_y).saturating_mul(TILE_SIZE_PX);
    let tile_w = tile.width();
    let tile_h = tile.height();
    let src = tile.rgba();

    let row_bytes = usize::try_from(tile_w)
        .ok()
        .and_then(|w| w.checked_mul(4))
        .ok_or_else(|| UtilsError::ImageEncode(String::from("tile row bytes overflow")))?;
    let stride = usize::try_from(page_w)
        .ok()
        .and_then(|w| w.checked_mul(4))
        .ok_or_else(|| UtilsError::ImageEncode(String::from("page stride overflow")))?;
    let tile_left_px = usize::try_from(origin_x)
        .map_err(|_| UtilsError::ImageEncode(String::from("tile origin_x overflow")))?;
    let tile_top_px = usize::try_from(origin_y)
        .map_err(|_| UtilsError::ImageEncode(String::from("tile origin_y overflow")))?;
    let tile_h_usize = usize::try_from(tile_h)
        .map_err(|_| UtilsError::ImageEncode(String::from("tile height overflow")))?;

    for row in 0..tile_h_usize {
        let src_start = row
            .checked_mul(row_bytes)
            .ok_or_else(|| UtilsError::ImageEncode(String::from("tile source offset overflow")))?;
        let src_end = src_start
            .checked_add(row_bytes)
            .ok_or_else(|| UtilsError::ImageEncode(String::from("tile source end overflow")))?;
        let dst_y = tile_top_px
            .checked_add(row)
            .ok_or_else(|| UtilsError::ImageEncode(String::from("tile destination y overflow")))?;
        let dst_start = dst_y
            .checked_mul(stride)
            .and_then(|y_off| {
                tile_left_px
                    .checked_mul(4)
                    .and_then(|x_off| y_off.checked_add(x_off))
            })
            .ok_or_else(|| {
                UtilsError::ImageEncode(String::from("tile destination offset overflow"))
            })?;
        let dst_end = dst_start.checked_add(row_bytes).ok_or_else(|| {
            UtilsError::ImageEncode(String::from("tile destination end overflow"))
        })?;

        let src_slice = src.get(src_start..src_end).ok_or_else(|| {
            UtilsError::ImageEncode(String::from("tile source row out of bounds"))
        })?;
        let dst_slice = dst.get_mut(dst_start..dst_end).ok_or_else(|| {
            UtilsError::ImageEncode(String::from("page destination row out of bounds"))
        })?;
        dst_slice.copy_from_slice(src_slice);
    }

    Ok(())
}

fn scale_u32_clamped(val: u32, scale: f64) -> Result<u32, UtilsError> {
    let raw = f64::from(val) * scale;
    if !raw.is_finite() || raw <= 0.0 {
        return Err(UtilsError::ImageEncode(String::from(
            "invalid scaled pixel dimension",
        )));
    }
    let rounded = raw.round().clamp(1.0, f64::from(u32::MAX));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounded is verified finite and clamped within 1.0..=u32::MAX"
    )]
    Ok(rounded as u32)
}

#[cfg(test)]
mod tests {
    use kite_core_types::{CacheConfig, TILE_BYTES_RGBA8};
    use kite_pdf_engine::PdfEngineConfig;
    use lopdf::content::{Content, Operation};
    use lopdf::{dictionary, Document, Object, Stream};

    use super::*;

    fn build_two_page_pdf() -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let pages_root_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! { "F1" => font_id },
        });

        let mut page_ids = Vec::new();
        for idx in 0..2 {
            let content = Content {
                operations: vec![
                    Operation::new("rg", vec![0.1.into(), 0.4.into(), 0.8.into()]),
                    Operation::new(
                        "re",
                        vec![480.0.into(), 200.0.into(), 80.0.into(), 350.0.into()],
                    ),
                    Operation::new("f", vec![]),
                    Operation::new("BT", vec![]),
                    Operation::new("rg", vec![0.0.into(), 0.0.into(), 0.0.into()]),
                    Operation::new("Tf", vec!["F1".into(), 14.0.into()]),
                    Operation::new("Td", vec![72.0.into(), 720.0.into()]),
                    Operation::new("Tj", vec![Object::string_literal(format!("Page {idx}"))]),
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
                "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
                "Contents" => content_id,
                "Resources" => resources_id,
            });
            page_ids.push(page_id);
        }

        doc.set_object(
            pages_root_id,
            dictionary! {
                "Type" => "Pages",
                "Count" => 2,
                "Kids" => page_ids.into_iter().map(Object::Reference).collect::<Vec<_>>(),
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
    fn renders_tiled_72_and_600_dpi_and_exports_all_formats() {
        let engine = new_test_engine();
        let (doc_id, _meta, _metrics) = engine
            .open_bytes(build_two_page_pdf(), None)
            .expect("open PDF");

        let (w72, h72, buf72) =
            render_page_at_dpi_rgba(&engine, doc_id, 0, 72).expect("72 DPI render");
        assert_eq!((w72, h72), (600, 800));
        assert_eq!(buf72.len(), 600 * 800 * 4);

        let (w600, h600, buf600) =
            render_page_at_dpi_rgba(&engine, doc_id, 0, 600).expect("600 DPI render");
        assert_eq!((w600, h600), (5000, 6667));
        assert_eq!(buf600.len(), 5000 * 6667 * 4);

        assert!(matches!(
            render_page_at_dpi_rgba(&engine, doc_id, 0, 71),
            Err(UtilsError::UnsupportedDpi(71))
        ));
        assert!(matches!(
            render_page_at_dpi_rgba(&engine, doc_id, 0, 601),
            Err(UtilsError::UnsupportedDpi(601))
        ));

        let out_dir =
            std::env::temp_dir().join(format!("kitepdf-export-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&out_dir);

        for (format, expected_magic) in [
            (ExportImageFormat::Png, &[0x89_u8, b'P', b'N', b'G'][..]),
            (ExportImageFormat::Webp, b"RIFF"),
            (ExportImageFormat::Jpeg, &[0xFF_u8, 0xD8, 0xFF][..]),
        ] {
            let paths = export_pages_as_images(
                &engine,
                doc_id,
                &ExportPagesOptions {
                    pages: vec![0, 1],
                    dpi: 144,
                    format,
                    jpeg_quality: 85,
                },
                &out_dir,
            )
            .expect("export images");
            assert_eq!(paths.len(), 2);
            for path in &paths {
                let bytes = fs::read(path).expect("read exported image");
                assert!(bytes.starts_with(expected_magic));
            }
        }

        let _ = fs::remove_dir_all(&out_dir);
        let _ = engine.close_document(doc_id);
    }

    #[test]
    fn validate_export_rgba_bytes_enforces_256_mib_cap() {
        assert_eq!(
            validate_export_rgba_bytes(8_192, 8_192).expect("exact 256 MiB fits"),
            MAX_EXPORT_RGBA_BYTES
        );
        assert!(matches!(
            validate_export_rgba_bytes(8_192, 8_193),
            Err(UtilsError::ImageEncode(_))
        ));
        assert!(matches!(
            validate_export_rgba_bytes(u32::MAX, 2),
            Err(UtilsError::ImageEncode(_))
        ));
    }

    #[test]
    fn export_pages_deduplicates_preserving_first_seen_order_and_leaves_no_temp_files() {
        let engine = new_test_engine();
        let (doc_id, _meta, _metrics) = engine
            .open_bytes(build_two_page_pdf(), None)
            .expect("open PDF");

        let out_dir =
            std::env::temp_dir().join(format!("kitepdf-export-dedup-{}", std::process::id()));
        let _ = fs::remove_dir_all(&out_dir);

        let paths = export_pages_as_images(
            &engine,
            doc_id,
            &ExportPagesOptions {
                pages: vec![1, 0, 1, 0, 1],
                dpi: 72,
                format: ExportImageFormat::Png,
                jpeg_quality: 85,
            },
            &out_dir,
        )
        .expect("export deduplicated pages");

        assert_eq!(paths.len(), 2);
        assert_eq!(
            paths[0].file_name().and_then(|n| n.to_str()),
            Some("page_2.png")
        );
        assert_eq!(
            paths[1].file_name().and_then(|n| n.to_str()),
            Some("page_1.png")
        );

        let entries: Vec<_> = fs::read_dir(&out_dir)
            .expect("read out_dir")
            .filter_map(Result::ok)
            .collect();
        assert_eq!(entries.len(), 2);

        let _ = fs::remove_dir_all(&out_dir);
        let _ = engine.close_document(doc_id);
    }
}
