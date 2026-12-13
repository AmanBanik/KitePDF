//! Damage-driven page layout calculation, visible `512x512` tile composition,
//! and high-DPI Exam-Mode Pin Snippet bitmap capture.

use image::RgbaImage;
use kite_core_types::{
    DocId, EngineError, PageIndex, PageMetrics, PageRectPt, ReadingMode, RenderPreset,
    RenderRequest, TileBitmap, TileKey, TilePriority, MAX_ZOOM_PCT, MIN_ZOOM_PCT, TILE_SIZE_PX,
};
use kite_ml::{deskew_image, diagram_preserving_dark_mode, enhance_scanned_page};
use kite_pdf_engine::PdfEngine;
use slint::{Image, Rgba8Pixel, SharedPixelBuffer};

use crate::UiError;

/// Spacing between adjacent pages and canvas edges in logical pixels.
pub const PAGE_GAP_PX: f32 = 16.0;

/// Target zoom percentage (`250%`) used to capture crisp Exam-Mode Pin Snippet crops.
const PIN_CAPTURE_ZOOM_PCT: u16 = 250;

/// Maximum pixel dimension along either edge for a captured Pin Snippet bitmap.
const MAX_PIN_CAPTURE_EDGE_PX: u32 = 2048;

/// Laid-out page rectangle in document-canvas pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageLayoutRect {
    /// Zero-based PDF page index.
    pub page_index: PageIndex,
    /// Left edge of the page card in canvas pixels.
    pub x_px: f32,
    /// Top edge of the page card in canvas pixels.
    pub y_px: f32,
    /// Page display width in canvas pixels.
    pub width_px: f32,
    /// Page display height in canvas pixels.
    pub height_px: f32,
    /// Effective scale factor in pixels per PostScript point.
    pub scale_px_per_pt: f32,
}

/// Composed visible `512x512` (or clipped edge) tile ready for Slint rendering.
#[derive(Debug, Clone)]
pub struct ComposedTile {
    /// Cache key identifying the tile coordinates and zoom scale.
    pub key: TileKey,
    /// Left edge in canvas pixels.
    pub x_px: f32,
    /// Top edge in canvas pixels.
    pub y_px: f32,
    /// Tile width in canvas pixels.
    pub width_px: f32,
    /// Tile height in canvas pixels.
    pub height_px: f32,
    /// GPU/RGBA8 image handle passed directly to Slint `Image` quads.
    pub image: Image,
}

/// Computes canvas page rectangles for all pages, using `focused_page` and `canvas_height_px`
/// when `mode` is [`ReadingMode::SinglePage`] to isolate a single centered page.
pub fn compute_page_layouts_for_view(
    pages: &[PageMetrics],
    mode: ReadingMode,
    zoom_pct: u16,
    rotation_steps_cw: u8,
    canvas_width_px: f32,
    canvas_height_px: f32,
    focused_page: PageIndex,
) -> (Vec<PageLayoutRect>, f32) {
    if mode != ReadingMode::SinglePage || pages.is_empty() {
        return compute_page_layouts(pages, mode, zoom_pct, rotation_steps_cw, canvas_width_px);
    }

    let clamped_zoom = zoom_pct.clamp(MIN_ZOOM_PCT, MAX_ZOOM_PCT);
    let scale = f32::from(clamped_zoom) / 100.0;
    let safe_vp_w = if canvas_width_px.is_finite() {
        canvas_width_px.max(1.0)
    } else {
        1.0
    };
    let safe_vp_h = if canvas_height_px.is_finite() {
        canvas_height_px.max(1.0)
    } else {
        1.0
    };

    let page = pages
        .iter()
        .find(|p| p.page_index == focused_page)
        .copied()
        .unwrap_or(pages[0]);
    let (w_px, h_px) = oriented_pixel_size(page, scale, rotation_steps_cw);
    let x_px = ((safe_vp_w - w_px) * 0.5).max(PAGE_GAP_PX);
    let y_px = ((safe_vp_h - h_px) * 0.5).max(PAGE_GAP_PX);
    let total_h = (y_px + h_px + PAGE_GAP_PX).max(safe_vp_h);

    (
        vec![PageLayoutRect {
            page_index: page.page_index,
            x_px,
            y_px,
            width_px: w_px,
            height_px: h_px,
            scale_px_per_pt: scale,
        }],
        total_h,
    )
}

/// Computes canvas positions for all `pages` according to `mode`, `zoom_pct`,
/// clockwise `rotation_steps_cw`, and `viewport_w_px`, returning `(rects, total_content_height_px)`.
pub fn compute_page_layouts(
    pages: &[PageMetrics],
    mode: ReadingMode,
    zoom_pct: u16,
    rotation_steps_cw: u8,
    viewport_w_px: f32,
) -> (Vec<PageLayoutRect>, f32) {
    if pages.is_empty() {
        return (Vec::new(), 0.0);
    }

    let clamped_zoom = zoom_pct.clamp(MIN_ZOOM_PCT, MAX_ZOOM_PCT);
    let scale = f32::from(clamped_zoom) / 100.0;
    let safe_vp_w = if viewport_w_px.is_finite() {
        viewport_w_px.max(1.0)
    } else {
        1.0
    };

    let mut rects = Vec::with_capacity(pages.len());
    let mut cursor_y = PAGE_GAP_PX;

    match mode {
        ReadingMode::Continuous | ReadingMode::SinglePage => {
            for page in pages {
                let (w_px, h_px) = oriented_pixel_size(*page, scale, rotation_steps_cw);
                let x_px = ((safe_vp_w - w_px) * 0.5).max(PAGE_GAP_PX);
                rects.push(PageLayoutRect {
                    page_index: page.page_index,
                    x_px,
                    y_px: cursor_y,
                    width_px: w_px,
                    height_px: h_px,
                    scale_px_per_pt: scale,
                });
                cursor_y += h_px + PAGE_GAP_PX;
            }
        }
        ReadingMode::TwoPageSpread | _ => {
            let mut idx = 0usize;
            while idx < pages.len() {
                let left = pages[idx];
                let (lw, lh) = oriented_pixel_size(left, scale, rotation_steps_cw);
                let right_opt = pages.get(idx + 1).copied();

                if let Some(right) = right_opt {
                    let (rw, rh) = oriented_pixel_size(right, scale, rotation_steps_cw);
                    let row_h = lh.max(rh);
                    let spread_w = lw + PAGE_GAP_PX + rw;
                    let start_x = ((safe_vp_w - spread_w) * 0.5).max(PAGE_GAP_PX);

                    rects.push(PageLayoutRect {
                        page_index: left.page_index,
                        x_px: start_x,
                        y_px: cursor_y + (row_h - lh) * 0.5,
                        width_px: lw,
                        height_px: lh,
                        scale_px_per_pt: scale,
                    });
                    rects.push(PageLayoutRect {
                        page_index: right.page_index,
                        x_px: start_x + lw + PAGE_GAP_PX,
                        y_px: cursor_y + (row_h - rh) * 0.5,
                        width_px: rw,
                        height_px: rh,
                        scale_px_per_pt: scale,
                    });
                    cursor_y += row_h + PAGE_GAP_PX;
                    idx += 2;
                } else {
                    let x_px = ((safe_vp_w - lw) * 0.5).max(PAGE_GAP_PX);
                    rects.push(PageLayoutRect {
                        page_index: left.page_index,
                        x_px,
                        y_px: cursor_y,
                        width_px: lw,
                        height_px: lh,
                        scale_px_per_pt: scale,
                    });
                    cursor_y += lh + PAGE_GAP_PX;
                    idx += 1;
                }
            }
        }
    }

    (rects, cursor_y.max(PAGE_GAP_PX))
}

/// Composes visible `512x512` PDF tiles intersecting `[scroll_y_px, scroll_y_px + viewport_h_px]`
/// and triggers bounded `viewport ± 2` prefetching on `engine`.
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
pub fn compose_visible_tiles(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    scroll_y_px: f32,
    viewport_h_px: f32,
    zoom_pct: u16,
    preset: RenderPreset,
) -> Result<Vec<ComposedTile>, UiError> {
    compose_visible_tiles_with_rotation(
        engine,
        doc_id,
        layouts,
        scroll_y_px,
        viewport_h_px,
        zoom_pct,
        preset,
        0,
    )
}

/// Optional pure-Rust classical CV filters applied per visible tile during composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TileFilterOptions {
    /// Gamma contrast + neutral background whitening for faint/dingy scanned notes.
    pub scan_clean: bool,
    /// Diagram-preserving dark-mode luminance inversion for comfortable night reading.
    pub page_dark_mode: bool,
}

/// Composes visible `512x512` PDF tiles while applying `rotation_steps_cw` (`0..4`)
/// clockwise rotation in `90°` increments.
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
#[expect(
    clippy::too_many_arguments,
    reason = "compositor pass requires explicit viewport, zoom, preset, and rotation parameters"
)]
pub fn compose_visible_tiles_with_rotation(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    scroll_y_px: f32,
    viewport_h_px: f32,
    zoom_pct: u16,
    preset: RenderPreset,
    rotation_steps_cw: u8,
) -> Result<Vec<ComposedTile>, UiError> {
    compose_visible_tiles_with_filters(
        engine,
        doc_id,
        layouts,
        scroll_y_px,
        viewport_h_px,
        zoom_pct,
        preset,
        rotation_steps_cw,
        TileFilterOptions::default(),
    )
}

/// Composes visible `512x512` PDF tiles with rotation and pure-Rust CV filters.
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
#[expect(
    clippy::too_many_arguments,
    reason = "compositor pass requires explicit viewport, zoom, preset, rotation, and CV filter options"
)]
pub fn compose_visible_tiles_with_filters(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    scroll_y_px: f32,
    viewport_h_px: f32,
    zoom_pct: u16,
    preset: RenderPreset,
    rotation_steps_cw: u8,
    filters: TileFilterOptions,
) -> Result<Vec<ComposedTile>, UiError> {
    if layouts.is_empty() || !viewport_h_px.is_finite() || viewport_h_px <= 0.0 {
        return Ok(Vec::new());
    }

    let safe_scroll_y = if scroll_y_px.is_finite() {
        scroll_y_px.max(0.0)
    } else {
        0.0
    };
    let vis_top = safe_scroll_y;
    let vis_bottom = safe_scroll_y + viewport_h_px;
    let rot = rotation_steps_cw % 4;

    let mut tiles = Vec::new();
    let mut min_vis: Option<PageIndex> = None;
    let mut max_vis: Option<PageIndex> = None;

    for layout in layouts {
        if layout.y_px + layout.height_px <= vis_top || layout.y_px >= vis_bottom {
            continue;
        }

        min_vis = Some(min_vis.map_or(layout.page_index, |m| m.min(layout.page_index)));
        max_vis = Some(max_vis.map_or(layout.page_index, |m| m.max(layout.page_index)));

        let disp_px_w = positive_rounded_u32(layout.width_px);
        let disp_px_h = positive_rounded_u32(layout.height_px);
        let (raw_px_w, raw_px_h) = if rot % 2 == 1 {
            (disp_px_h, disp_px_w)
        } else {
            (disp_px_w, disp_px_h)
        };

        let cols = raw_px_w.div_ceil(TILE_SIZE_PX);
        let rows = raw_px_h.div_ceil(TILE_SIZE_PX);

        for row in 0..rows {
            let Ok(row_u16) = u16::try_from(row) else {
                break;
            };
            for col in 0..cols {
                let Ok(col_u16) = u16::try_from(col) else {
                    break;
                };

                let raw_x = col * TILE_SIZE_PX;
                let raw_y = row * TILE_SIZE_PX;
                let raw_w = (raw_px_w - raw_x).min(TILE_SIZE_PX);
                let raw_h = (raw_px_h - raw_y).min(TILE_SIZE_PX);

                let (disp_x, disp_y, disp_w, disp_h) =
                    rotated_subrect(raw_x, raw_y, raw_w, raw_h, raw_px_w, raw_px_h, rot);

                let tile_screen_top = layout.y_px + u32_to_f32_px(disp_y);
                let tile_screen_bottom = tile_screen_top + u32_to_f32_px(disp_h);
                if tile_screen_bottom <= vis_top || tile_screen_top >= vis_bottom {
                    continue;
                }

                let key = TileKey {
                    doc_id,
                    page_index: layout.page_index,
                    tile_x: col_u16,
                    tile_y: row_u16,
                    zoom_pct,
                };
                let bitmap = engine.get_or_render_tile(RenderRequest {
                    key,
                    priority: TilePriority::Visible,
                    preset,
                })?;

                let image = bitmap_to_filtered_rotated_slint_image(&bitmap, rot, filters);
                tiles.push(ComposedTile {
                    key,
                    x_px: layout.x_px + u32_to_f32_px(disp_x),
                    y_px: tile_screen_top,
                    width_px: u32_to_f32_px(disp_w),
                    height_px: u32_to_f32_px(disp_h),
                    image,
                });
            }
        }
    }

    if let (Some(min_p), Some(max_p)) = (min_vis, max_vis) {
        let _ = engine.evict_outside_window(doc_id, min_p, max_p);
        let _ = engine.prefetch_window(doc_id, min_p, max_p, zoom_pct, preset);
    }

    Ok(tiles)
}

/// Captures a high-DPI (`250%`) cropped raw RGBA8 buffer for pin snippets or on-demand OCR.
///
/// Captures a high-DPI (`250%`) cropped RGBA region, optionally applying clockwise page
/// rotation, scan deskew/cleanup, and diagram-preserving page dark mode.
///
/// # Errors
/// Returns [`UiError::InvalidPinRegion`] if `region_pt` is empty or non-finite,
/// or [`UiError::Engine`] if `PDFium` fails to rasterize an intersecting tile.
pub fn capture_region_rgba_with_options(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    region_pt: PageRectPt,
    preset: RenderPreset,
    rotation_steps_cw: u8,
    filters: TileFilterOptions,
) -> Result<(Vec<u8>, u32, u32), UiError> {
    if !region_pt.left.is_finite()
        || !region_pt.top.is_finite()
        || !region_pt.right.is_finite()
        || !region_pt.bottom.is_finite()
        || region_pt.right <= region_pt.left
        || region_pt.bottom <= region_pt.top
    {
        return Err(UiError::InvalidPinRegion);
    }

    let scale = f32::from(PIN_CAPTURE_ZOOM_PCT) / 100.0;
    let px_left = positive_floor_u32(region_pt.left.max(0.0) * scale);
    let px_top = positive_floor_u32(region_pt.top.max(0.0) * scale);
    let px_right = positive_ceil_u32(region_pt.right.max(0.0) * scale).max(px_left + 1);
    let px_bottom = positive_ceil_u32(region_pt.bottom.max(0.0) * scale).max(px_top + 1);

    let crop_w = (px_right - px_left).clamp(1, MAX_PIN_CAPTURE_EDGE_PX);
    let crop_h = (px_bottom - px_top).clamp(1, MAX_PIN_CAPTURE_EDGE_PX);
    let crop_right = px_left + crop_w;
    let crop_bottom = px_top + crop_h;

    let col_start = px_left / TILE_SIZE_PX;
    let col_end = (crop_right - 1) / TILE_SIZE_PX;
    let row_start = px_top / TILE_SIZE_PX;
    let row_end = (crop_bottom - 1) / TILE_SIZE_PX;

    let mut out = vec![255_u8; (crop_w as usize) * (crop_h as usize) * 4];

    for row in row_start..=row_end {
        let Ok(row_u16) = u16::try_from(row) else {
            break;
        };
        for col in col_start..=col_end {
            let Ok(col_u16) = u16::try_from(col) else {
                break;
            };

            let req = RenderRequest {
                key: TileKey {
                    doc_id,
                    page_index,
                    tile_x: col_u16,
                    tile_y: row_u16,
                    zoom_pct: PIN_CAPTURE_ZOOM_PCT,
                },
                priority: TilePriority::Visible,
                preset,
            };

            let bitmap = match engine.get_or_render_tile(req) {
                Ok(bmp) => bmp,
                Err(EngineError::InvalidBitmapDimensions { .. }) => continue,
                Err(err) => return Err(UiError::Engine(err)),
            };

            let tile_left = col * TILE_SIZE_PX;
            let tile_top = row * TILE_SIZE_PX;
            let tile_right = tile_left + bitmap.width();
            let tile_bottom = tile_top + bitmap.height();

            let copy_left = px_left.max(tile_left);
            let copy_top = px_top.max(tile_top);
            let copy_right = crop_right.min(tile_right);
            let copy_bottom = crop_bottom.min(tile_bottom);

            if copy_left >= copy_right || copy_top >= copy_bottom {
                continue;
            }

            let span_px = (copy_right - copy_left) as usize;
            let src = bitmap.rgba();
            let src_stride = bitmap.width() as usize * 4;
            let dst_stride = crop_w as usize * 4;

            for y in copy_top..copy_bottom {
                let src_row = (y - tile_top) as usize;
                let src_col = (copy_left - tile_left) as usize;
                let dst_row = (y - px_top) as usize;
                let dst_col = (copy_left - px_left) as usize;

                let src_off = src_row * src_stride + src_col * 4;
                let dst_off = dst_row * dst_stride + dst_col * 4;
                let byte_len = span_px * 4;
                out[dst_off..dst_off + byte_len].copy_from_slice(&src[src_off..src_off + byte_len]);
            }
        }
    }

    let (mut oriented, out_w, out_h) = rotate_rgba_buffer(&out, crop_w, crop_h, rotation_steps_cw);
    if filters.scan_clean || filters.page_dark_mode {
        if let Some(mut img) = RgbaImage::from_raw(out_w, out_h, oriented.clone()) {
            if filters.scan_clean {
                if let Ok(deskewed) = deskew_image(&img, 10.0) {
                    img = deskewed;
                }
                if let Ok(cleaned) = enhance_scanned_page(&img, 1.25, 228) {
                    img = cleaned;
                }
            }
            if filters.page_dark_mode {
                if let Ok(dark) = diagram_preserving_dark_mode(&img) {
                    img = dark;
                }
            }
            oriented = img.into_raw();
        }
    }

    Ok((oriented, out_w, out_h))
}

/// Captures a high-DPI (`250%`) cropped RGBA region from `engine`.
///
/// # Errors
/// Returns [`UiError::InvalidPinRegion`] if `region_pt` is empty or non-finite,
/// or [`UiError::Engine`] if `PDFium` fails to rasterize an intersecting tile.
pub fn capture_region_rgba(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    region_pt: PageRectPt,
    preset: RenderPreset,
) -> Result<(Vec<u8>, u32, u32), UiError> {
    capture_region_rgba_with_options(
        engine,
        doc_id,
        page_index,
        region_pt,
        preset,
        0,
        TileFilterOptions::default(),
    )
}

/// Captures a high-DPI (`250%`) cropped image for an Exam-Mode Pin Snippet card, applying
/// page rotation and active visual filters.
///
/// # Errors
/// Returns [`UiError::InvalidPinRegion`] if `region_pt` is empty or non-finite,
/// or [`UiError::Engine`] if `PDFium` fails to rasterize an intersecting tile.
pub fn capture_pin_snippet_with_options(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    region_pt: PageRectPt,
    preset: RenderPreset,
    rotation_steps_cw: u8,
    filters: TileFilterOptions,
) -> Result<Image, UiError> {
    let (out, crop_w, crop_h) = capture_region_rgba_with_options(
        engine,
        doc_id,
        page_index,
        region_pt,
        preset,
        rotation_steps_cw,
        filters,
    )?;
    let pixel_buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&out, crop_w, crop_h);
    Ok(Image::from_rgba8(pixel_buf))
}

/// Captures a high-DPI (`250%`) cropped image for an Exam-Mode Pin Snippet card.
///
/// # Errors
/// Returns [`UiError::InvalidPinRegion`] if `region_pt` is empty or non-finite,
/// or [`UiError::Engine`] if `PDFium` fails to rasterize an intersecting tile.
pub fn capture_pin_snippet(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    region_pt: PageRectPt,
    preset: RenderPreset,
) -> Result<Image, UiError> {
    capture_pin_snippet_with_options(
        engine,
        doc_id,
        page_index,
        region_pt,
        preset,
        0,
        TileFilterOptions::default(),
    )
}

fn bitmap_to_filtered_rotated_slint_image(
    bitmap: &TileBitmap,
    rotation_steps_cw: u8,
    filters: TileFilterOptions,
) -> Image {
    if !filters.scan_clean && !filters.page_dark_mode {
        return bitmap_to_rotated_slint_image(bitmap, rotation_steps_cw);
    }

    let Some(mut img) =
        RgbaImage::from_raw(bitmap.width(), bitmap.height(), bitmap.rgba().to_vec())
    else {
        return bitmap_to_rotated_slint_image(bitmap, rotation_steps_cw);
    };

    if filters.scan_clean {
        if let Ok(cleaned) = enhance_scanned_page(&img, 1.25, 228) {
            img = cleaned;
        }
    }
    if filters.page_dark_mode {
        if let Ok(dark) = diagram_preserving_dark_mode(&img) {
            img = dark;
        }
    }

    let filtered_bitmap = TileBitmap::new(img.width(), img.height(), img.into_raw());
    match filtered_bitmap {
        Ok(bmp) => bitmap_to_rotated_slint_image(&bmp, rotation_steps_cw),
        Err(_) => bitmap_to_rotated_slint_image(bitmap, rotation_steps_cw),
    }
}

fn rotate_rgba_buffer(
    src: &[u8],
    width: u32,
    height: u32,
    rotation_steps_cw: u8,
) -> (Vec<u8>, u32, u32) {
    let rot = rotation_steps_cw % 4;
    if rot == 0 {
        return (src.to_vec(), width, height);
    }

    let w = width as usize;
    let h = height as usize;
    let (out_w, out_h) = if rot % 2 == 1 {
        (height, width)
    } else {
        (width, height)
    };
    let mut rotated = vec![0_u8; w * h * 4];

    for y in 0..h {
        for x in 0..w {
            let (nx, ny, stride) = match rot {
                1 => (h - 1 - y, x, h),
                2 => (w - 1 - x, h - 1 - y, w),
                3 => (y, w - 1 - x, h),
                _ => (x, y, w),
            };
            let src_idx = (y * w + x) * 4;
            let dst_idx = (ny * stride + nx) * 4;
            rotated[dst_idx..dst_idx + 4].copy_from_slice(&src[src_idx..src_idx + 4]);
        }
    }

    (rotated, out_w, out_h)
}

/// Converts a [`TileBitmap`] into a Slint [`Image`], optionally rotating pixels clockwise
/// by `90° * (rotation_steps_cw % 4)`.
pub fn bitmap_to_rotated_slint_image(bitmap: &TileBitmap, rotation_steps_cw: u8) -> Image {
    let rot = rotation_steps_cw % 4;
    if rot == 0 {
        let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(
            bitmap.rgba(),
            bitmap.width(),
            bitmap.height(),
        );
        return Image::from_rgba8(buf);
    }

    let (rotated, out_w, out_h) = rotate_rgba_buffer(
        bitmap.rgba(),
        bitmap.width(),
        bitmap.height(),
        rotation_steps_cw,
    );
    let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&rotated, out_w, out_h);
    Image::from_rgba8(buf)
}

fn oriented_pixel_size(page: PageMetrics, scale: f32, rotation_steps_cw: u8) -> (f32, f32) {
    let raw_w = (page.width_pt * scale).round().max(1.0);
    let raw_h = (page.height_pt * scale).round().max(1.0);
    if rotation_steps_cw % 2 == 1 {
        (raw_h, raw_w)
    } else {
        (raw_w, raw_h)
    }
}

fn rotated_subrect(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    total_w: u32,
    total_h: u32,
    rot: u8,
) -> (u32, u32, u32, u32) {
    match rot % 4 {
        1 => (total_h.saturating_sub(y + h), x, h, w),
        2 => (
            total_w.saturating_sub(x + w),
            total_h.saturating_sub(y + h),
            w,
            h,
        ),
        3 => (y, total_w.saturating_sub(x + w), h, w),
        _ => (x, y, w, h),
    }
}

fn u32_to_f32_px(val: u32) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "page and tile pixel coordinates are <= 1_000_000, exact in f32 mantissa"
    )]
    let out = val as f32;
    out
}

fn positive_rounded_u32(val: f32) -> u32 {
    if !val.is_finite() {
        return 1;
    }
    let clamped = val.round().clamp(1.0, 1_000_000.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is verified finite within 1.0..=1_000_000.0"
    )]
    let out = clamped as u32;
    out
}

fn positive_floor_u32(val: f32) -> u32 {
    if !val.is_finite() {
        return 0;
    }
    let clamped = val.floor().clamp(0.0, 1_000_000.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is verified finite within 0.0..=1_000_000.0"
    )]
    let out = clamped as u32;
    out
}

fn positive_ceil_u32(val: f32) -> u32 {
    if !val.is_finite() {
        return 1;
    }
    let clamped = val.ceil().clamp(1.0, 1_000_000.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is verified finite within 1.0..=1_000_000.0"
    )]
    let out = clamped as u32;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pages(count: u32) -> Vec<PageMetrics> {
        (0..count)
            .map(|page_index| PageMetrics {
                page_index,
                width_pt: 595.0,
                height_pt: 842.0,
                rotation_deg: 0,
            })
            .collect()
    }

    #[test]
    fn continuous_layout_stacks_pages_with_16px_gaps() {
        let pages = sample_pages(3);
        let (rects, total_h) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
        assert_eq!(rects.len(), 3);
        assert!((rects[0].y_px - PAGE_GAP_PX).abs() < 0.01);
        assert!((rects[1].y_px - (PAGE_GAP_PX + 842.0 + PAGE_GAP_PX)).abs() < 0.01);
        assert!(total_h > rects[2].y_px + rects[2].height_px);
    }

    #[test]
    fn two_page_spread_places_facing_pages_side_by_side() {
        let pages = sample_pages(3);
        let (rects, _) = compute_page_layouts(&pages, ReadingMode::TwoPageSpread, 100, 0, 1400.0);
        assert_eq!(rects.len(), 3);
        assert!((rects[0].y_px - rects[1].y_px).abs() < 0.01);
        assert!(rects[1].x_px > rects[0].x_px + rects[0].width_px);
        assert!(rects[2].y_px > rects[0].y_px + rects[0].height_px);
    }

    #[test]
    fn rotation_swaps_page_layout_dimensions() {
        let pages = sample_pages(1);
        let (rects, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 1, 1000.0);
        assert_eq!(rects.len(), 1);
        assert!((rects[0].width_px - 842.0).abs() < 0.01);
        assert!((rects[0].height_px - 595.0).abs() < 0.01);
    }

    #[test]
    fn single_page_view_isolates_and_centers_focused_page() {
        let pages = sample_pages(4);
        let (rects, total_h) = compute_page_layouts_for_view(
            &pages,
            ReadingMode::SinglePage,
            100,
            0,
            1200.0,
            1100.0,
            2,
        );
        assert_eq!(rects.len(), 1);
        assert_eq!(rects[0].page_index, 2);
        assert!((rects[0].y_px - (1100.0 - 842.0) * 0.5).abs() < 0.01);
        assert!(total_h >= 1100.0 - 0.01);
    }
}
