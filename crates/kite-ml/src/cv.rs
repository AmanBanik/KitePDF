//! Pure-Rust classical computer vision filters for scanned pages and dark mode.

use image::{GrayImage, Luma, Rgba, RgbaImage};
use imageproc::contrast::otsu_level;
use imageproc::geometric_transformations::{rotate_about_center, Border, Interpolation};
use tracing::debug;

use crate::MlError;

/// Configuration for classical scanned-page cleanup and reading filters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanFilterConfig {
    /// Maximum absolute skew angle (in degrees) searched during deskewing.
    pub max_skew_deg: f32,
    /// Gamma exponent applied to midtone ink (`> 1.0` darkens faint strokes).
    pub gamma: f32,
    /// Near-neutral pixels with min-channel luminance `>= whiten_threshold` snap to white.
    pub whiten_threshold: u8,
    /// When true, applies diagram-preserving luminance inversion after cleanup.
    pub dark_mode: bool,
}

impl Default for ScanFilterConfig {
    fn default() -> Self {
        Self {
            max_skew_deg: 12.0,
            gamma: 1.25,
            whiten_threshold: 228,
            dark_mode: false,
        }
    }
}

fn validate_rgba(img: &RgbaImage) -> Result<(), MlError> {
    if img.width() == 0 || img.height() == 0 {
        return Err(MlError::InvalidInput(
            "image dimensions must be non-zero".to_owned(),
        ));
    }
    Ok(())
}

fn validate_max_angle(max_angle_deg: f32) -> Result<(), MlError> {
    if !max_angle_deg.is_finite() || !(0.0..=45.0).contains(&max_angle_deg) {
        return Err(MlError::InvalidInput(format!(
            "max_angle_deg must be finite and within [0, 45], got {max_angle_deg}"
        )));
    }
    Ok(())
}

/// Converts a floating-point index within `[0, max_exclusive - 1]` safely to `usize`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is clamped non-negative and strictly bounded before truncation"
)]
fn float_to_clamped_index(value: f32, max_exclusive: usize) -> usize {
    if max_exclusive == 0 || !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let idx = value.floor() as usize;
    idx.min(max_exclusive - 1)
}

/// Converts a normalized `[0.0, 1.0]` channel value to `u8`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "channel is clamped to [0.0, 1.0] before scaling to 0..=255"
)]
fn unit_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Computes horizontal projection-profile energy for candidate deskew rotation.
fn projection_energy(points: &[(f32, f32)], correction_deg: f32, bins: usize) -> f64 {
    let rad = correction_deg.to_radians();
    let (sin_t, cos_t) = rad.sin_cos();
    let mut row_counts = vec![0_u32; bins];
    let half_bins = 0.5 * f32::from(u16::try_from(bins).unwrap_or(u16::MAX));

    for &(dx, dy) in points {
        let y_rot = dx * sin_t + dy * cos_t + half_bins;
        if y_rot >= 0.0 {
            let idx = float_to_clamped_index(y_rot, bins);
            row_counts[idx] = row_counts[idx].saturating_add(1);
        }
    }

    row_counts
        .into_iter()
        .map(|c| {
            let cf = f64::from(c);
            cf * cf
        })
        .sum()
}

/// Estimates the dominant clockwise skew angle (in degrees) of a grayscale page
/// using Otsu foreground segmentation and horizontal projection-profile variance.
///
/// Positive return values indicate the content is tilted clockwise (so rotating by
/// `-angle` degrees restores horizontal baselines).
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if `gray` has zero dimensions or if
/// `max_angle_deg` is non-finite or outside `[0.0, 45.0]`.
pub fn estimate_skew_angle_deg(gray: &GrayImage, max_angle_deg: f32) -> Result<f32, MlError> {
    if gray.width() == 0 || gray.height() == 0 {
        return Err(MlError::InvalidInput(
            "grayscale image dimensions must be non-zero".to_owned(),
        ));
    }
    validate_max_angle(max_angle_deg)?;
    if max_angle_deg < 0.1 {
        return Ok(0.0);
    }

    let w = gray.width();
    let h = gray.height();
    let max_dim = w.max(h);
    let stride = (max_dim / 420).max(1);

    let sw = (w / stride).max(1);
    let sh = (h / stride).max(1);
    let mut sampled = GrayImage::new(sw, sh);
    for sy in 0..sh {
        let src_y = (sy * stride).min(h - 1);
        for sx in 0..sw {
            let src_x = (sx * stride).min(w - 1);
            sampled.put_pixel(sx, sy, *gray.get_pixel(src_x, src_y));
        }
    }

    let threshold = otsu_level(&sampled);
    if threshold == 0 {
        return Ok(0.0);
    }

    let cx = 0.5 * f32::from(u16::try_from(sw).unwrap_or(u16::MAX));
    let cy = 0.5 * f32::from(u16::try_from(sh).unwrap_or(u16::MAX));
    let mut ink_points = Vec::new();
    for (x, y, Luma([l])) in sampled.enumerate_pixels() {
        if *l < threshold {
            let xf = f32::from(u16::try_from(x).unwrap_or(u16::MAX));
            let yf = f32::from(u16::try_from(y).unwrap_or(u16::MAX));
            ink_points.push((xf - cx, yf - cy));
        }
    }

    if ink_points.len() < 16 {
        return Ok(0.0);
    }

    let diag = (f32::from(u16::try_from(sw).unwrap_or(u16::MAX))
        .hypot(f32::from(u16::try_from(sh).unwrap_or(u16::MAX))))
    .ceil();
    let bins = float_to_clamped_index(diag, 2048).max(32);

    // Search candidate clockwise tilt angles; to test tilt `a`, apply correction `-a`.
    let mut best_tilt = 0.0_f32;
    let mut best_energy = f64::NEG_INFINITY;

    let mut angle = -max_angle_deg;
    while angle <= max_angle_deg + 1e-4 {
        let energy = projection_energy(&ink_points, -angle, bins);
        if energy > best_energy {
            best_energy = energy;
            best_tilt = angle;
        }
        angle += 0.5;
    }

    let fine_start = (best_tilt - 0.6).max(-max_angle_deg);
    let fine_end = (best_tilt + 0.6).min(max_angle_deg);
    let mut fine = fine_start;
    while fine <= fine_end + 1e-4 {
        let energy = projection_energy(&ink_points, -fine, bins);
        if energy > best_energy {
            best_energy = energy;
            best_tilt = fine;
        }
        fine += 0.1;
    }

    debug!(skew_deg = best_tilt, "estimated scan skew angle");
    Ok(best_tilt)
}

/// Estimates scan skew on `img` and rotates clockwise-tilted scans back to horizontal.
///
/// Angles with magnitude `< 0.15°` return a clean copy without resampling blur.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if `img` is empty or `max_angle_deg` is invalid.
pub fn deskew_image(img: &RgbaImage, max_angle_deg: f32) -> Result<RgbaImage, MlError> {
    validate_rgba(img)?;
    validate_max_angle(max_angle_deg)?;

    let (w, h) = img.dimensions();
    let mut gray = GrayImage::new(w, h);
    for (x, y, Rgba([r, g, b, _])) in img.enumerate_pixels() {
        let luma = (u16::from(*r) * 77 + u16::from(*g) * 150 + u16::from(*b) * 29) >> 8;
        gray.put_pixel(x, y, Luma([u8::try_from(luma).unwrap_or(255)]));
    }

    let skew_deg = estimate_skew_angle_deg(&gray, max_angle_deg)?;
    if skew_deg.abs() < 0.15 {
        return Ok(img.clone());
    }

    let rotated = rotate_about_center(
        img,
        (-skew_deg).to_radians(),
        Interpolation::Bilinear,
        Border::Constant(Rgba([255, 255, 255, 255])),
    );
    Ok(rotated)
}

/// Applies gamma contrast enhancement to darker ink and whitens bright neutral paper noise.
///
/// Uses a precomputed 256-entry LUT so processing runs in a single linear pass
/// without intermediate bitmap allocations.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if `img` is empty or `gamma` is non-positive/non-finite.
pub fn enhance_scanned_page(
    img: &RgbaImage,
    gamma: f32,
    whiten_threshold: u8,
) -> Result<RgbaImage, MlError> {
    validate_rgba(img)?;
    if !gamma.is_finite() || gamma <= 0.0 || gamma > 10.0 {
        return Err(MlError::InvalidInput(format!(
            "gamma must be finite and within (0, 10], got {gamma}"
        )));
    }

    let mut lut = [0_u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let norm = f32::from(u8::try_from(i).unwrap_or(255)) / 255.0;
        *slot = unit_to_u8(norm.powf(gamma));
    }

    let (w, h) = img.dimensions();
    let mut out = RgbaImage::new(w, h);
    for (x, y, Rgba([r, g, b, a])) in img.enumerate_pixels() {
        let min_c = (*r).min(*g).min(*b);
        let max_c = (*r).max(*g).max(*b);
        let spread = max_c - min_c;

        // Snap bright near-neutral paper background to pure white while leaving
        // colorful highlighter marks or pastel figures untouched.
        if min_c >= whiten_threshold && spread <= 28 {
            out.put_pixel(x, y, Rgba([255, 255, 255, *a]));
        } else {
            out.put_pixel(
                x,
                y,
                Rgba([
                    lut[usize::from(*r)],
                    lut[usize::from(*g)],
                    lut[usize::from(*b)],
                    *a,
                ]),
            );
        }
    }

    Ok(out)
}

fn hsl_to_rgb(hue: f32, sat: f32, light: f32) -> (f32, f32, f32) {
    if sat <= 1e-5 {
        return (light, light, light);
    }
    let upper = if light < 0.5 {
        light * (1.0 + sat)
    } else {
        light + sat - light * sat
    };
    let lower = 2.0 * light - upper;
    let hue_to_rgb = |mut tc: f32| -> f32 {
        if tc < 0.0 {
            tc += 1.0;
        }
        if tc > 1.0 {
            tc -= 1.0;
        }
        if tc < 1.0 / 6.0 {
            lower + (upper - lower) * 6.0 * tc
        } else if tc < 0.5 {
            upper
        } else if tc < 2.0 / 3.0 {
            lower + (upper - lower) * (2.0 / 3.0 - tc) * 6.0
        } else {
            lower
        }
    };
    (
        hue_to_rgb(hue + 1.0 / 3.0),
        hue_to_rgb(hue),
        hue_to_rgb(hue - 1.0 / 3.0),
    )
}

/// Converts a document page image into dark mode while preserving colorful
/// diagrams, charts, photos, and highlighted annotations.
///
/// Neutral pixels (black text, gray borders, white paper) map into a high-contrast
/// dark-reading lightness range, while saturated pixels retain their true hue
/// and proportional brightness.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if `img` has zero width or height.
pub fn diagram_preserving_dark_mode(img: &RgbaImage) -> Result<RgbaImage, MlError> {
    validate_rgba(img)?;

    let (w, h) = img.dimensions();
    let mut out = RgbaImage::new(w, h);

    for (x, y, Rgba([r, g, b, a])) in img.enumerate_pixels() {
        let rf = f32::from(*r) / 255.0;
        let gf = f32::from(*g) / 255.0;
        let bf = f32::from(*b) / 255.0;

        let max_c = rf.max(gf).max(bf);
        let min_c = rf.min(gf).min(bf);
        let chroma = max_c - min_c;
        let l = f32::midpoint(max_c, min_c);

        // Smoothly transition between neutral paper/text inversion (chroma <= 0.10)
        // and saturated diagram/photo preservation (chroma >= 0.22).
        let preserve_weight = ((chroma - 0.10) / 0.12).clamp(0.0, 1.0);
        if preserve_weight >= 0.999 && l >= 0.26 {
            out.put_pixel(x, y, Rgba([*r, *g, *b, *a]));
            continue;
        }

        let s = if chroma <= 1e-5 {
            0.0
        } else {
            let denom = 1.0 - (2.0 * l - 1.0).abs();
            if denom <= 1e-5 {
                0.0
            } else {
                chroma / denom
            }
        };

        let hue = if chroma <= 1e-5 {
            0.0
        } else if (max_c - rf).abs() <= 1e-6 {
            ((gf - bf) / chroma + if gf < bf { 6.0 } else { 0.0 }) / 6.0
        } else if (max_c - gf).abs() <= 1e-6 {
            ((bf - rf) / chroma + 2.0) / 6.0
        } else {
            ((rf - gf) / chroma + 4.0) / 6.0
        };

        // Map white paper (l=1.0) -> obsidian ~0.07 and black ink (l=0.0) -> ~0.95.
        let inverted_l = 0.07 + 0.88 * (1.0 - l);
        // Slightly lift very dark chromatic lines so navy/forest diagram strokes stay legible.
        let diagram_l = if l < 0.26 { 0.26 + 0.5 * (0.26 - l) } else { l };
        let target_l = inverted_l * (1.0 - preserve_weight) + diagram_l * preserve_weight;
        let target_s = s * (0.35 + 0.65 * preserve_weight);

        let (nr, ng, nb) = hsl_to_rgb(hue, target_s, target_l);
        out.put_pixel(
            x,
            y,
            Rgba([unit_to_u8(nr), unit_to_u8(ng), unit_to_u8(nb), *a]),
        );
    }

    Ok(out)
}

/// Applies the configured classical CV pipeline (deskew -> contrast/whitening -> optional dark mode).
///
/// # Errors
///
/// Propagates [`MlError::InvalidInput`] if image dimensions or filter settings are invalid.
pub fn apply_scan_filters(
    img: &RgbaImage,
    config: &ScanFilterConfig,
) -> Result<RgbaImage, MlError> {
    validate_rgba(img)?;
    validate_max_angle(config.max_skew_deg)?;

    let mut current = if config.max_skew_deg >= 0.1 {
        deskew_image(img, config.max_skew_deg)?
    } else {
        img.clone()
    };

    if (config.gamma - 1.0).abs() > 1e-4 || config.whiten_threshold < 255 {
        current = enhance_scanned_page(&current, config.gamma, config.whiten_threshold)?;
    }

    if config.dark_mode {
        current = diagram_preserving_dark_mode(&current)?;
    }

    Ok(current)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_text_lines_page(width: u32, height: u32) -> RgbaImage {
        let mut img = RgbaImage::from_pixel(width, height, Rgba([255, 255, 255, 255]));
        let margin_y = (height / 8).max(8);
        let margin_x = (width / 8).max(8);
        let row_step = (height / 12).max(10) as usize;
        let band_h = (height / 80).max(2);
        let dash_w = (width / 20).max(4);
        for row_band in (margin_y..height.saturating_sub(margin_y)).step_by(row_step) {
            for y in row_band..(row_band + band_h).min(height) {
                for x in margin_x..width.saturating_sub(margin_x) {
                    if !(x / dash_w).is_multiple_of(5) {
                        img.put_pixel(x, y, Rgba([20, 20, 20, 255]));
                    }
                }
            }
        }
        img
    }

    #[test]
    fn deskew_recovers_known_synthetic_tilt() {
        let dim = if cfg!(miri) { 96 } else { 320 };
        let base = synthetic_text_lines_page(dim, dim);
        let known_tilt_deg = 4.5_f32;
        let skewed = rotate_about_center(
            &base,
            known_tilt_deg.to_radians(),
            Interpolation::Bilinear,
            Border::Constant(Rgba([255, 255, 255, 255])),
        );

        let mut gray = GrayImage::new(skewed.width(), skewed.height());
        for (x, y, Rgba([r, g, b, _])) in skewed.enumerate_pixels() {
            let l = (u16::from(*r) + u16::from(*g) + u16::from(*b)) / 3;
            gray.put_pixel(x, y, Luma([u8::try_from(l).unwrap_or(255)]));
        }

        let detected = match estimate_skew_angle_deg(&gray, 12.0) {
            Ok(val) => val,
            Err(err) => panic!("skew estimation failed: {err}"),
        };
        assert!(
            (detected - known_tilt_deg).abs() <= 0.8,
            "expected detected skew near {known_tilt_deg} deg, got {detected}"
        );

        let deskewed = match deskew_image(&skewed, 12.0) {
            Ok(img) => img,
            Err(err) => panic!("deskew_image failed: {err}"),
        };
        assert_eq!(deskewed.dimensions(), skewed.dimensions());
    }

    #[test]
    fn enhance_scanned_page_whitening_and_gamma_behave_monotonically() {
        let mut img = RgbaImage::new(3, 1);
        img.put_pixel(0, 0, Rgba([238, 236, 232, 255])); // dingy neutral paper
        img.put_pixel(1, 0, Rgba([120, 120, 120, 255])); // faint pencil stroke
        img.put_pixel(2, 0, Rgba([245, 240, 160, 255])); // yellow highlighter

        let out = match enhance_scanned_page(&img, 1.4, 225) {
            Ok(res) => res,
            Err(err) => panic!("enhance_scanned_page failed: {err}"),
        };
        assert_eq!(*out.get_pixel(0, 0), Rgba([255, 255, 255, 255]));
        assert!(
            out.get_pixel(1, 0)[0] < 120,
            "gamma > 1.0 should darken faint strokes"
        );
        // Yellow highlighter has spread > 28 so it must NOT be wiped to white.
        assert!(
            out.get_pixel(2, 0)[2] < 200,
            "yellow highlight chroma must be preserved"
        );
    }

    #[test]
    fn dark_mode_inverts_neutral_paper_while_preserving_saturated_diagrams() {
        let mut img = RgbaImage::new(3, 1);
        img.put_pixel(0, 0, Rgba([252, 252, 252, 255])); // white background
        img.put_pixel(1, 0, Rgba([12, 12, 12, 255])); // black text
        img.put_pixel(2, 0, Rgba([30, 110, 220, 255])); // saturated blue chart bar

        let dark = match diagram_preserving_dark_mode(&img) {
            Ok(res) => res,
            Err(err) => panic!("dark mode failed: {err}"),
        };
        let bg = dark.get_pixel(0, 0);
        let text = dark.get_pixel(1, 0);
        let chart = dark.get_pixel(2, 0);

        assert!(bg[0] < 40 && bg[1] < 40 && bg[2] < 40, "paper became dark");
        assert!(
            text[0] > 210 && text[1] > 210 && text[2] > 210,
            "black text became crisp light ink"
        );
        assert!(
            chart[2] > chart[0] + 100 && chart[2] > chart[1] + 50,
            "saturated blue diagram retained hue and luminance: {chart:?}"
        );
    }

    #[test]
    fn invalid_zero_image_returns_error() {
        let empty = RgbaImage::new(0, 0);
        assert!(matches!(
            deskew_image(&empty, 10.0),
            Err(MlError::InvalidInput(_))
        ));
        assert!(matches!(
            enhance_scanned_page(&empty, 1.2, 220),
            Err(MlError::InvalidInput(_))
        ));
        assert!(matches!(
            diagram_preserving_dark_mode(&empty),
            Err(MlError::InvalidInput(_))
        ));
    }
}
