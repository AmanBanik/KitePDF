//! Converting `PNG`, `JPEG`, and `WebP` raster images into multi-page PDF documents.

use std::io::Cursor;

use image::{ColorType, DynamicImage, GenericImageView, ImageFormat, ImageReader, Limits};
use lopdf::{Dictionary, Document, Object, Stream};

use crate::page_export::validate_export_rgba_bytes;
use crate::UtilsError;

const A4_WIDTH_PT: f64 = 595.28;
const A4_HEIGHT_PT: f64 = 841.89;
const LETTER_WIDTH_PT: f64 = 612.0;
const LETTER_HEIGHT_PT: f64 = 792.0;
pub(crate) const MAX_DECODE_DIMENSION_PX: u32 = 16_384;
pub(crate) const MAX_DECODE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

pub(crate) fn bounded_decode_limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_DIMENSION_PX);
    limits.max_image_height = Some(MAX_DECODE_DIMENSION_PX);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    limits
}

/// Target PDF page size preset for [`images_to_pdf`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PageSizePreset {
    /// Size each page to match the image's natural dimensions (`px * 72 / 96` pt).
    #[default]
    FitImage,
    /// Standard ISO A4 portrait page (`595.28 x 841.89 pt`).
    A4,
    /// Standard US Letter portrait page (`612.0 x 792.0 pt`).
    Letter,
}

/// An input raster image buffer and human-readable label for diagnostics.
#[derive(Debug, Clone)]
pub struct ImageInput {
    /// Encoded `PNG`, `JPEG`, or `WebP` image bytes.
    pub bytes: Vec<u8>,
    /// Display name or filename used in error messages.
    pub label: String,
}

/// Page layout options for [`images_to_pdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImagesToPdfOptions {
    /// Page sizing preset applied to generated pages.
    pub page_size: PageSizePreset,
    /// Symmetric outer margin in PostScript points (`1 pt = 1/72 in`).
    pub margin_pt: f32,
}

impl Default for ImagesToPdfOptions {
    fn default() -> Self {
        Self {
            page_size: PageSizePreset::FitImage,
            margin_pt: 0.0,
        }
    }
}

/// Converts one or more `PNG`, `JPEG`, or `WebP` images into a multi-page PDF byte buffer.
///
/// Alpha channels are composited over an opaque white background before embedding.
/// JPEGs with `RGB8` or `L8` color spaces are embedded directly with `DCTDecode`, while
/// `PNG` and `WebP` images are embedded as `FlateDecode`-compressed `RGB8` `/XObject /Image`
/// streams.
///
/// # Errors
/// Returns [`UtilsError::EmptyInput`] if `images` is empty or any image buffer is empty;
/// [`UtilsError::ImageDecode`] if any image cannot be decoded, exceeds `16_384` px per side,
/// or has zero dimensions; [`UtilsError::ImageEncode`] if decoded RGBA dimensions exceed the
/// `256 MiB` limit; or [`UtilsError::PdfWrite`] if `margin_pt` is invalid/exceeds page
/// bounds or PDF serialization fails.
pub fn images_to_pdf(
    images: &[ImageInput],
    opts: &ImagesToPdfOptions,
) -> Result<Vec<u8>, UtilsError> {
    if images.is_empty() {
        return Err(UtilsError::EmptyInput("images must not be empty"));
    }
    if !opts.margin_pt.is_finite() || opts.margin_pt < 0.0 {
        return Err(UtilsError::PdfWrite(format!(
            "invalid margin_pt: {}",
            opts.margin_pt
        )));
    }

    let margin = f64::from(opts.margin_pt);
    let mut doc = Document::with_version("1.5");
    let pages_root_id = doc
        .try_new_object_id()
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;
    let mut page_ids = Vec::with_capacity(images.len());

    for input in images {
        let page_id = append_image_page(&mut doc, pages_root_id, input, opts.page_size, margin)?;
        page_ids.push(page_id);
    }

    let page_count = i64::try_from(page_ids.len())
        .map_err(|_| UtilsError::PdfWrite(String::from("page count exceeds i64")))?;
    let mut pages_dict = Dictionary::new();
    pages_dict.set("Type", Object::Name(b"Pages".to_vec()));
    pages_dict.set("Count", Object::Integer(page_count));
    pages_dict.set(
        "Kids",
        Object::Array(page_ids.into_iter().map(Object::Reference).collect()),
    );
    doc.set_object(pages_root_id, Object::Dictionary(pages_dict));

    let mut catalog = Dictionary::new();
    catalog.set("Type", Object::Name(b"Catalog".to_vec()));
    catalog.set("Pages", Object::Reference(pages_root_id));
    let catalog_id = doc
        .try_add_object(Object::Dictionary(catalog))
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;
    doc.trailer.set("Root", Object::Reference(catalog_id));

    let mut out = Vec::new();
    doc.save_to(&mut out)
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;
    Ok(out)
}

fn append_image_page(
    doc: &mut Document,
    pages_root_id: lopdf::ObjectId,
    input: &ImageInput,
    page_size: PageSizePreset,
    margin: f64,
) -> Result<lopdf::ObjectId, UtilsError> {
    if input.bytes.is_empty() {
        return Err(UtilsError::EmptyInput("image bytes must not be empty"));
    }

    let mut dim_reader = ImageReader::new(Cursor::new(&input.bytes))
        .with_guessed_format()
        .map_err(|err| {
            UtilsError::ImageDecode(format!("failed to inspect '{}': {err}", input.label))
        })?;
    dim_reader.limits(bounded_decode_limits());
    let (hdr_w, hdr_h) = dim_reader.into_dimensions().map_err(|err| {
        UtilsError::ImageDecode(format!("failed to decode '{}': {err}", input.label))
    })?;
    if hdr_w == 0 || hdr_h == 0 {
        return Err(UtilsError::ImageDecode(format!(
            "image '{}' has zero dimensions ({hdr_w}x{hdr_h})",
            input.label
        )));
    }
    let _ = validate_export_rgba_bytes(hdr_w, hdr_h)?;

    let mut reader = ImageReader::new(Cursor::new(&input.bytes))
        .with_guessed_format()
        .map_err(|err| {
            UtilsError::ImageDecode(format!("failed to inspect '{}': {err}", input.label))
        })?;
    reader.limits(bounded_decode_limits());
    let guessed_format = reader.format();
    let decoded = reader.decode().map_err(|err| {
        UtilsError::ImageDecode(format!("failed to decode '{}': {err}", input.label))
    })?;
    let (width_px, height_px) = decoded.dimensions();
    if width_px == 0 || height_px == 0 {
        return Err(UtilsError::ImageDecode(format!(
            "image '{}' has zero dimensions ({width_px}x{height_px})",
            input.label
        )));
    }
    let _ = validate_export_rgba_bytes(width_px, height_px)?;

    let image_stream = build_image_xobject(&input.bytes, guessed_format, &decoded)?;
    let image_id = doc
        .try_add_object(Object::Stream(image_stream))
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;

    let natural_width_pt = f64::from(width_px) * 72.0 / 96.0;
    let natural_height_pt = f64::from(height_px) * 72.0 / 96.0;
    let (page_w, page_h) = match page_size {
        PageSizePreset::FitImage => (natural_width_pt, natural_height_pt),
        PageSizePreset::A4 => (A4_WIDTH_PT, A4_HEIGHT_PT),
        PageSizePreset::Letter => (LETTER_WIDTH_PT, LETTER_HEIGHT_PT),
    };

    let avail_w = page_w - 2.0 * margin;
    let avail_h = page_h - 2.0 * margin;
    if avail_w <= 0.0 || avail_h <= 0.0 {
        return Err(UtilsError::PdfWrite(format!(
            "margin_pt ({margin}) exceeds page dimensions ({page_w:.2}x{page_h:.2} pt) for '{}'",
            input.label
        )));
    }

    let scale = (avail_w / natural_width_pt).min(avail_h / natural_height_pt);
    let draw_w = natural_width_pt * scale;
    let draw_h = natural_height_pt * scale;
    let x = (page_w - draw_w) * 0.5;
    let y = (page_h - draw_h) * 0.5;

    let content_bytes =
        format!("q {draw_w:.4} 0 0 {draw_h:.4} {x:.4} {y:.4} cm /Im0 Do Q").into_bytes();
    let mut content_stream = Stream::new(Dictionary::new(), content_bytes);
    let _ = content_stream.compress();
    let content_id = doc
        .try_add_object(Object::Stream(content_stream))
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;

    let mut xobject_dict = Dictionary::new();
    xobject_dict.set("Im0", Object::Reference(image_id));

    let mut resources_dict = Dictionary::new();
    resources_dict.set(
        "ProcSet",
        Object::Array(vec![
            Object::Name(b"PDF".to_vec()),
            Object::Name(b"ImageB".to_vec()),
            Object::Name(b"ImageC".to_vec()),
            Object::Name(b"ImageI".to_vec()),
        ]),
    );
    resources_dict.set("XObject", Object::Dictionary(xobject_dict));

    let mut page_dict = Dictionary::new();
    page_dict.set("Type", Object::Name(b"Page".to_vec()));
    page_dict.set("Parent", Object::Reference(pages_root_id));
    page_dict.set(
        "MediaBox",
        Object::Array(vec![
            Object::Real(0.0),
            Object::Real(0.0),
            Object::Real(page_w),
            Object::Real(page_h),
        ]),
    );
    page_dict.set("Resources", Object::Dictionary(resources_dict));
    page_dict.set("Contents", Object::Reference(content_id));

    doc.try_add_object(Object::Dictionary(page_dict))
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))
}

fn build_image_xobject(
    raw_bytes: &[u8],
    guessed_format: Option<ImageFormat>,
    decoded: &DynamicImage,
) -> Result<Stream, UtilsError> {
    let (width, height) = decoded.dimensions();
    let mut dict = Dictionary::new();
    dict.set("Type", Object::Name(b"XObject".to_vec()));
    dict.set("Subtype", Object::Name(b"Image".to_vec()));
    dict.set("Width", Object::Integer(i64::from(width)));
    dict.set("Height", Object::Integer(i64::from(height)));
    dict.set("BitsPerComponent", Object::Integer(8));

    if guessed_format == Some(ImageFormat::Jpeg) {
        match decoded.color() {
            ColorType::Rgb8 => {
                dict.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
                dict.set("Filter", Object::Name(b"DCTDecode".to_vec()));
                return Ok(Stream::new(dict, raw_bytes.to_vec()));
            }
            ColorType::L8 => {
                dict.set("ColorSpace", Object::Name(b"DeviceGray".to_vec()));
                dict.set("Filter", Object::Name(b"DCTDecode".to_vec()));
                return Ok(Stream::new(dict, raw_bytes.to_vec()));
            }
            _ => {}
        }
    }

    let rgb_bytes = flatten_to_rgb8_over_white(decoded)?;
    dict.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
    let mut stream = Stream::new(dict, rgb_bytes);
    let _ = stream.compress();
    Ok(stream)
}

fn flatten_to_rgb8_over_white(img: &DynamicImage) -> Result<Vec<u8>, UtilsError> {
    let (width, height) = img.dimensions();
    let pixel_count = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or_else(|| UtilsError::ImageDecode(String::from("image dimensions exceed usize")))?;
    let rgb_len = pixel_count
        .checked_mul(3)
        .ok_or_else(|| UtilsError::ImageDecode(String::from("RGB buffer size overflow")))?;

    if !img.color().has_alpha() {
        return Ok(img.to_rgb8().into_raw());
    }

    let rgba = img.to_rgba8();
    let mut rgb = Vec::with_capacity(rgb_len);
    for px in rgba.pixels() {
        let [r, g, b, a] = px.0;
        if a == 255 {
            rgb.extend_from_slice(&[r, g, b]);
        } else if a == 0 {
            rgb.extend_from_slice(&[255, 255, 255]);
        } else {
            let alpha = u16::from(a);
            let inv = 255_u16 - alpha;
            let blend = |ch: u8| -> u8 {
                let blended = (u16::from(ch) * alpha + 255_u16 * inv + 127_u16) / 255_u16;
                u8::try_from(blended).unwrap_or(255)
            };
            rgb.extend_from_slice(&[blend(r), blend(g), blend(b)]);
        }
    }

    Ok(rgb)
}

#[cfg(test)]
mod tests {
    use image::{ImageEncoder, RgbImage, Rgba, RgbaImage};

    use super::*;

    fn encode_png_rgba(width: u32, height: u32) -> Vec<u8> {
        let mut img = RgbaImage::new(width, height);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = if (x + y) % 2 == 0 {
                Rgba([220, 40, 40, 128])
            } else {
                Rgba([0, 0, 0, 0])
            };
        }
        let mut out = Vec::new();
        image::codecs::png::PngEncoder::new(&mut out)
            .write_image(img.as_raw(), width, height, image::ExtendedColorType::Rgba8)
            .expect("png encode");
        out
    }

    fn encode_jpeg_rgb(width: u32, height: u32) -> Vec<u8> {
        let mut img = RgbImage::new(width, height);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let r = u8::try_from((x * 13) % 256).unwrap_or(0);
            let g = u8::try_from((y * 17) % 256).unwrap_or(0);
            *px = image::Rgb([r, g, 180]);
        }
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 85)
            .encode(img.as_raw(), width, height, image::ExtendedColorType::Rgb8)
            .expect("jpeg encode");
        out
    }

    fn encode_webp_rgba(width: u32, height: u32) -> Vec<u8> {
        let img = RgbaImage::from_pixel(width, height, Rgba([20, 120, 220, 255]));
        let mut out = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut out)
            .encode(img.as_raw(), width, height, image::ExtendedColorType::Rgba8)
            .expect("webp encode");
        out
    }

    #[test]
    fn converts_png_jpeg_webp_to_pdf_with_expected_filters_and_boxes() {
        let png = encode_png_rgba(160, 80);
        let jpg = encode_jpeg_rgb(120, 90);
        let webp = encode_webp_rgba(64, 64);

        let inputs = vec![
            ImageInput {
                bytes: png,
                label: String::from("alpha.png"),
            },
            ImageInput {
                bytes: jpg,
                label: String::from("photo.jpg"),
            },
            ImageInput {
                bytes: webp,
                label: String::from("badge.webp"),
            },
        ];

        let pdf_bytes = images_to_pdf(
            &inputs,
            &ImagesToPdfOptions {
                page_size: PageSizePreset::A4,
                margin_pt: 24.0,
            },
        )
        .expect("images_to_pdf");

        let doc = Document::load_mem(&pdf_bytes).expect("pdf loads");
        let pages: Vec<_> = doc.page_iter().collect();
        assert_eq!(pages.len(), 3);

        let imgs_p2 = doc.get_page_images(pages[1]).expect("page images");
        assert_eq!(imgs_p2.len(), 1);
        assert_eq!(
            imgs_p2[0].filters.as_deref(),
            Some(&[String::from("DCTDecode")][..])
        );

        let content_p1 = String::from_utf8_lossy(&doc.get_page_content(pages[0])).into_owned();
        assert!(content_p1.contains("/Im0 Do"));

        let fit_pdf = images_to_pdf(
            &inputs[..1],
            &ImagesToPdfOptions {
                page_size: PageSizePreset::FitImage,
                margin_pt: 0.0,
            },
        )
        .expect("fit pdf");
        let fit_doc = Document::load_mem(&fit_pdf).expect("fit doc");
        let fit_page = fit_doc.page_iter().next().expect("fit page");
        let media_box = fit_doc
            .get_dictionary(fit_page)
            .and_then(|d| d.get(b"MediaBox"))
            .and_then(Object::as_array)
            .expect("media box");
        let w = media_box[2].as_f32().expect("w");
        let h = media_box[3].as_f32().expect("h");
        assert!((w - 120.0).abs() < 0.01);
        assert!((h - 60.0).abs() < 0.01);
    }

    #[test]
    fn rejects_empty_or_invalid_inputs() {
        assert!(matches!(
            images_to_pdf(&[], &ImagesToPdfOptions::default()),
            Err(UtilsError::EmptyInput(_))
        ));
        assert!(matches!(
            images_to_pdf(
                &[ImageInput {
                    bytes: b"not-an-image".to_vec(),
                    label: String::from("bad")
                }],
                &ImagesToPdfOptions::default()
            ),
            Err(UtilsError::ImageDecode(_))
        ));
    }

    fn crc32_ieee(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn patch_png_ihdr_dimensions(mut png: Vec<u8>, width: u32, height: u32) -> Vec<u8> {
        assert!(png.len() >= 33, "expected valid PNG header + IHDR");
        png[16..20].copy_from_slice(&width.to_be_bytes());
        png[20..24].copy_from_slice(&height.to_be_bytes());
        let crc = crc32_ieee(&png[12..29]);
        png[29..33].copy_from_slice(&crc.to_be_bytes());
        png
    }

    #[test]
    fn rejects_adversarial_oversized_image_headers_cleanly() {
        let base_png = encode_png_rgba(1, 1);

        let too_wide = patch_png_ihdr_dimensions(base_png.clone(), 16_385, 1);
        assert!(matches!(
            images_to_pdf(
                &[ImageInput {
                    bytes: too_wide,
                    label: String::from("too-wide.png"),
                }],
                &ImagesToPdfOptions::default(),
            ),
            Err(UtilsError::ImageDecode(_))
        ));

        let too_tall = patch_png_ihdr_dimensions(base_png.clone(), 1, 16_385);
        assert!(matches!(
            images_to_pdf(
                &[ImageInput {
                    bytes: too_tall,
                    label: String::from("too-tall.png"),
                }],
                &ImagesToPdfOptions::default(),
            ),
            Err(UtilsError::ImageDecode(_))
        ));

        let exceeds_rgba_cap = patch_png_ihdr_dimensions(base_png, 9_000, 9_000);
        assert!(matches!(
            images_to_pdf(
                &[ImageInput {
                    bytes: exceeds_rgba_cap,
                    label: String::from("rgba-bomb.png"),
                }],
                &ImagesToPdfOptions::default(),
            ),
            Err(UtilsError::ImageEncode(_))
        ));
    }
}
