//! Structured text extraction and document search with top-down coordinates.
//!
//! `PDFium` reports page coordinates with `(0, 0)` at the bottom-left corner (`y` increasing
//! upwards). This module converts every bounding rectangle to [`PageRectPt`] with `(0, 0)`
//! at the top-left corner (`y` increasing downwards) and validates all floating-point values.

use kite_core_types::{
    EngineError, PageIndex, PageRectPt, PdfLinkTarget, PdfPageLink, TextCharBox, TextSearchHit,
};
use pdfium_render::prelude::{
    PdfAction, PdfDocument, PdfLink, PdfPage, PdfPageIndex, PdfRect, PdfSearchDirection,
    PdfSearchOptions,
};

const MAX_COORD_ABS_PT: f32 = 1_000_000.0;
const SNIPPET_CONTEXT_CHARS: usize = 24;

/// Extracts every character and its top-down bounding rectangle from `page`.
///
/// # Errors
/// Returns [`EngineError::MalformedDocument`] if `PDFium` fails to load the page text layer.
pub(crate) fn extract_page_text_from_page(
    page: &PdfPage<'_>,
) -> Result<Vec<TextCharBox>, EngineError> {
    let page_height_pt = page.height().value;
    if !page_height_pt.is_finite() || page_height_pt <= 0.0 || page_height_pt > MAX_COORD_ABS_PT {
        return Err(EngineError::MalformedDocument {
            reason: format!("invalid page height ({page_height_pt} pt) during text extraction"),
        });
    }

    let text_page = page.text().map_err(|err| EngineError::MalformedDocument {
        reason: format!("failed to extract page text layer: {err}"),
    })?;

    let char_count = usize::try_from(text_page.len()).unwrap_or(0);
    let mut boxes = Vec::with_capacity(char_count);

    for text_char in text_page.chars().iter() {
        let Some(ch) = text_char.unicode_char() else {
            continue;
        };
        if ch == '\0' {
            continue;
        }

        let bounds = text_char
            .tight_bounds()
            .or_else(|_| text_char.loose_bounds());
        let Ok(pdf_rect) = bounds else {
            continue;
        };

        if let Some(bounds_pt) = pdf_rect_to_top_down(pdf_rect, page_height_pt) {
            boxes.push(TextCharBox { ch, bounds_pt });
        }
    }

    Ok(boxes)
}

/// Extracts all clickable hyperlink regions and resolved targets from `page`.
///
/// # Errors
/// Returns [`EngineError::MalformedDocument`] if the page height is non-finite or out of range.
pub(crate) fn extract_page_links_from_page(
    page: &PdfPage<'_>,
    page_count: u32,
) -> Result<Vec<PdfPageLink>, EngineError> {
    let page_height_pt = page.height().value;
    if !page_height_pt.is_finite() || page_height_pt <= 0.0 || page_height_pt > MAX_COORD_ABS_PT {
        return Err(EngineError::MalformedDocument {
            reason: format!("invalid page height ({page_height_pt} pt) during link extraction"),
        });
    }

    let mut links = Vec::new();
    for link in page.links().iter() {
        let Ok(pdf_rect) = link.rect() else {
            continue;
        };
        let Some(bounds_pt) = pdf_rect_to_top_down(pdf_rect, page_height_pt) else {
            continue;
        };
        let Some(target) = resolve_link_target(&link, page_count) else {
            continue;
        };
        links.push(PdfPageLink { bounds_pt, target });
    }

    Ok(links)
}

fn resolve_link_target(link: &PdfLink<'_>, page_count: u32) -> Option<PdfLinkTarget> {
    if let Some(page_index) = link
        .destination()
        .and_then(|dest| dest.page_index().ok())
        .and_then(|idx| PageIndex::try_from(idx).ok())
        .filter(|&idx| idx < page_count)
    {
        return Some(PdfLinkTarget::Page(page_index));
    }

    match link.action()? {
        PdfAction::LocalDestination(local) => {
            let dest = local.destination().ok()?;
            let raw_idx = dest.page_index().ok()?;
            let page_index = PageIndex::try_from(raw_idx).ok()?;
            if page_index < page_count {
                Some(PdfLinkTarget::Page(page_index))
            } else {
                None
            }
        }
        PdfAction::Uri(uri_action) => {
            let raw_uri = uri_action.uri().ok()?;
            sanitize_external_uri(&raw_uri).map(PdfLinkTarget::Uri)
        }
        PdfAction::RemoteDestination(_)
        | PdfAction::EmbeddedDestination(_)
        | PdfAction::Launch(_)
        | PdfAction::Unsupported(_) => None,
    }
}

fn sanitize_external_uri(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains(['\r', '\n', '\0']) {
        return None;
    }

    let is_safe_scheme = trimmed
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
        || trimmed
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
        || trimmed
            .get(..7)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("mailto:"));

    if is_safe_scheme {
        Some(trimmed.to_owned())
    } else {
        None
    }
}

/// Searches all pages in `document` for `query` (case-insensitive) up to `max_hits`.
///
/// # Errors
/// Returns [`EngineError::MalformedDocument`] if a page or its text layer cannot be loaded.
pub(crate) fn search_document_text(
    document: &PdfDocument<'_>,
    query: &str,
    max_hits: usize,
) -> Result<Vec<TextSearchHit>, EngineError> {
    if query.is_empty() || max_hits == 0 {
        return Ok(Vec::new());
    }

    let pages = document.pages();
    let page_count = u32::try_from(pages.len()).map_err(|_| EngineError::MalformedDocument {
        reason: String::from("document reported negative page count"),
    })?;

    let mut hits = Vec::new();
    let options = PdfSearchOptions::new();

    for page_index in 0..page_count {
        if hits.len() >= max_hits {
            break;
        }

        let pdf_index =
            PdfPageIndex::try_from(page_index).map_err(|_| EngineError::InvalidPageIndex {
                page_index,
                page_count,
            })?;
        let page = pages
            .get(pdf_index)
            .map_err(|err| EngineError::MalformedDocument {
                reason: format!("failed to load page {page_index} for search: {err}"),
            })?;

        let page_height_pt = page.height().value;
        if !page_height_pt.is_finite() || page_height_pt <= 0.0 || page_height_pt > MAX_COORD_ABS_PT
        {
            continue;
        }

        let text_page = page.text().map_err(|err| EngineError::MalformedDocument {
            reason: format!("failed to load text layer on page {page_index}: {err}"),
        })?;

        let search =
            text_page
                .search(query, &options)
                .map_err(|err| EngineError::MalformedDocument {
                    reason: format!("failed to initialize search on page {page_index}: {err}"),
                })?;

        let mut cached_page_text: Option<String> = None;
        let mut search_cursor_bytes = 0usize;

        for segments in search.iter(PdfSearchDirection::SearchForward) {
            if hits.len() >= max_hits {
                break;
            }

            let mut rects_pt = Vec::with_capacity(segments.len());
            let mut matched_parts = Vec::with_capacity(segments.len());

            for segment in segments.iter() {
                if let Some(rect) = pdf_rect_to_top_down(segment.bounds(), page_height_pt) {
                    rects_pt.push(rect);
                }
                let seg_text = segment.text();
                if !seg_text.is_empty() {
                    matched_parts.push(seg_text);
                }
            }

            let page_text = cached_page_text.get_or_insert_with(|| text_page.all());
            let snippet = build_snippet(page_text, query, &matched_parts, &mut search_cursor_bytes);

            hits.push(TextSearchHit {
                page_index: PageIndex::from(page_index),
                snippet,
                rects_pt,
            });
        }
    }

    Ok(hits)
}

/// Converts a `PDFium` bottom-left [`PdfRect`] into a validated top-down [`PageRectPt`].
pub(crate) fn pdf_rect_to_top_down(rect: PdfRect, page_height_pt: f32) -> Option<PageRectPt> {
    let raw_left = rect.left().value;
    let raw_right = rect.right().value;
    let raw_bottom = rect.bottom().value;
    let raw_top = rect.top().value;

    if !raw_left.is_finite()
        || !raw_right.is_finite()
        || !raw_bottom.is_finite()
        || !raw_top.is_finite()
        || !page_height_pt.is_finite()
    {
        return None;
    }

    if raw_left.abs() > MAX_COORD_ABS_PT
        || raw_right.abs() > MAX_COORD_ABS_PT
        || raw_bottom.abs() > MAX_COORD_ABS_PT
        || raw_top.abs() > MAX_COORD_ABS_PT
    {
        return None;
    }

    let (left, right) = if raw_left <= raw_right {
        (raw_left, raw_right)
    } else {
        (raw_right, raw_left)
    };

    let y1 = page_height_pt - raw_top;
    let y2 = page_height_pt - raw_bottom;
    let (top, bottom) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };

    Some(PageRectPt {
        left,
        top,
        right,
        bottom,
    })
}

fn build_snippet(
    page_text: &str,
    query: &str,
    matched_parts: &[String],
    cursor_bytes: &mut usize,
) -> String {
    if !page_text.is_empty() && *cursor_bytes <= page_text.len() {
        let tail = page_text.get(*cursor_bytes..).unwrap_or("");
        if let Some((rel_start, rel_end)) = find_case_insensitive_ascii_or_char(tail, query) {
            let abs_start = *cursor_bytes + rel_start;
            let abs_end = *cursor_bytes + rel_end;
            *cursor_bytes = abs_end;
            return slice_context_window(page_text, abs_start, abs_end);
        }
    }

    let joined = matched_parts.join(" ");
    let trimmed = joined.trim();
    if trimmed.is_empty() {
        query.to_owned()
    } else {
        normalize_whitespace(trimmed)
    }
}

fn find_case_insensitive_ascii_or_char(haystack: &str, needle: &str) -> Option<(usize, usize)> {
    if needle.is_empty() {
        return None;
    }
    if haystack.is_ascii() && needle.is_ascii() {
        let lower_hay = haystack.to_ascii_lowercase();
        let lower_needle = needle.to_ascii_lowercase();
        let start = lower_hay.find(&lower_needle)?;
        return Some((start, start + lower_needle.len()));
    }

    let lower_needle = needle.to_lowercase();
    for (start_byte, _) in haystack.char_indices() {
        let sub = haystack.get(start_byte..)?;
        let mut collected = String::new();
        for (rel_idx, ch) in sub.char_indices() {
            for lower_ch in ch.to_lowercase() {
                collected.push(lower_ch);
            }
            if collected == lower_needle {
                return Some((start_byte, start_byte + rel_idx + ch.len_utf8()));
            }
            if collected.len() > lower_needle.len().saturating_add(8) {
                break;
            }
        }
    }
    None
}

fn slice_context_window(text: &str, match_start: usize, match_end: usize) -> String {
    let prefix = text.get(..match_start).unwrap_or("");
    let start_byte = prefix
        .char_indices()
        .rev()
        .nth(SNIPPET_CONTEXT_CHARS.saturating_sub(1))
        .map_or(0, |(idx, _)| idx);

    let suffix = text.get(match_end..).unwrap_or("");
    let end_rel = suffix
        .char_indices()
        .nth(SNIPPET_CONTEXT_CHARS)
        .map_or(suffix.len(), |(idx, _)| idx);
    let end_byte = match_end.saturating_add(end_rel);

    let raw_slice = text.get(start_byte..end_byte).unwrap_or("");
    normalize_whitespace(raw_slice)
}

fn normalize_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = false;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use pdfium_render::prelude::PdfPoints;

    #[test]
    fn converts_bottom_left_pdf_rect_to_top_down() {
        let page_height = 842.0;
        let pdf_rect = PdfRect::new(
            PdfPoints::new(788.0),
            PdfPoints::new(72.0),
            PdfPoints::new(800.0),
            PdfPoints::new(140.0),
        );
        let converted = pdf_rect_to_top_down(pdf_rect, page_height).expect("valid rect");
        assert!((converted.left - 72.0).abs() < 1e-5);
        assert!((converted.right - 140.0).abs() < 1e-5);
        assert!((converted.top - 42.0).abs() < 1e-5);
        assert!((converted.bottom - 54.0).abs() < 1e-5);
    }

    #[test]
    fn rejects_non_finite_or_extreme_coordinates() {
        let nan_rect = PdfRect::new_from_values(f32::NAN, 0.0, 10.0, 10.0);
        assert!(pdf_rect_to_top_down(nan_rect, 800.0).is_none());

        let huge_rect = PdfRect::new_from_values(0.0, 0.0, 2_000_000.0, 10.0);
        assert!(pdf_rect_to_top_down(huge_rect, 800.0).is_none());
    }

    #[test]
    fn sanitizes_external_uris_and_rejects_unsafe_or_control_chars() {
        assert_eq!(
            sanitize_external_uri("  https://example.org/docs  ").as_deref(),
            Some("https://example.org/docs")
        );
        assert_eq!(
            sanitize_external_uri("HTTP://example.com").as_deref(),
            Some("HTTP://example.com")
        );
        assert_eq!(
            sanitize_external_uri("MailTo:team@example.org").as_deref(),
            Some("MailTo:team@example.org")
        );

        assert!(sanitize_external_uri("").is_none());
        assert!(sanitize_external_uri("   ").is_none());
        assert!(sanitize_external_uri("javascript:alert(1)").is_none());
        assert!(sanitize_external_uri("file:///etc/passwd").is_none());
        assert!(sanitize_external_uri("data:text/html,<script>").is_none());
        assert!(sanitize_external_uri("https://example.org/\nfoo").is_none());
        assert!(sanitize_external_uri("https://example.org/\rfoo").is_none());
        assert!(sanitize_external_uri("https://example.org/\0foo").is_none());
    }
}
