//! Hierarchical PDF bookmark / outline tree extraction.
//!
//! Guards against cyclic bookmark graphs and excessive nesting depth in malformed PDFs.

use std::collections::HashSet;

use kite_core_types::{OutlineNode, PageIndex};
use pdfium_render::prelude::{PdfBookmark, PdfDocument};

const MAX_OUTLINE_DEPTH: usize = 256;

/// Extracts the full hierarchical outline tree from `document`.
pub(crate) fn extract_outline_tree(
    document: &PdfDocument<'_>,
    page_count: u32,
) -> Vec<OutlineNode> {
    let mut visited = HashSet::new();
    collect_siblings(document.bookmarks().root(), page_count, 0, &mut visited)
}

fn collect_siblings<'a>(
    first: Option<PdfBookmark<'a>>,
    page_count: u32,
    depth: usize,
    visited: &mut HashSet<PdfBookmark<'a>>,
) -> Vec<OutlineNode> {
    if depth >= MAX_OUTLINE_DEPTH {
        return Vec::new();
    }

    let mut nodes = Vec::new();
    let mut current = first;

    while let Some(bookmark) = current {
        if !visited.insert(bookmark.clone()) {
            break;
        }

        let title = bookmark.title().unwrap_or_default();
        let page_index = resolve_bookmark_page_index(&bookmark, page_count);
        let children = collect_siblings(
            bookmark.first_child(),
            page_count,
            depth.saturating_add(1),
            visited,
        );

        nodes.push(OutlineNode {
            title,
            page_index,
            children,
        });

        current = bookmark.next_sibling();
    }

    nodes
}

fn resolve_bookmark_page_index(bookmark: &PdfBookmark<'_>, page_count: u32) -> Option<PageIndex> {
    let raw_index = bookmark
        .destination()
        .and_then(|dest| dest.page_index().ok())
        .or_else(|| {
            bookmark
                .action()
                .as_ref()
                .and_then(|action| action.as_local_destination_action())
                .and_then(|local| local.destination().ok())
                .and_then(|dest| dest.page_index().ok())
        })?;

    PageIndex::try_from(raw_index)
        .ok()
        .filter(|&idx| idx < page_count)
}
