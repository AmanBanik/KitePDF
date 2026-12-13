//! PDF merging, page reordering, splitting, deletion, and rotation via `lopdf`.

use std::collections::{HashMap, HashSet};

use kite_core_types::PageIndex;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};

use crate::UtilsError;

const MAX_TREE_DEPTH: usize = 64;
const MAX_MERGE_PDF_BYTES: usize = 256 * 1024 * 1024;

/// A single source PDF and optional zero-based page selection for [`merge_pdfs`].
#[derive(Debug, Clone)]
pub struct MergeSource {
    /// Raw bytes of the input PDF document.
    pub pdf_bytes: Vec<u8>,
    /// Optional zero-based page indices to include in the exact order given.
    /// When `None`, all pages from the source document are included in original order.
    pub pages: Option<Vec<PageIndex>>,
}

/// A single kept-page directive for [`reorder_split_delete_pages`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageEditOp {
    /// Zero-based page index in the source PDF.
    pub page_index: PageIndex,
    /// Additional clockwise rotation in degrees (`0`, `90`, `180`, or `270`).
    pub rotate_cw_deg: u16,
}

#[derive(Debug, Clone)]
struct ExtractedOutline {
    title: Object,
    dest_array: Vec<Object>,
    children: Vec<ExtractedOutline>,
}

/// Merges one or more PDFs into a single PDF byte buffer.
///
/// Honors each source's optional [`MergeSource::pages`] selection and ordering,
/// cleanly renumbers object IDs to avoid collisions, preserves page `/Annots` and
/// `/Resources`, and remaps `/Outlines` bookmarks to the merged page object IDs.
///
/// # Errors
/// Returns [`UtilsError::EmptyInput`] if `sources` is empty, any source buffer is empty,
/// or zero total pages are selected; [`UtilsError::InvalidPageIndex`] if any selected
/// page index exceeds a source's page count; [`UtilsError::PdfParse`] if any source or
/// aggregate input exceeds the `256 MiB` limit or cannot be parsed; or
/// [`UtilsError::PdfWrite`] if the merged PDF cannot be serialized.
pub fn merge_pdfs(sources: &[MergeSource]) -> Result<Vec<u8>, UtilsError> {
    if sources.is_empty() {
        return Err(UtilsError::EmptyInput("sources must not be empty"));
    }
    validate_merge_sources_budget(sources)?;

    let mut target = Document::with_version("1.5");
    let pages_root_id = target
        .try_new_object_id()
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;

    let mut merged_page_ids: Vec<ObjectId> = Vec::new();
    let mut merged_outlines: Vec<ExtractedOutline> = Vec::new();

    for source in sources {
        if source.pdf_bytes.is_empty() {
            return Err(UtilsError::EmptyInput("source pdf_bytes must not be empty"));
        }

        let src_doc = Document::load_mem(&source.pdf_bytes)
            .map_err(|err| UtilsError::PdfParse(err.to_string()))?;
        let src_pages: Vec<ObjectId> = src_doc.page_iter().collect();
        let page_count = u32::try_from(src_pages.len())
            .map_err(|_| UtilsError::PdfParse(String::from("source page count exceeds u32")))?;

        if page_count == 0 {
            return Err(UtilsError::PdfParse(String::from(
                "source PDF contains zero pages",
            )));
        }

        if src_doc.version.as_str() > target.version.as_str() && src_doc.version.as_str() <= "1.7" {
            target.version.clone_from(&src_doc.version);
        }

        let ops: Vec<PageEditOp> = match &source.pages {
            Some(indices) => {
                let mut list = Vec::with_capacity(indices.len());
                for &page_index in indices {
                    if page_index >= page_count {
                        return Err(UtilsError::InvalidPageIndex {
                            page_index,
                            page_count,
                        });
                    }
                    list.push(PageEditOp {
                        page_index,
                        rotate_cw_deg: 0,
                    });
                }
                list
            }
            None => (0..page_count)
                .map(|page_index| PageEditOp {
                    page_index,
                    rotate_cw_deg: 0,
                })
                .collect(),
        };

        if ops.is_empty() {
            continue;
        }

        let src_page_to_new = append_pages_from_doc(
            &src_doc,
            &src_pages,
            &ops,
            pages_root_id,
            &mut target,
            &mut merged_page_ids,
        )?;

        let mut source_outlines = extract_doc_outlines(&src_doc, &src_pages, &src_page_to_new);
        merged_outlines.append(&mut source_outlines);
    }

    if merged_page_ids.is_empty() {
        return Err(UtilsError::EmptyInput(
            "merged document must contain at least one page",
        ));
    }

    finalize_document(target, pages_root_id, merged_page_ids, &merged_outlines)
}

/// Builds a new PDF containing only the pages specified by `ops` in exact `ops` order.
///
/// Applies each operation's `rotate_cw_deg` (`0`, `90`, `180`, or `270`) modulo 360 on top
/// of any existing or inherited `/Rotate` attribute, while preserving `/Annots` and `/Resources`.
///
/// # Errors
/// Returns [`UtilsError::EmptyInput`] if `pdf_bytes` or `ops` is empty;
/// [`UtilsError::InvalidPageIndex`] if any `op.page_index` exceeds the document's page count;
/// [`UtilsError::PdfParse`] if `pdf_bytes` cannot be parsed; or [`UtilsError::PdfWrite`] if
/// a rotation angle is invalid or serialization fails.
pub fn reorder_split_delete_pages(
    pdf_bytes: &[u8],
    ops: &[PageEditOp],
) -> Result<Vec<u8>, UtilsError> {
    if pdf_bytes.is_empty() {
        return Err(UtilsError::EmptyInput("pdf_bytes must not be empty"));
    }
    if ops.is_empty() {
        return Err(UtilsError::EmptyInput("ops must not be empty"));
    }
    validate_pdf_byte_budget(pdf_bytes.len(), "input PDF")?;

    let src_doc =
        Document::load_mem(pdf_bytes).map_err(|err| UtilsError::PdfParse(err.to_string()))?;
    build_edited_pdf(&src_doc, ops)
}

/// Splits `pdf_bytes` into separate valid PDFs for each inclusive `[start_page, end_page]` range.
///
/// # Errors
/// Returns [`UtilsError::EmptyInput`] if `pdf_bytes` or `ranges` is empty;
/// [`UtilsError::InvalidRange`] if any range is inverted (`start_page > end_page`) or
/// `end_page` exceeds the document's page count; [`UtilsError::PdfParse`] if `pdf_bytes`
/// cannot be parsed; or [`UtilsError::PdfWrite`] if any split PDF fails to serialize.
pub fn split_pdf_ranges(
    pdf_bytes: &[u8],
    ranges: &[(PageIndex, PageIndex)],
) -> Result<Vec<Vec<u8>>, UtilsError> {
    if pdf_bytes.is_empty() {
        return Err(UtilsError::EmptyInput("pdf_bytes must not be empty"));
    }
    if ranges.is_empty() {
        return Err(UtilsError::EmptyInput("ranges must not be empty"));
    }
    validate_pdf_byte_budget(pdf_bytes.len(), "input PDF")?;

    let src_doc =
        Document::load_mem(pdf_bytes).map_err(|err| UtilsError::PdfParse(err.to_string()))?;
    let src_pages: Vec<ObjectId> = src_doc.page_iter().collect();
    let page_count = u32::try_from(src_pages.len())
        .map_err(|_| UtilsError::PdfParse(String::from("source page count exceeds u32")))?;

    if page_count == 0 {
        return Err(UtilsError::PdfParse(String::from(
            "source PDF contains zero pages",
        )));
    }

    for &(start_page, end_page) in ranges {
        if start_page > end_page || end_page >= page_count {
            return Err(UtilsError::InvalidRange {
                start_page,
                end_page,
                page_count,
            });
        }
    }

    let mut outputs = Vec::with_capacity(ranges.len());
    for &(start_page, end_page) in ranges {
        let ops: Vec<PageEditOp> = (start_page..=end_page)
            .map(|page_index| PageEditOp {
                page_index,
                rotate_cw_deg: 0,
            })
            .collect();
        outputs.push(build_edited_pdf_with_pages(&src_doc, &src_pages, &ops)?);
    }

    Ok(outputs)
}

fn validate_merge_sources_budget(sources: &[MergeSource]) -> Result<(), UtilsError> {
    validate_merge_byte_lengths(sources.iter().map(|s| s.pdf_bytes.len()))
}

fn validate_merge_byte_lengths(lengths: impl IntoIterator<Item = usize>) -> Result<(), UtilsError> {
    let mut aggregate_bytes: usize = 0;
    for len in lengths {
        if len == 0 {
            return Err(UtilsError::EmptyInput("source pdf_bytes must not be empty"));
        }
        validate_pdf_byte_budget(len, "source PDF")?;
        aggregate_bytes = aggregate_bytes
            .checked_add(len)
            .filter(|&total| total <= MAX_MERGE_PDF_BYTES)
            .ok_or_else(|| {
                UtilsError::PdfParse(format!(
                    "aggregate merge input exceeds {MAX_MERGE_PDF_BYTES}-byte limit"
                ))
            })?;
    }
    Ok(())
}

fn validate_pdf_byte_budget(len: usize, label: &str) -> Result<(), UtilsError> {
    if len > MAX_MERGE_PDF_BYTES {
        return Err(UtilsError::PdfParse(format!(
            "{label} size ({len} bytes) exceeds {MAX_MERGE_PDF_BYTES}-byte limit"
        )));
    }
    Ok(())
}

fn build_edited_pdf(src_doc: &Document, ops: &[PageEditOp]) -> Result<Vec<u8>, UtilsError> {
    let src_pages: Vec<ObjectId> = src_doc.page_iter().collect();
    build_edited_pdf_with_pages(src_doc, &src_pages, ops)
}

fn build_edited_pdf_with_pages(
    src_doc: &Document,
    src_pages: &[ObjectId],
    ops: &[PageEditOp],
) -> Result<Vec<u8>, UtilsError> {
    let page_count = u32::try_from(src_pages.len())
        .map_err(|_| UtilsError::PdfParse(String::from("source page count exceeds u32")))?;
    if page_count == 0 {
        return Err(UtilsError::PdfParse(String::from(
            "source PDF contains zero pages",
        )));
    }

    for &op in ops {
        if op.page_index >= page_count {
            return Err(UtilsError::InvalidPageIndex {
                page_index: op.page_index,
                page_count,
            });
        }
        if !matches!(op.rotate_cw_deg, 0 | 90 | 180 | 270) {
            return Err(UtilsError::PdfWrite(format!(
                "unsupported rotation {} deg (expected 0, 90, 180, or 270)",
                op.rotate_cw_deg
            )));
        }
    }

    let version = if src_doc.version.as_str() >= "1.5" && src_doc.version.as_str() <= "1.7" {
        src_doc.version.as_str()
    } else {
        "1.5"
    };
    let mut target = Document::with_version(version);
    let pages_root_id = target
        .try_new_object_id()
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;
    let mut out_pages = Vec::with_capacity(ops.len());

    let src_page_to_new = append_pages_from_doc(
        src_doc,
        src_pages,
        ops,
        pages_root_id,
        &mut target,
        &mut out_pages,
    )?;
    let outlines = extract_doc_outlines(src_doc, src_pages, &src_page_to_new);

    finalize_document(target, pages_root_id, out_pages, &outlines)
}

fn append_pages_from_doc(
    src_doc: &Document,
    src_pages: &[ObjectId],
    ops: &[PageEditOp],
    pages_root_id: ObjectId,
    target: &mut Document,
    out_pages: &mut Vec<ObjectId>,
) -> Result<HashMap<ObjectId, ObjectId>, UtilsError> {
    let all_src_pages: HashSet<ObjectId> = src_pages.iter().copied().collect();
    let page_tree_ids = collect_page_tree_ids(src_doc, src_pages);

    let mut planned_new_ids = Vec::with_capacity(ops.len());
    let mut src_page_to_new: HashMap<ObjectId, ObjectId> = HashMap::new();

    for &op in ops {
        let src_page_idx = usize::try_from(op.page_index)
            .map_err(|_| UtilsError::PdfParse(String::from("page index exceeds usize")))?;
        let src_page_id = *src_pages.get(src_page_idx).ok_or_else(|| {
            UtilsError::PdfParse(format!("missing source page {}", op.page_index))
        })?;
        let new_page_id = target
            .try_new_object_id()
            .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;
        src_page_to_new.entry(src_page_id).or_insert(new_page_id);
        planned_new_ids.push((op, src_page_id, new_page_id));
    }

    let mut shared_obj_map: HashMap<ObjectId, ObjectId> = HashMap::new();

    for (op, src_page_id, new_page_id) in planned_new_ids {
        let src_page_dict = src_doc
            .get_dictionary(src_page_id)
            .map_err(|err| UtilsError::PdfParse(format!("invalid page dictionary: {err}")))?;

        let mut new_page_dict = Dictionary::new();
        for (key, value) in src_page_dict {
            if key == b"Parent" || key == b"B" || key == b"StructParents" {
                continue;
            }
            let cloned_val = clone_object_with_remap(
                src_doc,
                value,
                target,
                &mut shared_obj_map,
                &all_src_pages,
                &page_tree_ids,
                &src_page_to_new,
                src_page_id,
                new_page_id,
                0,
            )?;
            new_page_dict.set(key.clone(), cloned_val);
        }

        // Materialize inheritable attributes (ISO 32000-1 Table 30) so decoupling from
        // the source /Pages tree never drops inherited /Resources, /MediaBox, /CropBox, or /Rotate.
        for inherited_key in [b"Resources".as_slice(), b"MediaBox", b"CropBox"] {
            if !new_page_dict.has(inherited_key) {
                if let Some(inherited_val) =
                    find_inherited_page_attr(src_doc, src_page_dict, inherited_key)
                {
                    let cloned = clone_object_with_remap(
                        src_doc,
                        &inherited_val,
                        target,
                        &mut shared_obj_map,
                        &all_src_pages,
                        &page_tree_ids,
                        &src_page_to_new,
                        src_page_id,
                        new_page_id,
                        0,
                    )?;
                    new_page_dict.set(inherited_key.to_vec(), cloned);
                }
            }
        }

        let base_rotate = if new_page_dict.has(b"Rotate") {
            new_page_dict
                .get_deref(b"Rotate", target)
                .and_then(Object::as_i64)
                .unwrap_or(0)
        } else {
            find_inherited_page_attr(src_doc, src_page_dict, b"Rotate")
                .and_then(|obj| deref_cloned_int(src_doc, &obj))
                .unwrap_or(0)
        };

        let normalized_base = base_rotate.rem_euclid(360);
        let combined_rotate = (normalized_base + i64::from(op.rotate_cw_deg)) % 360;
        if combined_rotate == 0 {
            new_page_dict.remove(b"Rotate");
        } else {
            new_page_dict.set("Rotate", Object::Integer(combined_rotate));
        }

        new_page_dict.set("Type", Object::Name(b"Page".to_vec()));
        new_page_dict.set("Parent", Object::Reference(pages_root_id));

        target.set_object(new_page_id, Object::Dictionary(new_page_dict));
        out_pages.push(new_page_id);
    }

    Ok(src_page_to_new)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Recursive object cloner threads source graph guards and per-page remap context cleanly"
)]
fn clone_object_with_remap(
    src_doc: &Document,
    obj: &Object,
    target: &mut Document,
    shared_obj_map: &mut HashMap<ObjectId, ObjectId>,
    all_src_pages: &HashSet<ObjectId>,
    page_tree_ids: &HashSet<ObjectId>,
    src_page_to_new: &HashMap<ObjectId, ObjectId>,
    current_src_page_id: ObjectId,
    current_new_page_id: ObjectId,
    depth: usize,
) -> Result<Object, UtilsError> {
    if depth >= MAX_TREE_DEPTH {
        return Err(UtilsError::PdfParse(String::from(
            "PDF object graph exceeded recursion limit",
        )));
    }

    match obj {
        Object::Reference(ref_id) => {
            if *ref_id == current_src_page_id {
                return Ok(Object::Reference(current_new_page_id));
            }
            if let Some(&mapped_page_id) = src_page_to_new.get(ref_id) {
                return Ok(Object::Reference(mapped_page_id));
            }
            if all_src_pages.contains(ref_id) || page_tree_ids.contains(ref_id) {
                return Ok(Object::Null);
            }
            if let Some(&existing_new_id) = shared_obj_map.get(ref_id) {
                return Ok(Object::Reference(existing_new_id));
            }
            let Some(src_target) = src_doc.objects.get(ref_id) else {
                return Ok(Object::Null);
            };

            let new_id = target
                .try_new_object_id()
                .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;
            // Insert before recursing to break any cyclic references in annotations/forms.
            shared_obj_map.insert(*ref_id, new_id);

            let cloned = clone_object_with_remap(
                src_doc,
                src_target,
                target,
                shared_obj_map,
                all_src_pages,
                page_tree_ids,
                src_page_to_new,
                current_src_page_id,
                current_new_page_id,
                depth + 1,
            )?;
            target.set_object(new_id, cloned);
            Ok(Object::Reference(new_id))
        }
        Object::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(clone_object_with_remap(
                    src_doc,
                    item,
                    target,
                    shared_obj_map,
                    all_src_pages,
                    page_tree_ids,
                    src_page_to_new,
                    current_src_page_id,
                    current_new_page_id,
                    depth + 1,
                )?);
            }
            Ok(Object::Array(out))
        }
        Object::Dictionary(dict) => {
            let cloned_dict = clone_dict_with_remap(
                src_doc,
                dict,
                target,
                shared_obj_map,
                all_src_pages,
                page_tree_ids,
                src_page_to_new,
                current_src_page_id,
                current_new_page_id,
                depth + 1,
            )?;
            Ok(Object::Dictionary(cloned_dict))
        }
        Object::Stream(stream) => {
            let cloned_dict = clone_dict_with_remap(
                src_doc,
                &stream.dict,
                target,
                shared_obj_map,
                all_src_pages,
                page_tree_ids,
                src_page_to_new,
                current_src_page_id,
                current_new_page_id,
                depth + 1,
            )?;
            let mut new_stream = Stream::new(cloned_dict, stream.content.clone());
            new_stream.allows_compression = stream.allows_compression;
            Ok(Object::Stream(new_stream))
        }
        primitive => Ok(primitive.clone()),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared dictionary cloning helper matching clone_object_with_remap"
)]
fn clone_dict_with_remap(
    src_doc: &Document,
    dict: &Dictionary,
    target: &mut Document,
    shared_obj_map: &mut HashMap<ObjectId, ObjectId>,
    all_src_pages: &HashSet<ObjectId>,
    page_tree_ids: &HashSet<ObjectId>,
    src_page_to_new: &HashMap<ObjectId, ObjectId>,
    current_src_page_id: ObjectId,
    current_new_page_id: ObjectId,
    depth: usize,
) -> Result<Dictionary, UtilsError> {
    let mut out = Dictionary::new();
    for (key, value) in dict {
        let cloned_val = clone_object_with_remap(
            src_doc,
            value,
            target,
            shared_obj_map,
            all_src_pages,
            page_tree_ids,
            src_page_to_new,
            current_src_page_id,
            current_new_page_id,
            depth,
        )?;
        out.set(key.clone(), cloned_val);
    }
    Ok(out)
}

fn collect_page_tree_ids(src_doc: &Document, src_pages: &[ObjectId]) -> HashSet<ObjectId> {
    let mut tree_ids = HashSet::new();
    if let Ok(catalog) = src_doc.catalog() {
        if let Ok(pages_root) = catalog.get(b"Pages").and_then(Object::as_reference) {
            tree_ids.insert(pages_root);
        }
    }

    for &page_id in src_pages {
        let mut cur = src_doc
            .get_dictionary(page_id)
            .ok()
            .and_then(|d| d.get(b"Parent").ok())
            .and_then(|o| o.as_reference().ok());
        let mut hops = 0usize;
        while let Some(parent_id) = cur {
            if !tree_ids.insert(parent_id) || hops >= MAX_TREE_DEPTH {
                break;
            }
            hops += 1;
            cur = src_doc
                .get_dictionary(parent_id)
                .ok()
                .and_then(|d| d.get(b"Parent").ok())
                .and_then(|o| o.as_reference().ok());
        }
    }

    tree_ids
}

fn find_inherited_page_attr(
    src_doc: &Document,
    page_dict: &Dictionary,
    key: &[u8],
) -> Option<Object> {
    let mut cur_parent = page_dict
        .get(b"Parent")
        .ok()
        .and_then(|obj| obj.as_reference().ok());
    let mut visited = HashSet::new();

    while let Some(parent_id) = cur_parent {
        if !visited.insert(parent_id) || visited.len() > MAX_TREE_DEPTH {
            break;
        }
        let Ok(parent_dict) = src_doc.get_dictionary(parent_id) else {
            break;
        };
        if let Ok(val) = parent_dict.get(key) {
            return Some(val.clone());
        }
        cur_parent = parent_dict
            .get(b"Parent")
            .ok()
            .and_then(|obj| obj.as_reference().ok());
    }
    None
}

fn deref_cloned_int(doc: &Document, obj: &Object) -> Option<i64> {
    doc.dereference(obj).ok().and_then(|(_, o)| o.as_i64().ok())
}

fn extract_doc_outlines(
    src_doc: &Document,
    src_pages: &[ObjectId],
    src_page_to_new: &HashMap<ObjectId, ObjectId>,
) -> Vec<ExtractedOutline> {
    let Ok(catalog) = src_doc.catalog() else {
        return Vec::new();
    };
    let Ok(outlines_dict) = src_doc.get_dict_in_dict(catalog, b"Outlines") else {
        return Vec::new();
    };
    let Ok(first_ref) = outlines_dict.get(b"First").and_then(Object::as_reference) else {
        return Vec::new();
    };

    let named_dests = collect_named_destinations(src_doc, catalog);
    let mut visited = HashSet::new();
    collect_outline_siblings(
        src_doc,
        first_ref,
        src_pages,
        src_page_to_new,
        &named_dests,
        &mut visited,
        0,
    )
}

fn collect_outline_siblings(
    src_doc: &Document,
    first_id: ObjectId,
    src_pages: &[ObjectId],
    src_page_to_new: &HashMap<ObjectId, ObjectId>,
    named_dests: &HashMap<Vec<u8>, Object>,
    visited: &mut HashSet<ObjectId>,
    depth: usize,
) -> Vec<ExtractedOutline> {
    if depth >= MAX_TREE_DEPTH {
        return Vec::new();
    }

    let mut items = Vec::new();
    let mut cur = Some(first_id);

    while let Some(item_id) = cur {
        if !visited.insert(item_id) {
            break;
        }
        let Ok(item_dict) = src_doc.get_dictionary(item_id) else {
            break;
        };

        let children = if let Ok(child_id) = item_dict.get(b"First").and_then(Object::as_reference)
        {
            collect_outline_siblings(
                src_doc,
                child_id,
                src_pages,
                src_page_to_new,
                named_dests,
                visited,
                depth + 1,
            )
        } else {
            Vec::new()
        };

        let title = item_dict
            .get_deref(b"Title", src_doc)
            .cloned()
            .unwrap_or_else(|_| Object::string_literal(""));

        if let Some(dest_array) =
            resolve_remapped_dest(src_doc, item_dict, src_pages, src_page_to_new, named_dests)
        {
            items.push(ExtractedOutline {
                title,
                dest_array,
                children,
            });
        } else if !children.is_empty() {
            // Preserve parent bookmark structure if children target kept pages.
            let fallback_dest = children[0].dest_array.clone();
            items.push(ExtractedOutline {
                title,
                dest_array: fallback_dest,
                children,
            });
        }

        cur = item_dict
            .get(b"Next")
            .ok()
            .and_then(|obj| obj.as_reference().ok());
    }

    items
}

fn resolve_remapped_dest(
    src_doc: &Document,
    item_dict: &Dictionary,
    src_pages: &[ObjectId],
    src_page_to_new: &HashMap<ObjectId, ObjectId>,
    named_dests: &HashMap<Vec<u8>, Object>,
) -> Option<Vec<Object>> {
    let dest_obj = if let Ok(dest) = item_dict.get(b"Dest") {
        dest
    } else if let Ok(action) = src_doc.get_dict_in_dict(item_dict, b"A") {
        let cmd = action.get(b"S").ok().and_then(|o| o.as_name().ok())?;
        if cmd != b"GoTo" {
            return None;
        }
        action.get(b"D").ok()?
    } else {
        return None;
    };

    resolve_dest_object(
        src_doc,
        dest_obj,
        src_pages,
        src_page_to_new,
        named_dests,
        0,
    )
}

fn resolve_dest_object(
    src_doc: &Document,
    dest_obj: &Object,
    src_pages: &[ObjectId],
    src_page_to_new: &HashMap<ObjectId, ObjectId>,
    named_dests: &HashMap<Vec<u8>, Object>,
    depth: usize,
) -> Option<Vec<Object>> {
    if depth >= MAX_TREE_DEPTH {
        return None;
    }

    let resolved = src_doc
        .dereference(dest_obj)
        .map_or(dest_obj, |(_, obj)| obj);

    match resolved {
        Object::Array(arr) => {
            let first = arr.first()?;
            let src_page_id = match first {
                Object::Reference(id) => *id,
                Object::Integer(idx) => {
                    let idx_usize = usize::try_from(*idx).ok()?;
                    *src_pages.get(idx_usize)?
                }
                _ => return None,
            };
            let new_page_id = *src_page_to_new.get(&src_page_id)?;
            let mut remapped = Vec::with_capacity(arr.len().max(2));
            remapped.push(Object::Reference(new_page_id));
            if arr.len() > 1 {
                for item in &arr[1..] {
                    // Only keep safe scalar/name entries in destination parameters.
                    match item {
                        Object::Name(_) | Object::Integer(_) | Object::Real(_) | Object::Null => {
                            remapped.push(item.clone());
                        }
                        _ => {}
                    }
                }
            }
            if remapped.len() == 1 {
                remapped.push(Object::Name(b"Fit".to_vec()));
            }
            Some(remapped)
        }
        Object::Name(key) | Object::String(key, _) => {
            let target = named_dests.get(key)?;
            resolve_dest_object(
                src_doc,
                target,
                src_pages,
                src_page_to_new,
                named_dests,
                depth + 1,
            )
        }
        Object::Dictionary(dict) => {
            let d = dict.get(b"D").ok()?;
            resolve_dest_object(
                src_doc,
                d,
                src_pages,
                src_page_to_new,
                named_dests,
                depth + 1,
            )
        }
        _ => None,
    }
}

fn collect_named_destinations(
    src_doc: &Document,
    catalog: &Dictionary,
) -> HashMap<Vec<u8>, Object> {
    let mut map = HashMap::new();
    if let Ok(dests_dict) = src_doc.get_dict_in_dict(catalog, b"Dests") {
        for (name, val) in dests_dict {
            map.insert(name.clone(), val.clone());
        }
    }
    if let Ok(names_dict) = src_doc.get_dict_in_dict(catalog, b"Names") {
        if let Ok(dests_tree) = src_doc.get_dict_in_dict(names_dict, b"Dests") {
            let mut visited = HashSet::new();
            collect_name_tree_dests(src_doc, dests_tree, &mut map, &mut visited, 0);
        }
    }
    map
}

fn collect_name_tree_dests(
    src_doc: &Document,
    node: &Dictionary,
    map: &mut HashMap<Vec<u8>, Object>,
    visited: &mut HashSet<ObjectId>,
    depth: usize,
) {
    if depth >= MAX_TREE_DEPTH {
        return;
    }
    if let Ok(names) = node.get_deref(b"Names", src_doc).and_then(Object::as_array) {
        for pair in names.as_chunks::<2>().0 {
            if let Ok(key) = pair[0].as_str() {
                map.insert(key.to_vec(), pair[1].clone());
            }
        }
    }
    if let Ok(kids) = node.get_deref(b"Kids", src_doc).and_then(Object::as_array) {
        for kid in kids {
            if let Ok(kid_id) = kid.as_reference() {
                if visited.insert(kid_id) {
                    if let Ok(kid_dict) = src_doc.get_dictionary(kid_id) {
                        collect_name_tree_dests(src_doc, kid_dict, map, visited, depth + 1);
                    }
                }
            }
        }
    }
}

fn finalize_document(
    mut target: Document,
    pages_root_id: ObjectId,
    page_ids: Vec<ObjectId>,
    outlines: &[ExtractedOutline],
) -> Result<Vec<u8>, UtilsError> {
    let page_count = i64::try_from(page_ids.len())
        .map_err(|_| UtilsError::PdfWrite(String::from("merged page count exceeds i64")))?;
    let kids: Vec<Object> = page_ids.into_iter().map(Object::Reference).collect();

    let mut pages_dict = Dictionary::new();
    pages_dict.set("Type", Object::Name(b"Pages".to_vec()));
    pages_dict.set("Count", Object::Integer(page_count));
    pages_dict.set("Kids", Object::Array(kids));
    target.set_object(pages_root_id, Object::Dictionary(pages_dict));

    let mut catalog = Dictionary::new();
    catalog.set("Type", Object::Name(b"Catalog".to_vec()));
    catalog.set("Pages", Object::Reference(pages_root_id));

    if !outlines.is_empty() {
        let outlines_id = write_outlines_tree(&mut target, outlines)?;
        catalog.set("Outlines", Object::Reference(outlines_id));
    }

    let catalog_id = target
        .try_add_object(Object::Dictionary(catalog))
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;
    target.trailer.set("Root", Object::Reference(catalog_id));

    let mut out = Vec::new();
    target
        .save_to(&mut out)
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;
    Ok(out)
}

fn write_outlines_tree(
    target: &mut Document,
    outlines: &[ExtractedOutline],
) -> Result<ObjectId, UtilsError> {
    let root_id = target
        .try_new_object_id()
        .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;

    let (first_id, last_id, total_count) = write_outline_level(target, root_id, outlines)?;
    let mut root_dict = Dictionary::new();
    root_dict.set("Type", Object::Name(b"Outlines".to_vec()));
    if let Some(first) = first_id {
        root_dict.set("First", Object::Reference(first));
    }
    if let Some(last) = last_id {
        root_dict.set("Last", Object::Reference(last));
    }
    root_dict.set("Count", Object::Integer(total_count));
    target.set_object(root_id, Object::Dictionary(root_dict));
    Ok(root_id)
}

fn write_outline_level(
    target: &mut Document,
    parent_id: ObjectId,
    nodes: &[ExtractedOutline],
) -> Result<(Option<ObjectId>, Option<ObjectId>, i64), UtilsError> {
    if nodes.is_empty() {
        return Ok((None, None, 0));
    }

    let mut node_ids = Vec::with_capacity(nodes.len());
    for _ in nodes {
        let id = target
            .try_new_object_id()
            .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;
        node_ids.push(id);
    }

    let mut total_count = 0_i64;
    for (idx, node) in nodes.iter().enumerate() {
        let item_id = node_ids[idx];

        let mut action_dict = Dictionary::new();
        action_dict.set("S", Object::Name(b"GoTo".to_vec()));
        action_dict.set("D", Object::Array(node.dest_array.clone()));
        let action_id = target
            .try_add_object(Object::Dictionary(action_dict))
            .map_err(|err| UtilsError::PdfWrite(err.to_string()))?;

        let mut item_dict = Dictionary::new();
        item_dict.set("Title", node.title.clone());
        item_dict.set("Parent", Object::Reference(parent_id));
        item_dict.set("A", Object::Reference(action_id));

        if idx > 0 {
            item_dict.set("Prev", Object::Reference(node_ids[idx - 1]));
        }
        if idx + 1 < node_ids.len() {
            item_dict.set("Next", Object::Reference(node_ids[idx + 1]));
        }

        total_count = total_count.saturating_add(1);
        if !node.children.is_empty() {
            let (c_first, c_last, c_count) = write_outline_level(target, item_id, &node.children)?;
            if let Some(first) = c_first {
                item_dict.set("First", Object::Reference(first));
            }
            if let Some(last) = c_last {
                item_dict.set("Last", Object::Reference(last));
            }
            item_dict.set("Count", Object::Integer(c_count));
            total_count = total_count.saturating_add(c_count);
        }

        target.set_object(item_id, Object::Dictionary(item_dict));
    }

    let first = node_ids.first().copied();
    let last = node_ids.last().copied();
    Ok((first, last, total_count))
}

#[cfg(test)]
mod tests {
    use lopdf::content::{Content, Operation};
    use lopdf::{dictionary, Bookmark};

    use super::*;

    #[derive(Clone, Copy)]
    struct SamplePdfFeatures {
        annots: bool,
        outlines: bool,
    }

    fn build_sample_pdf(labels: &[&str], features: SamplePdfFeatures) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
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

        let mut page_ids = Vec::with_capacity(labels.len());
        for (idx, label) in labels.iter().enumerate() {
            let content = Content {
                operations: vec![
                    Operation::new("BT", vec![]),
                    Operation::new("Tf", vec!["F1".into(), 14.0.into()]),
                    Operation::new("Td", vec![72.0.into(), 720.0.into()]),
                    Operation::new("Tj", vec![Object::string_literal(*label)]),
                    Operation::new("ET", vec![]),
                ],
            };
            let encoded = content.encode().unwrap_or_default();
            let content_id = doc.add_object(Stream::new(dictionary! {}, encoded));

            let mut page_dict = dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
                "Contents" => content_id,
                "Resources" => resources_id,
            };
            if features.annots {
                let annot_id = doc.add_object(dictionary! {
                    "Type" => "Annot",
                    "Subtype" => "Text",
                    "Rect" => vec![100.into(), 100.into(), 140.into(), 140.into()],
                    "Contents" => Object::string_literal(format!("Note-{idx}")),
                });
                page_dict.set("Annots", vec![Object::Reference(annot_id)]);
            }
            page_ids.push(doc.add_object(page_dict));
        }

        let kids: Vec<Object> = page_ids.iter().copied().map(Object::Reference).collect();
        doc.set_object(
            pages_id,
            dictionary! {
                "Type" => "Pages",
                "Count" => i64::try_from(page_ids.len()).unwrap_or(0),
                "Kids" => kids,
            },
        );

        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);

        if features.outlines {
            for (idx, label) in labels.iter().enumerate() {
                doc.add_bookmark(
                    Bookmark::new((*label).to_owned(), [0.0, 0.0, 0.0], 0, page_ids[idx]),
                    None,
                );
            }
            if let Some(outline_id) = doc.build_outline() {
                if let Ok(cat) = doc.get_dictionary_mut(catalog_id) {
                    cat.set("Outlines", outline_id);
                }
            }
        }

        let mut out = Vec::new();
        let _ = doc.save_to(&mut out);
        out
    }

    #[test]
    fn merge_pdfs_preserves_order_annots_resources_and_outlines() {
        let pdf_a = build_sample_pdf(
            &["A0", "A1"],
            SamplePdfFeatures {
                annots: true,
                outlines: true,
            },
        );
        let pdf_b = build_sample_pdf(
            &["B0", "B1"],
            SamplePdfFeatures {
                annots: false,
                outlines: true,
            },
        );

        let merged = merge_pdfs(&[
            MergeSource {
                pdf_bytes: pdf_a,
                pages: Some(vec![1, 0]),
            },
            MergeSource {
                pdf_bytes: pdf_b,
                pages: None,
            },
        ])
        .expect("merge succeeds");

        let doc = Document::load_mem(&merged).expect("merged PDF loads");
        let pages: Vec<ObjectId> = doc.page_iter().collect();
        assert_eq!(pages.len(), 4);

        for page_id in &pages[..2] {
            let annots = doc.get_page_annotations(*page_id).expect("annots");
            assert_eq!(annots.len(), 1);
            let fonts = doc.get_page_fonts(*page_id).expect("fonts");
            assert!(fonts.contains_key(b"F1".as_slice()));
        }

        let catalog = doc.catalog().expect("catalog");
        let outlines_dict = doc
            .get_dict_in_dict(catalog, b"Outlines")
            .expect("outlines");
        let count = outlines_dict
            .get(b"Count")
            .and_then(Object::as_i64)
            .expect("count");
        assert_eq!(count, 4);

        let page_set: HashSet<ObjectId> = pages.iter().copied().collect();
        let mut cur = outlines_dict
            .get(b"First")
            .and_then(Object::as_reference)
            .ok();
        let mut seen_titles = Vec::new();
        while let Some(item_id) = cur {
            let item = doc.get_dictionary(item_id).expect("outline item");
            let title = item
                .get(b"Title")
                .and_then(Object::as_str)
                .map(|s| String::from_utf8_lossy(s).into_owned())
                .expect("title");
            seen_titles.push(title);
            let action = doc.get_dict_in_dict(item, b"A").expect("action");
            let dest = action.get(b"D").and_then(Object::as_array).expect("dest");
            let target_page_id = dest
                .first()
                .expect("target page")
                .as_reference()
                .expect("page ref");
            assert!(page_set.contains(&target_page_id));
            cur = item.get(b"Next").and_then(Object::as_reference).ok();
        }
        assert_eq!(seen_titles, vec!["A0", "A1", "B0", "B1"]);
    }

    #[test]
    fn reorder_rotate_delete_and_split_ranges_work() {
        let pdf = build_sample_pdf(
            &["P0", "P1", "P2", "P3"],
            SamplePdfFeatures {
                annots: true,
                outlines: false,
            },
        );
        let edited = reorder_split_delete_pages(
            &pdf,
            &[
                PageEditOp {
                    page_index: 2,
                    rotate_cw_deg: 90,
                },
                PageEditOp {
                    page_index: 0,
                    rotate_cw_deg: 270,
                },
            ],
        )
        .expect("reorder succeeds");

        let edited_doc = Document::load_mem(&edited).expect("edited PDF loads");
        let edited_pages: Vec<ObjectId> = edited_doc.page_iter().collect();
        assert_eq!(edited_pages.len(), 2);

        let rot0 = edited_doc
            .get_dictionary(edited_pages[0])
            .and_then(|d| d.get(b"Rotate"))
            .and_then(Object::as_i64)
            .unwrap_or(0);
        let rot1 = edited_doc
            .get_dictionary(edited_pages[1])
            .and_then(|d| d.get(b"Rotate"))
            .and_then(Object::as_i64)
            .unwrap_or(0);
        assert_eq!(rot0, 90);
        assert_eq!(rot1, 270);

        let splits = split_pdf_ranges(&pdf, &[(0, 1), (2, 3)]).expect("split succeeds");
        assert_eq!(splits.len(), 2);
        for part in &splits {
            let d = Document::load_mem(part).expect("split part loads");
            assert_eq!(d.page_iter().count(), 2);
        }

        assert!(matches!(
            split_pdf_ranges(&pdf, &[(3, 1)]),
            Err(UtilsError::InvalidRange { .. })
        ));
        assert!(matches!(
            reorder_split_delete_pages(
                &pdf,
                &[PageEditOp {
                    page_index: 99,
                    rotate_cw_deg: 0
                }]
            ),
            Err(UtilsError::InvalidPageIndex { .. })
        ));
    }

    #[test]
    fn enforces_max_merge_pdf_bytes_per_source_and_aggregate() {
        assert!(validate_merge_byte_lengths([MAX_MERGE_PDF_BYTES]).is_ok());
        assert!(validate_merge_byte_lengths([128 * 1024 * 1024, 128 * 1024 * 1024]).is_ok());
        assert!(matches!(
            validate_merge_byte_lengths([MAX_MERGE_PDF_BYTES + 1]),
            Err(UtilsError::PdfParse(_))
        ));
        assert!(matches!(
            validate_merge_byte_lengths([128 * 1024 * 1024, 128 * 1024 * 1024 + 1]),
            Err(UtilsError::PdfParse(_))
        ));
        assert!(matches!(
            validate_merge_byte_lengths([usize::MAX, 1]),
            Err(UtilsError::PdfParse(_))
        ));
    }
}
