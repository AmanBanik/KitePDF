#![forbid(unsafe_code)]

//! Offline document toolkit for `KitePDF`.
//!
//! Provides pure-Rust document utilities:
//! - [`merge_split`]: merging PDFs with outline remapping, page reordering/deletion/rotation, and range splitting.
//! - [`images_to_pdf`]: converting `PNG`, `JPEG`, and `WebP` images into PDF pages.
//! - [`page_export`]: single-page bounded-memory tiled rendering and export to `PNG`, `WebP`, or `JPEG`.
//! - [`pptx`]: exporting PDF documents to ECMA-376 `.pptx` presentations in lossless visual or editable block modes.

use kite_core_types::PageIndex;

pub mod images_to_pdf;
pub mod merge_split;
pub mod page_export;
pub mod pptx;

pub use images_to_pdf::{images_to_pdf, ImageInput, ImagesToPdfOptions, PageSizePreset};
pub use merge_split::{
    merge_pdfs, reorder_split_delete_pages, split_pdf_ranges, MergeSource, PageEditOp,
};
pub use page_export::{
    export_pages_as_images, render_page_at_dpi_rgba, ExportImageFormat, ExportPagesOptions,
};
pub use pptx::{export_pdf_to_pptx, PptxExportMode};

/// Typed errors returned by `kite-utils` offline document operations.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum UtilsError {
    /// Required input slice or buffer was empty.
    #[error("empty input: {0}")]
    EmptyInput(&'static str),

    /// A zero-based page index exceeded the document's page count.
    #[error("page index {page_index} out of bounds (total pages: {page_count})")]
    InvalidPageIndex {
        /// Requested zero-based page index.
        page_index: PageIndex,
        /// Total number of pages in the source document.
        page_count: u32,
    },

    /// An inclusive page range was inverted or exceeded the document's page count.
    #[error("invalid page range {start_page}..={end_page} (total pages: {page_count})")]
    InvalidRange {
        /// Inclusive start page index.
        start_page: PageIndex,
        /// Inclusive end page index.
        end_page: PageIndex,
        /// Total number of pages in the source document.
        page_count: u32,
    },

    /// Requested export DPI fell outside the supported `72..=600` range.
    #[error("unsupported export DPI {0} (supported range: 72..=600)")]
    UnsupportedDpi(u16),

    /// Failed to parse or inspect an input PDF document.
    #[error("PDF parse error: {0}")]
    PdfParse(String),

    /// Failed to construct or serialize an output PDF document.
    #[error("PDF write error: {0}")]
    PdfWrite(String),

    /// Failed to decode an input raster image.
    #[error("image decode error: {0}")]
    ImageDecode(String),

    /// Failed to encode an output raster image.
    #[error("image encode error: {0}")]
    ImageEncode(String),

    /// Failed to build or finalize a `.pptx` ZIP archive.
    #[error("archive write error: {0}")]
    ArchiveWrite(String),

    /// Propagated error from `KitePDF`'s core PDF rendering engine.
    #[error("PDF engine error: {0}")]
    Engine(#[from] kite_core_types::EngineError),

    /// Underlying filesystem or stream I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
