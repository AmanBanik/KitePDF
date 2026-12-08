//! Native OS file dialogs for opening and saving PDF documents via `rfd`.

use std::path::PathBuf;

use rfd::FileDialog;

/// Fallback filename suggested when `default_name` is empty or whitespace.
const FALLBACK_SAVE_NAME: &str = "document.pdf";

/// Opens a native multi-file picker filtered to PDF documents (`*.pdf`).
///
/// Returns an empty vector if the user cancels the dialog.
pub fn pick_open_pdfs() -> Vec<PathBuf> {
    FileDialog::new()
        .set_title("Open PDF Document(s)")
        .add_filter("PDF Documents", &["pdf"])
        .pick_files()
        .unwrap_or_default()
}

/// Opens a native save-file dialog pre-populated with `default_name` and filtered to `*.pdf`.
///
/// Returns `None` if the user cancels the dialog.
pub fn pick_save_pdf(default_name: &str) -> Option<PathBuf> {
    let file_name = normalize_default_pdf_name(default_name);
    FileDialog::new()
        .set_title("Save PDF Document")
        .add_filter("PDF Document", &["pdf"])
        .set_file_name(file_name)
        .save_file()
}

fn normalize_default_pdf_name(default_name: &str) -> String {
    let trimmed = default_name.trim();
    if trimmed.is_empty() {
        return FALLBACK_SAVE_NAME.to_owned();
    }
    let has_pdf_ext = std::path::Path::new(trimmed)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"));
    if has_pdf_ext {
        trimmed.to_owned()
    } else {
        format!("{trimmed}.pdf")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_default_save_filename() {
        assert_eq!(normalize_default_pdf_name("notes.pdf"), "notes.pdf");
        assert_eq!(normalize_default_pdf_name("notes.PDF"), "notes.PDF");
        assert_eq!(normalize_default_pdf_name("lecture_01"), "lecture_01.pdf");
        assert_eq!(normalize_default_pdf_name("   "), FALLBACK_SAVE_NAME);
    }
}
