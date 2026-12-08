//! OS print-spool bridge for PDF documents on Linux (`lp`/`lpr`) and Windows.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

/// Monotonic counter ensuring unique temporary PDF names across concurrent print calls.
static TEMP_PRINT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Errors returned when validating or spooling a [`PrintRequest`].
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum PrintError {
    /// Neither a filesystem path nor an in-memory PDF buffer was provided.
    #[error("no document path or PDF byte buffer provided for printing")]
    NoDocumentSource,

    /// Requested copy count was zero.
    #[error("print copy count must be at least 1")]
    InvalidCopies,

    /// Requested 1-based inclusive page range was zero or inverted.
    #[error("invalid 1-based page range {start}..={end}")]
    InvalidPageRange {
        /// First requested 1-based page number.
        start: u32,
        /// Last requested 1-based page number.
        end: u32,
    },

    /// OS print spooler rejected the job or was unavailable.
    #[error("print spooler failed: {0}")]
    SpoolFailed(String),

    /// Underlying filesystem or process I/O error.
    #[error("print I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Parameters describing a PDF print job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrintRequest {
    /// Backing PDF file path on disk, if available.
    pub path: Option<PathBuf>,
    /// In-memory PDF bytes (used when no disk path is available).
    pub bytes: Option<Vec<u8>>,
    /// Optional 1-based inclusive page range `(start, end)`.
    pub page_range: Option<(u32, u32)>,
    /// Number of copies to print (must be `>= 1`).
    pub copies: u16,
    /// Whether to scale pages to fit the target paper margins.
    pub scale_to_fit: bool,
    /// Whether flattened annotations should be included when printing.
    pub include_annotations: bool,
}

/// Validates a [`PrintRequest`] before invoking any OS print spooler.
///
/// # Errors
/// Returns:
/// - [`PrintError::NoDocumentSource`] if both `path` and non-empty `bytes` are absent.
/// - [`PrintError::InvalidCopies`] if `copies == 0`.
/// - [`PrintError::InvalidPageRange`] if `page_range` has `start == 0`, `end == 0`, or `start > end`.
pub fn validate_print_request(req: &PrintRequest) -> Result<(), PrintError> {
    let has_bytes = req.bytes.as_ref().is_some_and(|b| !b.is_empty());
    if req.path.is_none() && !has_bytes {
        return Err(PrintError::NoDocumentSource);
    }
    if req.copies == 0 {
        return Err(PrintError::InvalidCopies);
    }
    if let Some((start, end)) = req.page_range {
        if start == 0 || end == 0 || start > end {
            return Err(PrintError::InvalidPageRange { start, end });
        }
    }
    Ok(())
}

/// Builds CUPS `lp` CLI arguments for a validated [`PrintRequest`] and `target_path`.
///
/// Uses `-n <copies>`, `-P <start>-<end>` when `page_range` is set, `-o fit-to-page` when
/// `scale_to_fit` is enabled, and appends `target_path`.
///
/// # Errors
/// Returns any validation error from [`validate_print_request`].
pub fn build_linux_lp_args(
    req: &PrintRequest,
    target_path: &Path,
) -> Result<Vec<String>, PrintError> {
    validate_print_request(req)?;

    let mut args = vec!["-n".to_owned(), req.copies.to_string()];
    if let Some((start, end)) = req.page_range {
        args.push("-P".to_owned());
        args.push(format!("{start}-{end}"));
    }
    if req.scale_to_fit {
        args.push("-o".to_owned());
        args.push("fit-to-page".to_owned());
    }
    args.push(target_path.to_string_lossy().into_owned());
    Ok(args)
}

/// Validates and dispatches `req` to the host operating system's print spooler.
///
/// Writes a temporary PDF file when `bytes` is provided without `path` and cleans it up
/// once the print command returns.
///
/// # Errors
/// Returns validation errors from [`validate_print_request`], [`PrintError::Io`] if writing
/// a temporary PDF fails, or [`PrintError::SpoolFailed`] if the OS print spooler fails.
pub fn print_document(req: &PrintRequest) -> Result<(), PrintError> {
    validate_print_request(req)?;

    let mut _temp_guard: Option<TempPrintFile> = None;
    let target_path: PathBuf = if let Some(ref path) = req.path {
        path.clone()
    } else if let Some(ref bytes) = req.bytes {
        let temp = TempPrintFile::create(bytes)?;
        let path = temp.path().to_path_buf();
        _temp_guard = Some(temp);
        path
    } else {
        return Err(PrintError::NoDocumentSource);
    };

    spool_to_os(req, &target_path)
}

struct TempPrintFile(PathBuf);

impl TempPrintFile {
    fn create(bytes: &[u8]) -> io::Result<Self> {
        let seq = TEMP_PRINT_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("kitepdf_print_{pid}_{seq}.pdf"));
        fs::write(&path, bytes)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempPrintFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(not(target_os = "windows"))]
fn spool_to_os(req: &PrintRequest, target_path: &Path) -> Result<(), PrintError> {
    use std::process::Command;

    let lp_args = build_linux_lp_args(req, target_path)?;
    match Command::new("lp").args(&lp_args).output() {
        Ok(output) if output.status.success() => return Ok(()),
        Ok(output) => {
            let lp_err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            let lpr_args = build_linux_lpr_args(req, target_path);
            if let Ok(lpr_out) = Command::new("lpr").args(&lpr_args).output() {
                if lpr_out.status.success() {
                    return Ok(());
                }
                let lpr_err_msg = String::from_utf8_lossy(&lpr_out.stderr).trim().to_owned();
                return Err(PrintError::SpoolFailed(format!(
                    "lp failed ({lp_err}); lpr failed ({lpr_err_msg})"
                )));
            }
            return Err(PrintError::SpoolFailed(format!("lp failed: {lp_err}")));
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(PrintError::Io(err)),
    }

    let lpr_args = build_linux_lpr_args(req, target_path);
    match Command::new("lpr").args(&lpr_args).output() {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => {
            let lpr_err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            Err(PrintError::SpoolFailed(format!("lpr failed: {lpr_err}")))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Err(PrintError::SpoolFailed(
            "neither `lp` nor `lpr` print spooler was found on PATH".to_owned(),
        )),
        Err(err) => Err(PrintError::Io(err)),
    }
}

#[cfg(not(target_os = "windows"))]
fn build_linux_lpr_args(req: &PrintRequest, target_path: &Path) -> Vec<String> {
    let mut args = vec!["-#".to_owned(), req.copies.to_string()];
    if req.scale_to_fit {
        args.push("-o".to_owned());
        args.push("fit-to-page".to_owned());
    }
    args.push(target_path.to_string_lossy().into_owned());
    args
}

#[cfg(target_os = "windows")]
fn spool_to_os(_req: &PrintRequest, target_path: &Path) -> Result<(), PrintError> {
    use std::process::Command;

    let escaped = target_path.to_string_lossy().replace('\'', "''");
    let script = format!("Start-Process -FilePath '{escaped}' -Verb Print -Wait");

    match Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .output()
    {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            Err(PrintError::SpoolFailed(format!(
                "Windows print verb failed: {stderr}"
            )))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let path_str = target_path.to_string_lossy().into_owned();
            let cmd_out = Command::new("cmd")
                .args(["/C", "start", "", "/MIN", &path_str])
                .output()?;
            if cmd_out.status.success() {
                Ok(())
            } else {
                let stderr = String::from_utf8_lossy(&cmd_out.stderr).trim().to_owned();
                Err(PrintError::SpoolFailed(format!(
                    "Windows cmd print fallback failed: {stderr}"
                )))
            }
        }
        Err(err) => Err(PrintError::Io(err)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_request() -> PrintRequest {
        PrintRequest {
            path: Some(PathBuf::from("/tmp/sample.pdf")),
            bytes: None,
            page_range: Some((2, 5)),
            copies: 3,
            scale_to_fit: true,
            include_annotations: true,
        }
    }

    #[test]
    fn validates_request_invariants() {
        assert!(validate_print_request(&valid_request()).is_ok());

        let mut no_source = valid_request();
        no_source.path = None;
        no_source.bytes = Some(Vec::new());
        assert!(matches!(
            validate_print_request(&no_source),
            Err(PrintError::NoDocumentSource)
        ));

        let mut zero_copies = valid_request();
        zero_copies.copies = 0;
        assert!(matches!(
            validate_print_request(&zero_copies),
            Err(PrintError::InvalidCopies)
        ));

        let mut bad_range = valid_request();
        bad_range.page_range = Some((5, 2));
        assert!(matches!(
            validate_print_request(&bad_range),
            Err(PrintError::InvalidPageRange { start: 5, end: 2 })
        ));

        let mut zero_page = valid_request();
        zero_page.page_range = Some((0, 3));
        assert!(matches!(
            validate_print_request(&zero_page),
            Err(PrintError::InvalidPageRange { start: 0, end: 3 })
        ));
    }

    #[test]
    fn builds_linux_lp_arguments() {
        let req = valid_request();
        let args = build_linux_lp_args(&req, Path::new("/tmp/doc.pdf")).expect("valid args");
        assert_eq!(
            args,
            vec!["-n", "3", "-P", "2-5", "-o", "fit-to-page", "/tmp/doc.pdf",]
        );

        let minimal = PrintRequest {
            path: None,
            bytes: Some(vec![b'%', b'P', b'D', b'F']),
            page_range: None,
            copies: 1,
            scale_to_fit: false,
            include_annotations: false,
        };
        let min_args =
            build_linux_lp_args(&minimal, Path::new("/tmp/bytes.pdf")).expect("minimal args");
        assert_eq!(min_args, vec!["-n", "1", "/tmp/bytes.pdf"]);
    }
}
