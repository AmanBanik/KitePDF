#![deny(unsafe_op_in_unsafe_fn)]

//! Safe `PDFium` dynamic library discovery and binding initialization.
//!
//! Search order:
//! 1. Explicit override path (`PdfEngineConfig::pdfium_dir`)
//! 2. Compile-time `KITEPDF_PDFIUM_DIR` emitted by `build.rs`
//! 3. Directory containing the current executable
//! 4. `<ancestor>/vendor/pdfium/chromium-8179-<os>-x64/`
//! 5. System library loader fallback

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use kite_core_types::EngineError;
use pdfium_render::prelude::{Pdfium, PdfiumError};
use tracing::{debug, warn};

static PDFIUM_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Loads or reattaches to the `PDFium` dynamic library using the deterministic search chain.
///
/// # Errors
/// Returns [`EngineError::PdfiumLoad`] if no compatible `PDFium` library could be found or
/// loaded across any search location, or if an internal initialization lock was poisoned.
pub(crate) fn load_pdfium(override_path: Option<&Path>) -> Result<Pdfium, EngineError> {
    let _guard = PDFIUM_INIT_LOCK
        .lock()
        .map_err(|_| EngineError::PdfiumLoad {
            reason: String::from("PDFium initialization mutex was poisoned"),
        })?;

    let mut errors = Vec::new();

    for candidate in collect_candidate_paths(override_path) {
        if !candidate.is_file() {
            continue;
        }
        debug!(path = %candidate.display(), "attempting to load PDFium library");
        match Pdfium::bind_to_library(&candidate) {
            Ok(bindings) => return Ok(Pdfium::new(bindings)),
            Err(PdfiumError::PdfiumLibraryBindingsAlreadyInitialized) => {
                return Ok(reattach_existing_bindings());
            }
            Err(err) => {
                let msg = format!("{}: {err}", candidate.display());
                warn!(error = %msg, "PDFium candidate failed to load");
                errors.push(msg);
            }
        }
    }

    debug!("attempting system library fallback for PDFium");
    match Pdfium::bind_to_system_library() {
        Ok(bindings) => Ok(Pdfium::new(bindings)),
        Err(PdfiumError::PdfiumLibraryBindingsAlreadyInitialized) => {
            Ok(reattach_existing_bindings())
        }
        Err(err) => {
            errors.push(format!("system library fallback: {err}"));
            Err(EngineError::PdfiumLoad {
                reason: if errors.is_empty() {
                    String::from("no PDFium dynamic library found in search paths")
                } else {
                    errors.join("; ")
                },
            })
        }
    }
}

fn reattach_existing_bindings() -> Pdfium {
    // `Pdfium::default()` handles `PdfiumLibraryBindingsAlreadyInitialized` internally
    // by incrementing `pdfium-render`'s ref-count and calling `FPDF_InitLibrary()` if needed.
    Pdfium::default()
}

pub(crate) fn collect_candidate_paths(override_path: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();

    if let Some(override_dir) = override_path {
        push_dir_or_file_candidate(&mut candidates, override_dir);
    }

    if let Some(compile_dir) = option_env!("KITEPDF_PDFIUM_DIR") {
        if !compile_dir.is_empty() {
            push_dir_or_file_candidate(&mut candidates, Path::new(compile_dir));
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            push_unique(
                &mut candidates,
                Pdfium::pdfium_platform_library_name_at_path(exe_dir),
            );
            push_vendor_ancestors(&mut candidates, exe_dir);
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        push_vendor_ancestors(&mut candidates, &cwd);
    }

    if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        if !manifest_dir.is_empty() {
            push_vendor_ancestors(&mut candidates, Path::new(manifest_dir));
        }
    }

    candidates
}

fn push_dir_or_file_candidate(candidates: &mut Vec<PathBuf>, path: &Path) {
    if path.is_file() {
        push_unique(candidates, path.to_path_buf());
    } else {
        push_unique(
            candidates,
            Pdfium::pdfium_platform_library_name_at_path(path),
        );
    }
}

fn push_vendor_ancestors(candidates: &mut Vec<PathBuf>, start: &Path) {
    let os_slug = if cfg!(target_os = "windows") {
        "windows"
    } else {
        "linux"
    };
    let rel_vendor = Path::new("vendor")
        .join("pdfium")
        .join(format!("chromium-8179-{os_slug}-x64"));

    for ancestor in start.ancestors().take(6) {
        let vendor_dir = ancestor.join(&rel_vendor);
        push_unique(
            candidates,
            Pdfium::pdfium_platform_library_name_at_path(&vendor_dir),
        );
    }
}

fn push_unique(candidates: &mut Vec<PathBuf>, path: PathBuf) {
    if !candidates.contains(&path) {
        candidates.push(path);
    }
}
