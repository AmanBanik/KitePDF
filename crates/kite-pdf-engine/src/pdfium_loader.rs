#![deny(unsafe_op_in_unsafe_fn)]

//! Safe `PDFium` dynamic library discovery and binding initialization.
//!
//! Search order:
//! 1. Explicit override path (`PdfEngineConfig::pdfium_dir`)
//! 2. Runtime `KITEPDF_PDFIUM_DIR` environment variable, then compile-time `KITEPDF_PDFIUM_DIR`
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
    let runtime_dir = std::env::var_os("KITEPDF_PDFIUM_DIR")
        .filter(|val| !val.is_empty())
        .map(PathBuf::from);
    let exe_path = std::env::current_exe().ok();
    let cwd = std::env::current_dir().ok();

    collect_candidate_paths_with(
        override_path,
        runtime_dir.as_deref(),
        option_env!("KITEPDF_PDFIUM_DIR"),
        exe_path.as_deref(),
        cwd.as_deref(),
        option_env!("CARGO_MANIFEST_DIR"),
    )
}

fn collect_candidate_paths_with(
    override_path: Option<&Path>,
    runtime_pdfium_dir: Option<&Path>,
    compile_pdfium_dir: Option<&str>,
    exe_path: Option<&Path>,
    cwd: Option<&Path>,
    manifest_dir: Option<&str>,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();

    if let Some(override_dir) = override_path {
        push_dir_or_file_candidate(&mut candidates, override_dir);
    }

    if let Some(runtime_dir) = runtime_pdfium_dir {
        push_dir_or_file_candidate(&mut candidates, runtime_dir);
    }

    if let Some(compile_dir) = compile_pdfium_dir {
        if !compile_dir.is_empty() {
            push_dir_or_file_candidate(&mut candidates, Path::new(compile_dir));
        }
    }

    if let Some(exe) = exe_path {
        if let Some(exe_dir) = exe.parent() {
            push_unique(
                &mut candidates,
                Pdfium::pdfium_platform_library_name_at_path(exe_dir),
            );
            push_vendor_ancestors(&mut candidates, exe_dir);
        }
    }

    if let Some(cwd_dir) = cwd {
        push_vendor_ancestors(&mut candidates, cwd_dir);
    }

    if let Some(manifest) = manifest_dir {
        if !manifest.is_empty() {
            push_vendor_ancestors(&mut candidates, Path::new(manifest));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exe_dir_follows_override_and_pdfium_dir_without_short_circuiting() {
        let override_dir = Path::new("/nonexistent/override");
        let runtime_dir = Path::new("/nonexistent/runtime_pdfium");
        let compile_dir = "/nonexistent/build-host/vendor/pdfium/chromium-8179-linux-x64";
        let exe_path = Path::new("/opt/kitepdf/kitepdf");

        let candidates = collect_candidate_paths_with(
            Some(override_dir),
            Some(runtime_dir),
            Some(compile_dir),
            Some(exe_path),
            None,
            None,
        );

        let expected_override = Pdfium::pdfium_platform_library_name_at_path(override_dir);
        let expected_runtime = Pdfium::pdfium_platform_library_name_at_path(runtime_dir);
        let expected_compile = Pdfium::pdfium_platform_library_name_at_path(Path::new(compile_dir));
        let expected_exe = Pdfium::pdfium_platform_library_name_at_path(Path::new("/opt/kitepdf"));

        assert_eq!(
            candidates.get(..4),
            Some(
                [
                    expected_override,
                    expected_runtime,
                    expected_compile,
                    expected_exe.clone(),
                ]
                .as_slice()
            ),
            "expected override -> runtime KITEPDF_PDFIUM_DIR -> compile KITEPDF_PDFIUM_DIR -> exe_dir"
        );
        assert!(
            !expected_exe.is_file(),
            "synthetic bundle path should not exist in workspace"
        );
    }
}
