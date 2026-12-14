#![deny(unsafe_op_in_unsafe_fn)]

//! Safe `PDFium` dynamic library discovery and binding initialization.
//!
//! Search order:
//! 1. Explicit override path (`PdfEngineConfig::pdfium_dir`)
//! 2. Runtime `KITEPDF_PDFIUM_DIR` environment variable, then compile-time `KITEPDF_PDFIUM_DIR`
//! 3. Directory containing the current executable
//! 4. `<ancestor>/vendor/pdfium/chromium-8179-<os>-x64/` (debug/test builds only)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeScope {
    #[cfg_attr(
        all(not(test), debug_assertions),
        expect(
            dead_code,
            reason = "Release variant is constructed in release builds and unit tests"
        )
    )]
    Release,
    #[cfg_attr(
        all(not(test), not(debug_assertions)),
        expect(
            dead_code,
            reason = "DevAndTest variant is constructed in debug and test builds"
        )
    )]
    DevAndTest,
}

pub(crate) fn collect_candidate_paths(override_path: Option<&Path>) -> Vec<PathBuf> {
    let runtime_dir = std::env::var_os("KITEPDF_PDFIUM_DIR")
        .filter(|val| !val.is_empty())
        .map(PathBuf::from);
    let exe_path = std::env::current_exe().ok();

    #[cfg(any(test, debug_assertions))]
    let (scope, cwd, manifest_dir) = (
        ProbeScope::DevAndTest,
        std::env::current_dir().ok(),
        option_env!("CARGO_MANIFEST_DIR"),
    );

    #[cfg(not(any(test, debug_assertions)))]
    let (scope, cwd, manifest_dir): (ProbeScope, Option<PathBuf>, Option<&str>) =
        (ProbeScope::Release, None, None);

    collect_candidate_paths_with(
        override_path,
        runtime_dir.as_deref(),
        option_env!("KITEPDF_PDFIUM_DIR"),
        exe_path.as_deref(),
        cwd.as_deref(),
        manifest_dir,
        scope,
    )
}

fn collect_candidate_paths_with(
    override_path: Option<&Path>,
    runtime_pdfium_dir: Option<&Path>,
    compile_pdfium_dir: Option<&str>,
    exe_path: Option<&Path>,
    cwd: Option<&Path>,
    manifest_dir: Option<&str>,
    scope: ProbeScope,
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
            push_unique(
                &mut candidates,
                Pdfium::pdfium_platform_library_name_at_path(&exe_dir.join("lib")),
            );
            if let Some(prefix_dir) = exe_dir.parent() {
                push_unique(
                    &mut candidates,
                    Pdfium::pdfium_platform_library_name_at_path(&prefix_dir.join("lib")),
                );
                push_unique(
                    &mut candidates,
                    Pdfium::pdfium_platform_library_name_at_path(
                        &prefix_dir.join("lib").join("kitepdf"),
                    ),
                );
            }
            match scope {
                ProbeScope::Release => {}
                ProbeScope::DevAndTest => push_vendor_ancestors(&mut candidates, exe_dir),
            }
        }
    }

    match scope {
        ProbeScope::Release => {}
        ProbeScope::DevAndTest => {
            if let Some(cwd_dir) = cwd {
                push_vendor_ancestors(&mut candidates, cwd_dir);
            }

            if let Some(manifest) = manifest_dir {
                if !manifest.is_empty() {
                    push_vendor_ancestors(&mut candidates, Path::new(manifest));
                }
            }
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
    fn release_scope_excludes_cwd_manifest_and_vendor_ancestors() {
        let override_dir = Path::new("/nonexistent/override");
        let runtime_dir = Path::new("/nonexistent/runtime_pdfium");
        let compile_dir = "/nonexistent/build-host/vendor/pdfium/chromium-8179-linux-x64";
        let exe_path = Path::new("/opt/kitepdf/kitepdf");
        let cwd_dir = Path::new("/tmp/untrusted_cwd");
        let manifest_dir = "/home/builder/KitePDF/crates/kite-pdf-engine";

        let candidates = collect_candidate_paths_with(
            Some(override_dir),
            Some(runtime_dir),
            Some(compile_dir),
            Some(exe_path),
            Some(cwd_dir),
            Some(manifest_dir),
            ProbeScope::Release,
        );

        let expected_override = Pdfium::pdfium_platform_library_name_at_path(override_dir);
        let expected_runtime = Pdfium::pdfium_platform_library_name_at_path(runtime_dir);
        let expected_compile = Pdfium::pdfium_platform_library_name_at_path(Path::new(compile_dir));
        let expected_exe = Pdfium::pdfium_platform_library_name_at_path(Path::new("/opt/kitepdf"));
        let expected_exe_lib =
            Pdfium::pdfium_platform_library_name_at_path(Path::new("/opt/kitepdf/lib"));
        let expected_prefix_lib =
            Pdfium::pdfium_platform_library_name_at_path(Path::new("/opt/lib"));
        let expected_pkg_lib =
            Pdfium::pdfium_platform_library_name_at_path(Path::new("/opt/lib/kitepdf"));

        assert_eq!(
            candidates,
            vec![
                expected_override,
                expected_runtime,
                expected_compile,
                expected_exe.clone(),
                expected_exe_lib,
                expected_prefix_lib,
                expected_pkg_lib,
            ],
            "release probing must include override -> env KITEPDF_PDFIUM_DIR -> compile KITEPDF_PDFIUM_DIR -> packaged exe/lib dirs"
        );
        assert!(
            !candidates
                .iter()
                .any(|p| p.starts_with(cwd_dir) || p.starts_with(manifest_dir)),
            "release probing must never include CWD or manifest dir paths"
        );
        assert!(
            !expected_exe.is_file(),
            "synthetic bundle path should not exist in workspace"
        );
    }

    #[test]
    fn dev_and_test_scope_includes_workspace_vendor_fallbacks() {
        let exe_path = Path::new("/workspace/target/debug/kitepdf");
        let cwd_dir = Path::new("/workspace/sub/dir");
        let manifest_dir = "/workspace/crates/kite-pdf-engine";

        let candidates = collect_candidate_paths_with(
            None,
            None,
            None,
            Some(exe_path),
            Some(cwd_dir),
            Some(manifest_dir),
            ProbeScope::DevAndTest,
        );

        let os_slug = if cfg!(target_os = "windows") {
            "windows"
        } else {
            "linux"
        };
        let vendor_rel = Path::new("vendor")
            .join("pdfium")
            .join(format!("chromium-8179-{os_slug}-x64"));

        let expected_exe_dir =
            Pdfium::pdfium_platform_library_name_at_path(Path::new("/workspace/target/debug"));
        let expected_workspace_vendor = Pdfium::pdfium_platform_library_name_at_path(
            &Path::new("/workspace").join(&vendor_rel),
        );
        let expected_cwd_vendor =
            Pdfium::pdfium_platform_library_name_at_path(&cwd_dir.join(&vendor_rel));
        let expected_manifest_vendor = Pdfium::pdfium_platform_library_name_at_path(
            &Path::new(manifest_dir).join(&vendor_rel),
        );

        assert_eq!(
            candidates.first(),
            Some(&expected_exe_dir),
            "exe_dir must precede vendor ancestor fallbacks"
        );
        assert!(
            candidates.contains(&expected_workspace_vendor),
            "dev/test scope must probe workspace vendor ancestors"
        );
        assert!(
            candidates.contains(&expected_cwd_vendor),
            "dev/test scope must include CWD vendor fallback"
        );
        assert!(
            candidates.contains(&expected_manifest_vendor),
            "dev/test scope must include manifest vendor fallback"
        );
    }
}
