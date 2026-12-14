//! Build script compiling `ui/main_window.slint`, setting Linux `$ORIGIN` rpath,
//! and staging the target `PDFium` shared library beside Cargo's binary output.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=ui");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=KITEPDF_PDFIUM_DIR");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!(
            "cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN:$ORIGIN/../lib:$ORIGIN/../lib/kitepdf"
        );
    }

    stage_pdfium_library(&target_os);

    if let Err(err) = slint_build::compile("ui/main_window.slint") {
        println!("cargo:error=slint-build failed: {err}");
        std::process::exit(1);
    }
}

fn pdfium_target_info(target_os: &str) -> Option<(&'static str, &'static str)> {
    match target_os {
        "linux" => Some(("linux", "libpdfium.so")),
        "windows" => Some(("windows", "pdfium.dll")),
        _ => None,
    }
}

fn resolve_pdfium_source(os_slug: &str, lib_filename: &str) -> Option<PathBuf> {
    if let Some(override_dir) = env::var_os("KITEPDF_PDFIUM_DIR").filter(|val| !val.is_empty()) {
        let p = PathBuf::from(override_dir);
        return Some(if p.is_file() { p } else { p.join(lib_filename) });
    }

    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR")?);
    Some(
        manifest_dir
            .join("..")
            .join("..")
            .join("vendor")
            .join("pdfium")
            .join(format!("chromium-8179-{os_slug}-x64"))
            .join(lib_filename),
    )
}

fn resolve_target_profile_dir(out_dir: &Path) -> Option<PathBuf> {
    if out_dir.file_name() != Some(OsStr::new("out")) {
        return None;
    }
    for ancestor in out_dir.ancestors().skip(1).take(4) {
        if ancestor.file_name() == Some(OsStr::new("build")) {
            return ancestor.parent().map(Path::to_path_buf);
        }
    }
    None
}

fn stage_pdfium_library(target_os: &str) {
    let Some((os_slug, lib_filename)) = pdfium_target_info(target_os) else {
        return;
    };
    let Some(src_lib) = resolve_pdfium_source(os_slug, lib_filename) else {
        return;
    };
    if !src_lib.is_file() {
        return;
    }

    println!("cargo:rerun-if-changed={}", src_lib.display());

    let Some(out_dir) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        return;
    };
    let Some(profile_dir) = resolve_target_profile_dir(&out_dir) else {
        return;
    };
    if !profile_dir.is_dir() {
        return;
    }

    let dest_lib = profile_dir.join(lib_filename);
    let src_len = fs::metadata(&src_lib).ok().map(|m| m.len());
    let dest_len = fs::metadata(&dest_lib).ok().map(|m| m.len());
    if src_len.is_some() && src_len != dest_len {
        if let Err(err) = fs::copy(&src_lib, &dest_lib) {
            println!(
                "cargo:warning=failed staging PDFium '{}' to '{}': {err}",
                src_lib.display(),
                dest_lib.display()
            );
        }
    }
}
