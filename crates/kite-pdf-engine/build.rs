//! Build script for `kite-pdf-engine`.
//!
//! Fetches and SHA-256 verifies prebuilt BSD-3-Clause `PDFium` binaries from
//! `bblanchon/pdfium-binaries` (`chromium/8179`) for `linux-x64` and `win-x64`.

use std::env;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufReader, Read};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};

use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use tar::Archive;

const PDFIUM_MARKER_FILENAME: &str = ".sha256-verified";

struct PdfiumTargetSpec {
    os_slug: &'static str,
    url: &'static str,
    sha256_hex: &'static str,
    archive_member: &'static str,
    lib_filename: &'static str,
}

const LINUX_X64_SPEC: PdfiumTargetSpec = PdfiumTargetSpec {
    os_slug: "linux",
    url: "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8179/pdfium-linux-x64.tgz",
    sha256_hex: "b4766a6bf2856efbcc6c3cc7d6ae9022bdc6bb36ddc1acdd92d1f1873f773f4b",
    archive_member: "lib/libpdfium.so",
    lib_filename: "libpdfium.so",
};

const WINDOWS_X64_SPEC: PdfiumTargetSpec = PdfiumTargetSpec {
    os_slug: "windows",
    url: "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8179/pdfium-win-x64.tgz",
    sha256_hex: "836a77c9053f624839c66010cddea7b675628a36b8831d2330178bb169d241b6",
    archive_member: "bin/pdfium.dll",
    lib_filename: "pdfium.dll",
};

fn main() -> ExitCode {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=KITEPDF_PDFIUM_DIR");
    println!("cargo:rerun-if-env-changed=KITEPDF_SKIP_PDFIUM_DOWNLOAD");

    match run() {
        Ok(pdfium_dir) => {
            println!(
                "cargo:rustc-env=KITEPDF_PDFIUM_DIR={}",
                pdfium_dir.display()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            println!("cargo:error=kite-pdf-engine build.rs failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<PathBuf, String> {
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH")
        .map_err(|e| format!("missing CARGO_CFG_TARGET_ARCH: {e}"))?;
    if target_arch != "x86_64" {
        return Err(format!(
            "unsupported target architecture '{target_arch}'; only x86_64 is supported"
        ));
    }

    let target_os =
        env::var("CARGO_CFG_TARGET_OS").map_err(|e| format!("missing CARGO_CFG_TARGET_OS: {e}"))?;
    let spec = match target_os.as_str() {
        "linux" => &LINUX_X64_SPEC,
        "windows" => &WINDOWS_X64_SPEC,
        other => {
            return Err(format!(
                "unsupported target OS '{other}'; only linux and windows are supported"
            ));
        }
    };

    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR")
            .ok_or_else(|| String::from("missing CARGO_MANIFEST_DIR"))?,
    );
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| {
            format!(
                "could not resolve workspace root from CARGO_MANIFEST_DIR ({})",
                manifest_dir.display()
            )
        })?;

    let cache_dir = match env::var_os("KITEPDF_PDFIUM_DIR").filter(|val| !val.is_empty()) {
        Some(override_dir) => PathBuf::from(override_dir),
        None => repo_root
            .join("vendor")
            .join("pdfium")
            .join(format!("chromium-8179-{}-x64", spec.os_slug)),
    };

    let skip_download = env::var("KITEPDF_SKIP_PDFIUM_DOWNLOAD")
        .is_ok_and(|val| val == "1" || val.eq_ignore_ascii_case("true"));
    if skip_download {
        return Ok(cache_dir);
    }

    let lib_path = cache_dir.join(spec.lib_filename);
    let marker_path = cache_dir.join(PDFIUM_MARKER_FILENAME);

    if is_cache_verified(&lib_path, &marker_path, spec.sha256_hex) {
        return Ok(cache_dir);
    }

    fs::create_dir_all(&cache_dir).map_err(|e| {
        format!(
            "failed to create PDFium cache directory '{}': {e}",
            cache_dir.display()
        )
    })?;

    let out_dir =
        PathBuf::from(env::var_os("OUT_DIR").ok_or_else(|| String::from("missing OUT_DIR"))?);
    let tmp_tgz = out_dir.join(format!(
        "pdfium-chromium-8179-{}-x64-{}.tgz",
        spec.os_slug,
        std::process::id()
    ));

    let download_result = download_and_install(spec, &tmp_tgz, &lib_path, &marker_path);
    let _ = fs::remove_file(&tmp_tgz);
    download_result?;

    Ok(cache_dir)
}

fn is_cache_verified(lib_path: &Path, marker_path: &Path, expected_sha256: &str) -> bool {
    if !lib_path.is_file() || !marker_path.is_file() {
        return false;
    }
    match fs::read_to_string(marker_path) {
        Ok(contents) => contents.trim().eq_ignore_ascii_case(expected_sha256),
        Err(_) => false,
    }
}

fn download_and_install(
    spec: &PdfiumTargetSpec,
    tmp_tgz: &Path,
    lib_path: &Path,
    marker_path: &Path,
) -> Result<(), String> {
    let status = Command::new("curl")
        .args([
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "3",
            "-o",
        ])
        .arg(tmp_tgz)
        .arg(spec.url)
        .status()
        .map_err(|e| format!("failed to invoke curl for '{}': {e}", spec.url))?;

    if !status.success() {
        return Err(format!(
            "curl failed with status {status} downloading '{}'",
            spec.url
        ));
    }

    let actual_sha256 = compute_file_sha256(tmp_tgz)?;
    if !actual_sha256.eq_ignore_ascii_case(spec.sha256_hex) {
        return Err(format!(
            "SHA-256 mismatch for '{}': expected {}, got {actual_sha256}",
            spec.url, spec.sha256_hex
        ));
    }

    extract_single_library(tmp_tgz, spec.archive_member, lib_path)?;

    let mut marker_content = String::with_capacity(spec.sha256_hex.len() + 1);
    marker_content.push_str(spec.sha256_hex);
    marker_content.push('\n');
    fs::write(marker_path, marker_content).map_err(|e| {
        format!(
            "failed to write verification marker '{}': {e}",
            marker_path.display()
        )
    })?;

    Ok(())
}

fn compute_file_sha256(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 64 * 1024];

    loop {
        let read = reader
            .read(&mut buf)
            .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
        if read == 0 {
            break;
        }
        if let Some(chunk) = buf.get(..read) {
            hasher.update(chunk);
        }
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

fn extract_single_library(
    tgz_path: &Path,
    expected_member: &str,
    dest_lib_path: &Path,
) -> Result<(), String> {
    let file = File::open(tgz_path)
        .map_err(|e| format!("failed to open tarball '{}': {e}", tgz_path.display()))?;
    let gz = GzDecoder::new(BufReader::new(file));
    let mut archive = Archive::new(gz);

    let expected_components = normalize_safe_relative_components(Path::new(expected_member))?;

    let entries = archive.entries().map_err(|e| {
        format!(
            "failed to read tar entries from '{}': {e}",
            tgz_path.display()
        )
    })?;

    let parent_dir = dest_lib_path.parent().ok_or_else(|| {
        format!(
            "destination library path '{}' has no parent directory",
            dest_lib_path.display()
        )
    })?;
    let tmp_lib_path = parent_dir.join(format!(".extract-{}.tmp", std::process::id()));

    for entry_res in entries {
        let mut entry =
            entry_res.map_err(|e| format!("corrupt tar entry in '{}': {e}", tgz_path.display()))?;
        let entry_path = entry
            .path()
            .map_err(|e| format!("invalid path in tar entry: {e}"))?;

        let Ok(entry_components) = normalize_safe_relative_components(&entry_path) else {
            continue;
        };

        if entry_components != expected_components {
            continue;
        }

        if !entry.header().entry_type().is_file() {
            return Err(format!(
                "tar entry '{}' is not a regular file",
                entry_path.display()
            ));
        }

        let mut out_file = File::create(&tmp_lib_path).map_err(|e| {
            format!(
                "failed to create temp file '{}': {e}",
                tmp_lib_path.display()
            )
        })?;
        if let Err(err) = io::copy(&mut entry, &mut out_file) {
            let _ = fs::remove_file(&tmp_lib_path);
            return Err(format!(
                "failed to extract '{expected_member}' to '{}': {err}",
                tmp_lib_path.display()
            ));
        }
        drop(out_file);

        if let Err(err) = fs::rename(&tmp_lib_path, dest_lib_path) {
            let _ = fs::remove_file(&tmp_lib_path);
            return Err(format!(
                "failed to move extracted library to '{}': {err}",
                dest_lib_path.display()
            ));
        }

        return Ok(());
    }

    Err(format!(
        "archive '{}' did not contain expected member '{expected_member}'",
        tgz_path.display()
    ))
}

fn normalize_safe_relative_components(path: &Path) -> Result<Vec<String>, String> {
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(seg) => {
                let s = seg
                    .to_str()
                    .ok_or_else(|| format!("non-UTF-8 path segment in '{}'", path.display()))?;
                parts.push(s.to_owned());
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "unsafe path traversal component in archive entry '{}'",
                    path.display()
                ));
            }
        }
    }
    Ok(parts)
}
