//! Build script compiling `ui/main_window.slint`.

fn main() {
    println!("cargo:rerun-if-changed=ui");
    if let Err(err) = slint_build::compile("ui/main_window.slint") {
        println!("cargo:error=slint-build failed: {err}");
        std::process::exit(1);
    }
}
