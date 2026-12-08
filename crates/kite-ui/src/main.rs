//! `KitePDF` desktop binary entrypoint.

use std::io::Write;

use clap::Parser;
use kite_ui::os_integration::CliArgs;

fn main() {
    let cli = CliArgs::parse();
    if let Err(err) = kite_ui::run_app(cli) {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "kitepdf error: {err}");
        std::process::exit(1);
    }
}
