# KitePDF (`v1.00`)

Zero-bloat, iGPU-paced PDF reader and hand-drawn **Sketch-Vector** annotation studio built in Rust + Slint for Linux and Windows.

## Key Capabilities

- **Bounded Sliding-Window Tiling (`512x512`):** Strict FIFO tile budget keeps RAM flat across large textbooks and lecture decks.
- **iGPU-First Compositor:** Selects `PowerPreference::LowPower` (DX12 / Vulkan / Mesa) with damage-driven redraws (`0%` idle GPU spin).
- **Portable Sketch-Vector Annotator:** Seeded hand-drawn lines, arrows, boxes, diamonds, ellipses, speech callouts, freehand ink, hachure fills, and `FreeText` annotations serialized to ISO 32000 PDF objects with `/AP` streams.
- **2-in-1 Convertible & Stylus Ergonomics:** Palm-rejected touch pan/pinch, predictive nib ink, 10-sector barrel radial wheel, offline stroke math/symbol beautification (`tract-onnx`), and lazy-loaded selection OCR (`ort`).
- **AES-256 PDF Protection:** Standard ISO 32000-2 encryption (`V=5`, `R=6`) with quick 6-character permutation passcodes (3 ASCII letters + 3 digits) or full passphrases, guarded by `zeroize`.
- **Reader Productivity:** Multi-tab & split-pane reading, navigation history (`Alt+Left` / `Alt+Right`), interactive links with external-URL confirmation prompt, crash-safe session checkpoints, Exam-Mode Pin Snippets, dark page mode, scan cleanup, offline merge/split/image/PPTX toolkit, and OS print & default-viewer registration.

## Building & Running

```bash
# Verify formatting, pedantic lints, tests, and release compile check
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release --bin kitepdf

# Headless smoke verification & OS default viewer registration
cargo run --release --bin kitepdf -- --headless-check
cargo run --release --bin kitepdf -- --register-default-viewer
```

## Licensing & Assets

- Source code is dual-licensed under **MIT OR Apache-2.0** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- Font licenses (`Roboto` Apache-2.0, `PatrickHand` OFL-1.1) reside in `assets/fonts/`.
- Model card & artwork attribution details reside in [assets/models/README.md](assets/models/README.md) and [assets/branding/CREDITS.md](assets/branding/CREDITS.md).
