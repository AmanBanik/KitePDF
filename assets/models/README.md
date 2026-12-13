# KitePDF Local Edge ML Assets

Binary `.onnx` weights are intentionally `.gitignore`d so the Rust repository remains lean and source-clean.

## Regenerate Locally (Offline)

Run the offline ML Lab using the isolated workspace Python environment:

```bash
../.venv-ml/bin/python3 ml-lab/export_all.py
../.venv-ml/bin/pytest ml-lab/tests -q
```

This writes the following artifacts into `assets/models/`:

| File | Purpose | Runtime | Target Budget |
| :--- | :--- | :--- | :--- |
| `stroke_math_snap.onnx` | INT8-quantized 1D-CNN STEM & symbol recognizer | Pure-Rust `tract-onnx` | `< 1 MB` (`~35 KB`), `< 10 ms` CPU |
| `stroke_math_snap_fp32.onnx` | FP32 parity reference for Python tests | Offline tests only | `~120 KB` |
| `stroke_vocab.json` | Canonical 64-class STEM, variable & quantum symbol table | Shared Rust / Python | `< 6 KB` |
| `ocr_rec_fixture.onnx` | Deterministic CTC `[B,3,48,W]` OCR test fixture | Offline CI / `ort` tests | `< 40 KB` |
| `ocr_dict.txt` | Character dictionary matching OCR CTC logits | Rust `ort` + tests | `< 1 KB` |

## Optional Pretrained Apache-2.0 Selection OCR Model

To fetch the compact Apache-2.0 mobile English/STEM recognition model (`en_PP-OCRv4_rec_infer.onnx`, `~7.7 MB`) with SHA-256 verification:

```bash
../.venv-ml/bin/python3 ml-lab/fetch_ocr_model.py --download
```

KitePDF NEVER ships Python or scripts inside the compiled binary. All inference runs in Rust (`tract-onnx` for stroke snap, lazy-loaded `ort` with 5-minute idle unload for on-demand selection OCR).
