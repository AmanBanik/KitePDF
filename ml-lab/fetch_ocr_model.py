"""SHA-256 verified Apache-2.0 mobile OCR fetcher and deterministic CI fixture generator.

Supports two modes:
  1. ``--fixture`` (offline, default): builds a compact CTC-compatible CRNN/CNN ONNX
     fixture (``ocr_rec_fixture.onnx`` + ``ocr_dict.txt``) with the exact ``PP-OCRv4``
     tensor contract (``input: [B, 3, 48, W]`` -> ``logits: [B, T, V]``) so both Python
     and Rust ``ort`` tests run deterministically offline.
  2. ``--download`` (optional online fetch): downloads the Apache-2.0 ``en_PP-OCRv4_rec``
     mobile recognition ONNX model into ``assets/models/`` and strictly verifies its
     SHA-256 checksum and <= 20 MB size cap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

FIXTURE_DICT: tuple[str, ...] = tuple("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+-=*/()")

# Official 96-entry PaddleOCR `en_PP-OCRv4_rec_infer.onnx` dictionary matching `[1, T, 97]`
# logits (index 0 reserved for CTC blank): 94 non-space printable ASCII tokens in PaddleOCR
# `en_dict.txt` order, followed by `en_dict.txt`'s trailing `" "` token and PaddleOCR's
# `use_space_char=True` `" "` token so both logit indices 95 and 96 decode cleanly as `" "`.
PPOCR_V4_EN_DICT: tuple[str, ...] = (
    *tuple("0123456789"),
    *tuple(":;<=>?@"),
    *tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    *tuple("[\\]^_`"),
    *tuple("abcdefghijklmnopqrstuvwxyz"),
    *tuple("{|}~"),
    *tuple("!\"#$%&'()*+,-./"),
    " ",
    " ",
)

# Reference Apache-2.0 PP-OCRv4 English recognition ONNX metadata (RapidOCR / cnocr-ppocr).
PPOCR_V4_REC_SPEC = {
    "filename": "en_PP-OCRv4_rec_infer.onnx",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/breezedeus/cnocr-ppocr-en_PP-OCRv4/resolve/main/en_PP-OCRv4_rec_infer.onnx",
    "sha256": "5ca59a096cf493d5fd5044b9ccc1bdea9229fbcf656bd76040ff80a00201ee16",
    "max_bytes": 20 * 1024 * 1024,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ocr_fixture(models_dir: Path) -> dict[str, object]:
    """Builds a deterministic CTC-compatible OCR fixture ONNX graph ``[B,3,48,W] -> [B,T,V]``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    dict_path = models_dir / "ocr_dict.txt"
    fixture_path = models_dir / "ocr_rec_fixture.onnx"

    dict_path.write_text("\n".join(FIXTURE_DICT) + "\n", encoding="utf-8")
    vocab_size = len(FIXTURE_DICT) + 1  # index 0 reserved for CTC blank

    rng = np.random.default_rng(7)
    # Stem conv reduces width by stride 4 cleanly: [B, 3, 48, W] -> [B, 24, 12, W/4]
    w_conv1 = rng.normal(0.0, 0.08, size=(24, 3, 5, 5)).astype(np.float32)
    b_conv1 = np.zeros(24, dtype=np.float32)

    # Project height-collapsed features [B, W/4, 24] -> [B, W/4, vocab_size]
    w_proj = rng.normal(0.0, 0.12, size=(24, vocab_size)).astype(np.float32)
    b_proj = np.zeros(vocab_size, dtype=np.float32)
    # Bias blank slightly higher on uniform white patches so blank-trimming behaves realistically.
    b_proj[0] = 0.25

    inits = [
        numpy_helper.from_array(w_conv1, name="w_conv1"),
        numpy_helper.from_array(b_conv1, name="b_conv1"),
        numpy_helper.from_array(w_proj, name="w_proj"),
        numpy_helper.from_array(b_proj, name="b_proj"),
    ]

    nodes = [
        helper.make_node(
            "Conv",
            ["x", "w_conv1", "b_conv1"],
            ["c1"],
            kernel_shape=[5, 5],
            strides=[4, 4],
            pads=[2, 2, 2, 2],
        ),
        helper.make_node("Relu", ["c1"], ["r1"]),
        # Collapse height axis -> [B, 24, T]
        helper.make_node("ReduceMean", ["r1"], ["pooled"], axes=[2], keepdims=0),
        # -> [B, T, 24]
        helper.make_node("Transpose", ["pooled"], ["seq"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["seq", "w_proj"], ["mm"]),
        helper.make_node("Add", ["mm", "b_proj"], ["logits"]),
    ]

    graph = helper.make_graph(
        nodes,
        "KitePdfOcrRecFixture",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, 48, "width"])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "time", vocab_size])],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 15)],
        producer_name="KitePDF-ML-Lab",
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(fixture_path))

    return {
        "fixture_path": str(fixture_path),
        "fixture_bytes": fixture_path.stat().st_size,
        "fixture_sha256": sha256_file(fixture_path),
        "dict_size": len(FIXTURE_DICT),
        "vocab_size_with_blank": vocab_size,
    }


def write_ppocr_en_dict(models_dir: Path) -> Path:
    """Writes the 96-entry PP-OCRv4 English dictionary (`ppocr_en_dict.txt`) for `[1, T, 97]` logits."""
    models_dir.mkdir(parents=True, exist_ok=True)
    dict_path = models_dir / "ppocr_en_dict.txt"
    dict_path.write_text("\n".join(PPOCR_V4_EN_DICT) + "\n", encoding="utf-8")
    return dict_path


def download_ppocr_rec(models_dir: Path, verify_sha256: bool = True) -> dict[str, object]:
    """Downloads the compact Apache-2.0 PP-OCRv4 recognition ONNX and verifies its SHA-256."""
    models_dir.mkdir(parents=True, exist_ok=True)
    dict_path = write_ppocr_en_dict(models_dir)
    out_path = models_dir / str(PPOCR_V4_REC_SPEC["filename"])
    tmp_path = out_path.with_suffix(".onnx.tmp")

    req = urllib.request.Request(
        str(PPOCR_V4_REC_SPEC["url"]),
        headers={"User-Agent": "KitePDF-Model-Fetcher/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as dst:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            dst.write(chunk)

    size = tmp_path.stat().st_size
    max_bytes = int(PPOCR_V4_REC_SPEC["max_bytes"])
    if size > max_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded OCR model exceeds {max_bytes} bytes: {size}")

    digest = sha256_file(tmp_path)
    expected = str(PPOCR_V4_REC_SPEC["sha256"])
    if verify_sha256 and digest != expected:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {out_path.name}: expected {expected}, got {digest}"
        )

    tmp_path.replace(out_path)
    return {
        "model_path": str(out_path),
        "dict_path": str(dict_path),
        "bytes": size,
        "sha256": digest,
        "license": PPOCR_V4_REC_SPEC["license"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare or verify KitePDF selection OCR ONNX assets.")
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parent.parent / "assets" / "models")
    parser.add_argument("--download", action="store_true", help="Fetch Apache-2.0 PP-OCRv4 rec ONNX from remote.")
    parser.add_argument("--ppocr-dict", action="store_true", help="Write ppocr_en_dict.txt alongside assets without downloading weights.")
    parser.add_argument("--skip-sha256", action="store_true", help="Report checksum without failing on upstream drift.")
    args = parser.parse_args(argv)

    result: dict[str, object] = {"fixture": build_ocr_fixture(args.models_dir)}
    if args.ppocr_dict and not args.download:
        result["ppocr_dict"] = str(write_ppocr_en_dict(args.models_dir))
    if args.download:
        result["downloaded"] = download_ppocr_rec(args.models_dir, verify_sha256=not args.skip_sha256)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
