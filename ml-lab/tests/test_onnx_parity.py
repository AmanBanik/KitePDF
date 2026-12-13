"""Pytest numerical parity, latency, and size-budget suite for KitePDF ML assets."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest

ML_LAB_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ML_LAB_DIR.parent / "assets" / "models"
if str(ML_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(ML_LAB_DIR))

from fetch_ocr_model import (  # noqa: E402
    FIXTURE_DICT,
    PPOCR_V4_EN_DICT,
    build_ocr_fixture,
    write_ppocr_en_dict,
)
from stroke_features import (  # noqa: E402
    NUM_CHANNELS,
    SEQUENCE_LEN,
    STEM_VOCAB,
    normalize_online_stroke,
    synthesize_stroke_sample,
)
from train_stroke_cnn import train_and_export  # noqa: E402


@pytest.fixture(scope="module")
def exported_models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Uses exported assets when present or builds deterministic fixtures into a temp dir."""
    required = [
        MODELS_DIR / "stroke_math_snap.onnx",
        MODELS_DIR / "stroke_math_snap_fp32.onnx",
        MODELS_DIR / "stroke_vocab.json",
        MODELS_DIR / "ocr_rec_fixture.onnx",
        MODELS_DIR / "ocr_dict.txt",
    ]
    if all(p.exists() for p in required):
        return MODELS_DIR
    out_dir = tmp_path_factory.mktemp("kitepdf_models")
    train_and_export(out_dir)
    build_ocr_fixture(out_dir)
    return out_dir


def test_stroke_feature_translation_and_scale_invariance() -> None:
    stroke_a = [(10.0 + i * 2.0, 20.0 + (i % 3), 1) for i in range(16)]
    stroke_b = [(1000.0 + (i * 2.0) * 5.0, -400.0 + (i % 3) * 5.0, 1) for i in range(16)]

    feat_a = normalize_online_stroke(stroke_a)
    feat_b = normalize_online_stroke(stroke_b)

    assert feat_a.shape == (NUM_CHANNELS, SEQUENCE_LEN)
    assert np.allclose(feat_a, feat_b, atol=1e-5)


def test_multistroke_pen_up_distinguishes_equals_from_minus() -> None:
    minus = [(0.1, 0.5, 1), (0.9, 0.5, 0)]
    equals = [(0.1, 0.35, 1), (0.9, 0.35, 0), (0.1, 0.65, 1), (0.9, 0.65, 0)]

    feat_minus = normalize_online_stroke(minus)
    feat_equals = normalize_online_stroke(equals)

    # Single stroke only has final pen_up=1.0; two-stroke `=` marks an interior lift too.
    assert np.isclose(feat_minus[3].sum(), 1.0, atol=1e-5)
    assert np.isclose(feat_equals[3].sum(), 2.0, atol=1e-5)


def test_stroke_onnx_budget_parity_accuracy_and_latency(exported_models: Path) -> None:
    int8_path = exported_models / "stroke_math_snap.onnx"
    fp32_path = exported_models / "stroke_math_snap_fp32.onnx"
    vocab_path = exported_models / "stroke_vocab.json"

    assert int8_path.stat().st_size < 1_000_000, "quantized stroke ONNX must remain < 1 MB"
    onnx.checker.check_model(onnx.load(str(int8_path)))

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    assert len(vocab["symbols"]) == len(STEM_VOCAB)

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(123)
    correct_int8 = 0
    parity_matches = 0
    latencies_ms: list[float] = []

    for cls_idx, spec in enumerate(STEM_VOCAB):
        raw = synthesize_stroke_sample(spec.symbol, rng, noisy=True)
        tensor = normalize_online_stroke(raw)[None, :, :]
        logits_fp32 = sess_fp32.run(None, {"strokes": tensor})[0]
        t0 = time.perf_counter()
        logits_int8 = sess_int8.run(None, {"strokes": tensor})[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pred32 = int(np.argmax(logits_fp32, axis=1)[0])
        pred8 = int(np.argmax(logits_int8, axis=1)[0])
        if pred32 == pred8:
            parity_matches += 1
        if pred8 == cls_idx:
            correct_int8 += 1

    assert parity_matches >= int(0.95 * len(STEM_VOCAB)), "INT8 must match FP32 predictions"
    assert correct_int8 >= int(0.85 * len(STEM_VOCAB)), f"accuracy too low: {correct_int8}/{len(STEM_VOCAB)}"
    assert float(np.percentile(latencies_ms, 95)) < 10.0, "stroke inference must stay < 10 ms on CPU"


def test_ocr_fixture_contract_runs_across_widths(exported_models: Path) -> None:
    ocr_path = exported_models / "ocr_rec_fixture.onnx"
    dict_lines = (exported_models / "ocr_dict.txt").read_text(encoding="utf-8").splitlines()
    assert len(dict_lines) == len(FIXTURE_DICT)

    onnx.checker.check_model(onnx.load(str(ocr_path)))
    sess = ort.InferenceSession(str(ocr_path), providers=["CPUExecutionProvider"])

    for width in (96, 192):
        patch = np.zeros((1, 3, 48, width), dtype=np.float32)
        logits = sess.run(None, {"x": patch})[0]
        assert logits.ndim == 3
        assert logits.shape[0] == 1
        assert logits.shape[2] == len(dict_lines) + 1
        assert logits.shape[1] >= 1


def test_ppocr_v4_dictionary_matches_97_class_contract(tmp_path: Path) -> None:
    dict_path = write_ppocr_en_dict(tmp_path)
    lines = [line for line in dict_path.read_text(encoding="utf-8").splitlines() if line != ""]
    assert len(PPOCR_V4_EN_DICT) == 96
    assert len(lines) == 96
    # Index 0 in PP-OCRv4 logits is CTC blank, leaving 96 entries for [1, T, 97] logits.
    assert len(lines) + 1 == 97
    assert lines[-2:] == [" ", " "]
    assert len(set(lines[:-1])) == 95
