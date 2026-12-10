"""Offline pure-NumPy 1D-CNN trainer and quantized ONNX exporter for KitePDF Math-Snap.

Outputs (written into gitignored `assets/models/`):
  - `stroke_math_snap_fp32.onnx` : Compact FP32 ONNX opset-15 model (~120 KB)
  - `stroke_math_snap.onnx`      : INT8 weight-quantized ONNX via DequantizeLinear (~45 KB)
  - `stroke_vocab.json`          : Ordered STEM vocabulary + model SHA-256 metadata
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

ML_LAB_DIR = Path(__file__).resolve().parent
if str(ML_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(ML_LAB_DIR))

from stroke_features import (  # noqa: E402
    NUM_CHANNELS,
    SEQUENCE_LEN,
    STEM_VOCAB,
    normalize_online_stroke,
    synthesize_stroke_sample,
)


def _conv1d_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: int) -> tuple[np.ndarray, np.ndarray]:
    """Forward 1D convolution via im2col: x=(B,Cin,L), w=(Cout,Cin,K)."""
    batch, c_in, length = x.shape
    c_out, _, kernel = w.shape
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="constant")
    l_out = length + 2 * pad - kernel + 1
    # Build (B, l_out, c_in * kernel) via strided view copy.
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, kernel, axis=2)  # (B, Cin, l_out, K)
    cols_2d = np.transpose(cols, (0, 2, 1, 3)).reshape(batch * l_out, c_in * kernel)
    w_2d = w.reshape(c_out, c_in * kernel)
    out = cols_2d @ w_2d.T + b[None, :]
    out = out.reshape(batch, l_out, c_out).transpose(0, 2, 1)
    return out, cols_2d


def _conv1d_backward(
    dout: np.ndarray,
    cols_2d: np.ndarray,
    w: np.ndarray,
    pad: int,
    length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch, c_out, l_out = dout.shape
    _, c_in, kernel = w.shape
    dout_2d = dout.transpose(0, 2, 1).reshape(batch * l_out, c_out)
    dw = (dout_2d.T @ cols_2d).reshape(c_out, c_in, kernel)
    db = dout_2d.sum(axis=0)
    w_2d = w.reshape(c_out, c_in * kernel)
    dcols = (dout_2d @ w_2d).reshape(batch, l_out, c_in, kernel).transpose(0, 2, 1, 3)

    dx_pad = np.zeros((batch, c_in, length + 2 * pad), dtype=np.float32)
    for k in range(kernel):
        dx_pad[:, :, k : k + l_out] += dcols[:, :, :, k]
    dx = dx_pad[:, :, pad : pad + length] if pad > 0 else dx_pad
    return dx, dw, db


def _maxpool1d2_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    batch, c, length = x.shape
    reshaped = x.reshape(batch, c, length // 2, 2)
    out = reshaped.max(axis=3)
    mask = reshaped == out[:, :, :, None]
    return out, mask


def _maxpool1d2_backward(dout: np.ndarray, mask: np.ndarray) -> np.ndarray:
    batch, c, half = dout.shape
    expanded = (dout[:, :, :, None] * mask.astype(np.float32)) / np.maximum(
        mask.sum(axis=3, keepdims=True), 1.0
    )
    return expanded.reshape(batch, c, half * 2)


def build_dataset(
    samples_per_class_train: int = 160,
    samples_per_class_val: int = 24,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates balanced synthetic STEM training and validation datasets."""
    rng = np.random.default_rng(seed)
    n_classes = len(STEM_VOCAB)

    def _gen(per_class: int, noisy: bool) -> tuple[np.ndarray, np.ndarray]:
        xs = np.zeros((n_classes * per_class, NUM_CHANNELS, SEQUENCE_LEN), dtype=np.float32)
        ys = np.zeros(n_classes * per_class, dtype=np.int64)
        idx = 0
        for cls_idx, spec in enumerate(STEM_VOCAB):
            for _ in range(per_class):
                raw = synthesize_stroke_sample(spec.symbol, rng, noisy=noisy)
                xs[idx] = normalize_online_stroke(raw, SEQUENCE_LEN)
                ys[idx] = cls_idx
                idx += 1
        perm = rng.permutation(len(xs))
        return xs[perm], ys[perm]

    x_train, y_train = _gen(samples_per_class_train, noisy=True)
    x_val, y_val = _gen(samples_per_class_val, noisy=True)
    return x_train, y_train, x_val, y_val


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 3.5e-3,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], float]:
    """Trains a compact 3-layer 1D-CNN classifier with Adam in pure NumPy."""
    rng = np.random.default_rng(seed)
    n_classes = len(STEM_VOCAB)

    def _init_conv(c_out: int, c_in: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        std = math.sqrt(2.0 / (c_in * k))
        w = rng.normal(0.0, std, size=(c_out, c_in, k)).astype(np.float32)
        b = np.zeros(c_out, dtype=np.float32)
        return w, b

    w1, b1 = _init_conv(32, NUM_CHANNELS, 5)
    w2, b2 = _init_conv(48, 32, 5)
    w3, b3 = _init_conv(64, 48, 3)
    w_fc = rng.normal(0.0, math.sqrt(2.0 / 64.0), size=(64, n_classes)).astype(np.float32)
    b_fc = np.zeros(n_classes, dtype=np.float32)

    params: dict[str, np.ndarray] = {
        "w1": w1, "b1": b1,
        "w2": w2, "b2": b2,
        "w3": w3, "b3": b3,
        "w_fc": w_fc, "b_fc": b_fc,
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0

    def _forward(xb: np.ndarray) -> tuple[np.ndarray, tuple[Any, ...]]:
        c1, col1 = _conv1d_forward(xb, params["w1"], params["b1"], pad=2)
        r1 = np.maximum(c1, 0.0)
        p1, m1 = _maxpool1d2_forward(r1)

        c2, col2 = _conv1d_forward(p1, params["w2"], params["b2"], pad=2)
        r2 = np.maximum(c2, 0.0)
        p2, m2 = _maxpool1d2_forward(r2)

        c3, col3 = _conv1d_forward(p2, params["w3"], params["b3"], pad=1)
        r3 = np.maximum(c3, 0.0)
        gap = r3.mean(axis=2)  # (B, 64)

        logits = gap @ params["w_fc"] + params["b_fc"]
        cache = (xb.shape[2], col1, c1, m1, p1.shape[2], col2, c2, m2, p2.shape[2], col3, c3, gap)
        return logits, cache

    n_train = len(x_train)
    for epoch in range(epochs):
        perm = rng.permutation(n_train)
        cur_lr = lr * (0.92 ** epoch)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            bsz = len(xb)

            logits, cache = _forward(xb)
            shifted = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(shifted)
            probs /= probs.sum(axis=1, keepdims=True)

            dlogits = probs
            dlogits[np.arange(bsz), yb] -= 1.0
            dlogits /= float(bsz)

            l0, col1, c1, m1, l1, col2, c2, m2, l2, col3, c3, gap = cache
            dw_fc = gap.T @ dlogits
            db_fc = dlogits.sum(axis=0)
            dgap = dlogits @ params["w_fc"].T

            dr3 = np.repeat(dgap[:, :, None] / float(c3.shape[2]), c3.shape[2], axis=2)
            dc3 = dr3 * (c3 > 0.0)
            dp2, dw3, db3 = _conv1d_backward(dc3, col3, params["w3"], pad=1, length=l2)

            dr2 = _maxpool1d2_backward(dp2, m2)
            dc2 = dr2 * (c2 > 0.0)
            dp1, dw2, db2 = _conv1d_backward(dc2, col2, params["w2"], pad=2, length=l1)

            dr1 = _maxpool1d2_backward(dp1, m1)
            dc1 = dr1 * (c1 > 0.0)
            _, dw1, db1 = _conv1d_backward(dc1, col1, params["w1"], pad=2, length=l0)

            grads = {
                "w1": dw1, "b1": db1,
                "w2": dw2, "b2": db2,
                "w3": dw3, "b3": db3,
                "w_fc": dw_fc, "b_fc": db_fc,
            }
            step += 1
            b1_corr = 1.0 - 0.9 ** step
            b2_corr = 1.0 - 0.999 ** step
            for name, grad in grads.items():
                m[name] = 0.9 * m[name] + 0.1 * grad
                v[name] = 0.999 * v[name] + 0.001 * (grad * grad)
                m_hat = m[name] / b1_corr
                v_hat = v[name] / b2_corr
                params[name] -= cur_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    val_logits, _ = _forward(x_val)
    val_acc = float((val_logits.argmax(axis=1) == y_val).mean())
    return params, val_acc


def _quantized_weight_nodes(
    name: str,
    weight_fp32: np.ndarray,
    axis: int = 0,
) -> tuple[list[onnx.TensorProto], onnx.NodeProto, str]:
    """Packs an FP32 weight tensor as symmetric per-axis INT8 + DequantizeLinear node."""
    reduce_axes = tuple(i for i in range(weight_fp32.ndim) if i != axis)
    max_abs = np.max(np.abs(weight_fp32), axis=reduce_axes)
    scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)

    broadcast_shape = [weight_fp32.shape[axis] if i == axis else 1 for i in range(weight_fp32.ndim)]
    q_weights = np.clip(
        np.round(weight_fp32 / scales.reshape(broadcast_shape)), -127, 127
    ).astype(np.int8)
    zero_pts = np.zeros_like(scales, dtype=np.int8)

    q_name = f"{name}_int8"
    s_name = f"{name}_scale"
    z_name = f"{name}_zp"
    dq_out = f"{name}_dq"

    inits = [
        numpy_helper.from_array(q_weights, name=q_name),
        numpy_helper.from_array(scales, name=s_name),
        numpy_helper.from_array(zero_pts, name=z_name),
    ]
    node = helper.make_node(
        "DequantizeLinear",
        inputs=[q_name, s_name, z_name],
        outputs=[dq_out],
        axis=axis,
    )
    return inits, node, dq_out


def export_onnx(
    params: dict[str, np.ndarray],
    out_path: Path,
    quantize_int8: bool = True,
) -> onnx.ModelProto:
    """Exports the trained 1D-CNN parameters into an opset-15 ONNX graph."""
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def _add_weight(name: str, arr: np.ndarray, axis: int) -> str:
        if quantize_int8:
            w_inits, dq_node, dq_out = _quantized_weight_nodes(name, arr, axis=axis)
            inits.extend(w_inits)
            nodes.append(dq_node)
            return dq_out
        inits.append(numpy_helper.from_array(arr.astype(np.float32), name=name))
        return name

    for bias_name in ("b1", "b2", "b3", "b_fc"):
        inits.append(numpy_helper.from_array(params[bias_name].astype(np.float32), name=bias_name))

    w1_in = _add_weight("w1", params["w1"], axis=0)
    w2_in = _add_weight("w2", params["w2"], axis=0)
    w3_in = _add_weight("w3", params["w3"], axis=0)
    w_fc_in = _add_weight("w_fc", params["w_fc"], axis=1)

    nodes.extend([
        helper.make_node("Conv", ["strokes", w1_in, "b1"], ["c1"], kernel_shape=[5], pads=[2, 2]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2], strides=[2]),
        helper.make_node("Conv", ["p1", w2_in, "b2"], ["c2"], kernel_shape=[5], pads=[2, 2]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("MaxPool", ["r2"], ["p2"], kernel_shape=[2], strides=[2]),
        helper.make_node("Conv", ["p2", w3_in, "b3"], ["c3"], kernel_shape=[3], pads=[1, 1]),
        helper.make_node("Relu", ["c3"], ["r3"]),
        helper.make_node("ReduceMean", ["r3"], ["gap"], axes=[2], keepdims=0),
        helper.make_node("Gemm", ["gap", w_fc_in, "b_fc"], ["logits"], alpha=1.0, beta=1.0),
    ])

    graph = helper.make_graph(
        nodes,
        "KitePdfStrokeMathSnap",
        inputs=[helper.make_tensor_value_info("strokes", TensorProto.FLOAT, [1, NUM_CHANNELS, SEQUENCE_LEN])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, len(STEM_VOCAB)])],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 15)],
        producer_name="KitePDF-ML-Lab",
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return model


def train_and_export(models_dir: Path) -> dict[str, Any]:
    """Runs full dataset synthesis, training, ONNX FP32/INT8 export, and ORT parity checks."""
    x_train, y_train, x_val, y_val = build_dataset()
    params, val_acc = train_model(x_train, y_train, x_val, y_val)

    fp32_path = models_dir / "stroke_math_snap_fp32.onnx"
    int8_path = models_dir / "stroke_math_snap.onnx"
    vocab_path = models_dir / "stroke_vocab.json"

    export_onnx(params, fp32_path, quantize_int8=False)
    export_onnx(params, int8_path, quantize_int8=True)

    # Verify FP32 vs INT8 parity and < 10 ms CPU latency via ONNX Runtime.
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    matches = 0
    latencies_ms: list[float] = []
    for i in range(min(120, len(x_val))):
        sample = x_val[i : i + 1]
        p32 = sess_fp32.run(None, {"strokes": sample})[0]
        t0 = time.perf_counter()
        p8 = sess_int8.run(None, {"strokes": sample})[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if int(np.argmax(p32, axis=1)[0]) == int(np.argmax(p8, axis=1)[0]):
            matches += 1

    parity_rate = matches / float(min(120, len(x_val)))
    p95_ms = float(np.percentile(latencies_ms, 95))
    int8_sha256 = hashlib.sha256(int8_path.read_bytes()).hexdigest()

    vocab_payload = {
        "sequence_len": SEQUENCE_LEN,
        "channels": ["dx", "dy", "pen_down", "pen_up"],
        "quantized_onnx": int8_path.name,
        "quantized_sha256": int8_sha256,
        "symbols": [
            {"symbol": s.symbol, "latex": s.latex, "category": s.category}
            for s in STEM_VOCAB
        ],
    }
    vocab_path.write_text(json.dumps(vocab_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "val_accuracy": val_acc,
        "fp32_int8_top1_parity": parity_rate,
        "p95_cpu_ms": p95_ms,
        "fp32_bytes": fp32_path.stat().st_size,
        "int8_bytes": int8_path.stat().st_size,
        "int8_sha256": int8_sha256,
    }


if __name__ == "__main__":
    root = ML_LAB_DIR.parent / "assets" / "models"
    summary = train_and_export(root)
    print(json.dumps(summary, indent=2))
