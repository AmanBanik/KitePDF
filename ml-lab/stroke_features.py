"""Shared online-stroke feature extraction and STEM vocabulary for KitePDF.

This module defines the canonical stroke normalization contract matched bit-for-bit
(within 1e-5 float32 tolerance) by the pure-Rust `tract-onnx` inference engine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

SEQUENCE_LEN: int = 64
NUM_CHANNELS: int = 4  # [dx, dy, pen_down, pen_up]


@dataclass(frozen=True)
class SymbolSpec:
    """Metadata describing a recognizable handwritten STEM or alphanumeric symbol."""

    symbol: str
    latex: str
    category: str


STEM_VOCAB: tuple[SymbolSpec, ...] = (
    SymbolSpec("0", "0", "digit"),
    SymbolSpec("1", "1", "digit"),
    SymbolSpec("2", "2", "digit"),
    SymbolSpec("3", "3", "digit"),
    SymbolSpec("4", "4", "digit"),
    SymbolSpec("5", "5", "digit"),
    SymbolSpec("6", "6", "digit"),
    SymbolSpec("7", "7", "digit"),
    SymbolSpec("8", "8", "digit"),
    SymbolSpec("9", "9", "digit"),
    SymbolSpec("a", "a", "variable"),
    SymbolSpec("b", "b", "variable"),
    SymbolSpec("c", "c", "variable"),
    SymbolSpec("d", "d", "variable"),
    SymbolSpec("e", "e", "variable"),
    SymbolSpec("f", "f", "variable"),
    SymbolSpec("g", "g", "variable"),
    SymbolSpec("h", "h", "variable"),
    SymbolSpec("i", "i", "variable"),
    SymbolSpec("j", "j", "variable"),
    SymbolSpec("k", "k", "variable"),
    SymbolSpec("l", "l", "variable"),
    SymbolSpec("m", "m", "variable"),
    SymbolSpec("n", "n", "variable"),
    SymbolSpec("o", "o", "variable"),
    SymbolSpec("p", "p", "variable"),
    SymbolSpec("q", "q", "variable"),
    SymbolSpec("r", "r", "variable"),
    SymbolSpec("s", "s", "variable"),
    SymbolSpec("t", "t", "variable"),
    SymbolSpec("u", "u", "variable"),
    SymbolSpec("v", "v", "variable"),
    SymbolSpec("w", "w", "variable"),
    SymbolSpec("x", "x", "variable"),
    SymbolSpec("y", "y", "variable"),
    SymbolSpec("z", "z", "variable"),
    SymbolSpec("A", "A", "uppercase"),
    SymbolSpec("B", "B", "uppercase"),
    SymbolSpec("C", "C", "uppercase"),
    SymbolSpec("D", "D", "uppercase"),
    SymbolSpec("E", "E", "uppercase"),
    SymbolSpec("F", "F", "uppercase"),
    SymbolSpec("G", "G", "uppercase"),
    SymbolSpec("H", "H", "uppercase"),
    SymbolSpec("I", "I", "uppercase"),
    SymbolSpec("L", "L", "uppercase"),
    SymbolSpec("M", "M", "uppercase"),
    SymbolSpec("N", "N", "uppercase"),
    SymbolSpec("P", "P", "uppercase"),
    SymbolSpec("Q", "Q", "uppercase"),
    SymbolSpec("R", "R", "uppercase"),
    SymbolSpec("S", "S", "uppercase"),
    SymbolSpec("T", "T", "uppercase"),
    SymbolSpec("V", "V", "uppercase"),
    SymbolSpec("X", "X", "uppercase"),
    SymbolSpec("Y", "Y", "uppercase"),
    SymbolSpec("Z", "Z", "uppercase"),
    SymbolSpec("+", "+", "operator"),
    SymbolSpec("-", "-", "operator"),
    SymbolSpec("±", r"\pm", "operator"),
    SymbolSpec("×", r"\times", "operator"),
    SymbolSpec("=", "=", "relation"),
    SymbolSpec("/", "/", "operator"),
    SymbolSpec("<", "<", "relation"),
    SymbolSpec(">", ">", "relation"),
    SymbolSpec("(", "(", "delimiter"),
    SymbolSpec(")", ")", "delimiter"),
    SymbolSpec("{", r"\{", "delimiter"),
    SymbolSpec("}", r"\}", "delimiter"),
    SymbolSpec("∑", r"\sum", "calculus"),
    SymbolSpec("∏", r"\prod", "calculus"),
    SymbolSpec("∫", r"\int", "calculus"),
    SymbolSpec("∂", r"\partial", "calculus"),
    SymbolSpec("∇", r"\nabla", "calculus"),
    SymbolSpec("∞", r"\infty", "symbol"),
    SymbolSpec("≤", r"\leq", "relation"),
    SymbolSpec("≥", r"\geq", "relation"),
    SymbolSpec("≠", r"\neq", "relation"),
    SymbolSpec("≈", r"\approx", "relation"),
    SymbolSpec("→", r"\rightarrow", "arrow"),
    SymbolSpec("√", r"\sqrt", "operator"),
    SymbolSpec("π", r"\pi", "greek"),
    SymbolSpec("α", r"\alpha", "greek"),
    SymbolSpec("β", r"\beta", "greek"),
    SymbolSpec("γ", r"\gamma", "greek"),
    SymbolSpec("θ", r"\theta", "greek"),
    SymbolSpec("λ", r"\lambda", "greek"),
    SymbolSpec("μ", r"\mu", "greek"),
    SymbolSpec("σ", r"\sigma", "greek"),
    SymbolSpec("φ", r"\phi", "greek"),
    SymbolSpec("ψ", r"\psi", "greek"),
    SymbolSpec("ω", r"\omega", "greek"),
    SymbolSpec("Δ", r"\Delta", "greek"),
    SymbolSpec("ħ", r"\hbar", "quantum"),
)


def _resample_polyline(pts: np.ndarray, n_samples: int) -> np.ndarray:
    """Arc-length resamples a single 2D polyline ``(M, 2)`` into ``n_samples`` points."""
    if len(pts) == 1 or n_samples <= 1:
        return np.repeat(pts[:1], max(1, n_samples), axis=0)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(seg_lens.sum())
    if total < 1e-6:
        return np.repeat(pts[:1], n_samples, axis=0)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    targets = np.linspace(0.0, total, n_samples)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.stack([xs, ys], axis=1)


def normalize_online_stroke(
    points: Sequence[Sequence[float]],
    seq_len: int = SEQUENCE_LEN,
) -> np.ndarray:
    """Converts raw ``(x, y, pen_down)`` samples into a normalized ``(4, seq_len)`` tensor.

    Channels follow ``[dx, dy, pen_down, pen_up]`` where ``(dx, dy)`` are resampled step
    deltas scaled by ``1 / max(bbox_width, bbox_height, 1e-6)`` so the representation is
    strictly invariant to 2D translation and uniform scale.
    """
    if len(points) == 0:
        return np.zeros((NUM_CHANNELS, seq_len), dtype=np.float32)

    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected (N, >=2) stroke points, got shape {arr.shape}")

    xy = arr[:, :2]
    pen = arr[:, 2] if arr.shape[1] >= 3 else np.ones(len(arr), dtype=np.float64)

    # Split into contiguous pen-down sub-strokes, preserving the release endpoint.
    strokes: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    for pt, p in zip(xy, pen):
        if p > 0.5:
            cur.append(pt)
        elif cur:
            cur.append(pt)
            strokes.append(np.asarray(cur, dtype=np.float64))
            cur = []
    if cur:
        strokes.append(np.asarray(cur, dtype=np.float64))

    if not strokes:
        strokes = [xy]

    # Compute overall bounding scale once across all pen-down coordinates.
    all_pts = np.concatenate(strokes, axis=0)
    span_x = float(all_pts[:, 0].max() - all_pts[:, 0].min())
    span_y = float(all_pts[:, 1].max() - all_pts[:, 1].min())
    scale = max(span_x, span_y, 1e-6)

    # Allocate resampled samples across sub-strokes proportionally to their arc lengths.
    lengths = []
    for s in strokes:
        if len(s) < 2:
            lengths.append(1e-3)
        else:
            d = np.diff(s, axis=0)
            lengths.append(max(float(np.hypot(d[:, 0], d[:, 1]).sum()), 1e-3))
    total_len = sum(lengths)

    counts = [max(2, int(round(seq_len * (l / total_len)))) for l in lengths]
    # Adjust rounding residual so total points == seq_len exactly.
    while sum(counts) > seq_len:
        idx = int(np.argmax(counts))
        if counts[idx] > 2:
            counts[idx] -= 1
        else:
            counts = [max(1, c - 1) for c in counts]
    while sum(counts) < seq_len:
        idx = int(np.argmax(lengths))
        counts[idx] += 1

    resampled_xy = []
    pen_down_col = []
    pen_up_col = []
    for stroke_idx, (s, count) in enumerate(zip(strokes, counts)):
        rs = _resample_polyline(s, count)
        for j in range(len(rs)):
            resampled_xy.append(rs[j])
            is_last_in_stroke = j == len(rs) - 1
            is_final = stroke_idx == len(strokes) - 1 and is_last_in_stroke
            pen_down_col.append(0.0 if (is_last_in_stroke and not is_final) else 1.0)
            pen_up_col.append(1.0 if is_last_in_stroke else 0.0)

    r_arr = np.asarray(resampled_xy[:seq_len], dtype=np.float64)
    deltas = np.zeros((seq_len, 2), dtype=np.float64)
    if len(r_arr) > 1:
        deltas[1:] = (r_arr[1:] - r_arr[:-1]) / scale

    out = np.zeros((NUM_CHANNELS, seq_len), dtype=np.float32)
    out[0, :] = deltas[:, 0].astype(np.float32)
    out[1, :] = deltas[:, 1].astype(np.float32)
    out[2, :] = np.asarray(pen_down_col[:seq_len], dtype=np.float32)
    out[3, :] = np.asarray(pen_up_col[:seq_len], dtype=np.float32)
    return out


def _arc(cx: float, cy: float, rx: float, ry: float, a0: float, a1: float, n: int = 24) -> list[tuple[float, float]]:
    angles = np.linspace(a0, a1, n)
    return [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in angles]


def _poly(verts: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in verts]


def canonical_templates(symbol: str) -> list[list[list[tuple[float, float]]]]:
    """Returns canonical multi-stroke geometric templates for each STEM symbol.

    Coordinates are in screen-like Y-down normalized space ``[0, 1] x [0, 1]`` where
    each template is a list of pen-down strokes. Multiple variants capture natural
    human stroke-order differences (e.g., closed vs open `4`, clockwise vs CCW `0`).
    """
    pi = math.pi
    t: dict[str, list[list[list[tuple[float, float]]]]] = {
        "0": [
            [_arc(0.5, 0.5, 0.32, 0.46, -pi / 2, 1.5 * pi, 32)],
            [_arc(0.5, 0.5, 0.32, 0.46, -pi / 2, -2.5 * pi, 32)],
        ],
        "1": [
            [_poly([(0.35, 0.25), (0.52, 0.08), (0.52, 0.92)])],
            [_poly([(0.5, 0.08), (0.5, 0.92)])],
        ],
        "2": [
            [_arc(0.5, 0.3, 0.28, 0.22, pi, -0.1 * pi, 20) + _poly([(0.76, 0.38), (0.2, 0.9), (0.82, 0.9)])],
        ],
        "3": [
            [_arc(0.46, 0.3, 0.28, 0.2, pi * 1.15, -pi * 0.45, 18) + _arc(0.46, 0.7, 0.3, 0.22, pi * 0.45, -pi * 1.1, 18)],
        ],
        "4": [
            [_poly([(0.65, 0.1), (0.2, 0.65), (0.85, 0.65)]), _poly([(0.65, 0.1), (0.65, 0.92)])],
            [_poly([(0.28, 0.12), (0.28, 0.62), (0.82, 0.62)]), _poly([(0.68, 0.12), (0.68, 0.92)])],
        ],
        "5": [
            [_poly([(0.78, 0.12), (0.3, 0.12), (0.28, 0.45)]) + _arc(0.48, 0.68, 0.3, 0.24, -pi * 0.7, pi * 0.8, 22)],
        ],
        "6": [
            [_arc(0.55, 0.35, 0.32, 0.3, -pi * 0.25, -pi * 1.25, 16) + _arc(0.5, 0.68, 0.28, 0.24, pi, 3 * pi, 24)],
        ],
        "7": [
            [_poly([(0.2, 0.14), (0.82, 0.14), (0.4, 0.92)])],
            [_poly([(0.2, 0.14), (0.82, 0.14), (0.4, 0.92)]), _poly([(0.42, 0.54), (0.72, 0.54)])],
        ],
        "8": [
            [_arc(0.5, 0.3, 0.24, 0.2, -pi / 2, pi / 2, 16) + _arc(0.5, 0.72, 0.28, 0.22, -pi / 2, 1.5 * pi, 22) + _arc(0.5, 0.3, 0.24, 0.2, pi / 2, 1.5 * pi, 14)],
        ],
        "9": [
            [_arc(0.5, 0.32, 0.26, 0.22, 0, -2 * pi, 22) + _poly([(0.76, 0.32), (0.68, 0.92)])],
        ],
        "a": [
            [_arc(0.46, 0.56, 0.24, 0.24, -0.15 * pi, 1.85 * pi, 22) + _poly([(0.7, 0.34), (0.7, 0.82)])],
        ],
        "b": [
            [_poly([(0.24, 0.1), (0.24, 0.88)]) + _arc(0.5, 0.64, 0.26, 0.24, pi, -pi, 22)],
        ],
        "c": [
            [_arc(0.54, 0.52, 0.28, 0.28, -0.25 * pi, -1.75 * pi, 24)],
        ],
        "d": [
            [_arc(0.46, 0.64, 0.24, 0.24, 0.0, 2 * pi, 20), _poly([(0.7, 0.1), (0.7, 0.88)])],
        ],
        "e": [
            [_poly([(0.24, 0.54), (0.76, 0.54)]) + _arc(0.5, 0.54, 0.26, 0.24, 0.0, -1.75 * pi, 24)],
        ],
        "f": [
            [_arc(0.58, 0.24, 0.18, 0.14, 0.0, -pi, 12) + _poly([(0.4, 0.24), (0.4, 0.9)]), _poly([(0.22, 0.48), (0.64, 0.48)])],
        ],
        "g": [
            [_arc(0.46, 0.44, 0.24, 0.22, 0.0, 2 * pi, 20), _poly([(0.7, 0.24), (0.7, 0.78)]) + _arc(0.48, 0.78, 0.22, 0.14, 0.0, pi, 14)],
        ],
        "h": [
            [_poly([(0.24, 0.12), (0.24, 0.88)]), _poly([(0.24, 0.52)]) + _arc(0.5, 0.52, 0.26, 0.18, pi, 0, 14) + _poly([(0.76, 0.88)])],
        ],
        "i": [
            [_poly([(0.5, 0.36), (0.5, 0.88)]), _poly([(0.48, 0.16), (0.52, 0.18), (0.5, 0.22), (0.48, 0.16)])],
        ],
        "j": [
            [_poly([(0.58, 0.34), (0.58, 0.78)]) + _arc(0.4, 0.78, 0.18, 0.14, 0.0, pi, 14), _poly([(0.56, 0.14), (0.6, 0.16), (0.58, 0.2), (0.56, 0.14)])],
        ],
        "k": [
            [_poly([(0.24, 0.12), (0.24, 0.88)]), _poly([(0.74, 0.36), (0.26, 0.62), (0.76, 0.88)])],
        ],
        "l": [
            [_poly([(0.44, 0.1), (0.44, 0.82)]) + _arc(0.54, 0.82, 0.1, 0.08, pi, 0.15 * pi, 10)],
        ],
        "m": [
            [_poly([(0.14, 0.36), (0.14, 0.86)]) + _arc(0.32, 0.48, 0.18, 0.14, pi, 0, 12) + _poly([(0.5, 0.86), (0.5, 0.48)]) + _arc(0.68, 0.48, 0.18, 0.14, pi, 0, 12) + _poly([(0.86, 0.86)])],
        ],
        "n": [
            [_poly([(0.22, 0.25), (0.22, 0.85)]) + _arc(0.5, 0.45, 0.26, 0.2, pi, 0, 14) + _poly([(0.76, 0.45), (0.76, 0.85)])],
        ],
        "o": [
            [_arc(0.5, 0.56, 0.26, 0.24, -pi / 2, 1.5 * pi, 28)],
        ],
        "p": [
            [_poly([(0.26, 0.32), (0.26, 0.94)]), _arc(0.52, 0.5, 0.26, 0.22, pi, -pi, 22)],
        ],
        "q": [
            [_arc(0.46, 0.46, 0.24, 0.22, 0.0, 2 * pi, 20), _poly([(0.7, 0.26), (0.7, 0.92), (0.84, 0.8)])],
        ],
        "r": [
            [_poly([(0.26, 0.32), (0.26, 0.86)]), _poly([(0.26, 0.48)]) + _arc(0.52, 0.44, 0.24, 0.14, pi, -0.15 * pi, 14)],
        ],
        "s": [
            [_arc(0.52, 0.38, 0.22, 0.14, -0.2 * pi, -1.5 * pi, 16) + _arc(0.48, 0.68, 0.24, 0.16, -0.5 * pi, 0.85 * pi, 18)],
        ],
        "t": [
            [_poly([(0.5, 0.14), (0.5, 0.82)]) + _arc(0.62, 0.8, 0.12, 0.08, pi, 0.2 * pi, 10), _poly([(0.26, 0.38), (0.74, 0.38)])],
        ],
        "u": [
            [_poly([(0.22, 0.3), (0.22, 0.68)]) + _arc(0.5, 0.68, 0.28, 0.2, pi, 0, 14) + _poly([(0.78, 0.3), (0.78, 0.86)])],
        ],
        "v": [
            [_poly([(0.18, 0.28), (0.5, 0.86), (0.82, 0.28)])],
        ],
        "w": [
            [_poly([(0.12, 0.32), (0.3, 0.84), (0.5, 0.46), (0.7, 0.84), (0.88, 0.32)])],
        ],
        "x": [
            [_poly([(0.2, 0.22), (0.8, 0.85)]), _poly([(0.8, 0.22), (0.2, 0.85)])],
            [_poly([(0.2, 0.22), (0.8, 0.85)]), _poly([(0.2, 0.85), (0.8, 0.22)])],
        ],
        "y": [
            [_poly([(0.2, 0.2), (0.5, 0.56)]), _poly([(0.8, 0.2), (0.34, 0.95)])],
            [_poly([(0.22, 0.2), (0.48, 0.58), (0.78, 0.2)]), _poly([(0.65, 0.35), (0.34, 0.95)])],
        ],
        "z": [
            [_poly([(0.2, 0.22), (0.8, 0.22), (0.2, 0.84), (0.82, 0.84)])],
        ],
        "A": [
            [_poly([(0.18, 0.88), (0.5, 0.12), (0.82, 0.88)]), _poly([(0.3, 0.58), (0.7, 0.58)])],
        ],
        "B": [
            [_poly([(0.24, 0.12), (0.24, 0.88)]), _poly([(0.24, 0.12)]) + _arc(0.48, 0.3, 0.24, 0.18, -pi / 2, pi / 2, 16) + _poly([(0.24, 0.48)]) + _arc(0.52, 0.68, 0.28, 0.2, -pi / 2, pi / 2, 16) + _poly([(0.24, 0.88)])],
        ],
        "C": [
            [_arc(0.56, 0.5, 0.34, 0.38, -0.25 * pi, -1.75 * pi, 28)],
        ],
        "D": [
            [_poly([(0.24, 0.12), (0.24, 0.88)]), _poly([(0.24, 0.12)]) + _arc(0.42, 0.5, 0.42, 0.38, -pi / 2, pi / 2, 24) + _poly([(0.24, 0.88)])],
        ],
        "E": [
            [_poly([(0.76, 0.14), (0.24, 0.14), (0.24, 0.86), (0.78, 0.86)]), _poly([(0.24, 0.5), (0.68, 0.5)])],
        ],
        "F": [
            [_poly([(0.76, 0.14), (0.24, 0.14), (0.24, 0.88)]), _poly([(0.24, 0.5), (0.68, 0.5)])],
        ],
        "G": [
            [_arc(0.54, 0.5, 0.34, 0.36, -0.2 * pi, -1.9 * pi, 28) + _poly([(0.86, 0.54), (0.56, 0.54)])],
        ],
        "H": [
            [_poly([(0.22, 0.14), (0.22, 0.88)]), _poly([(0.78, 0.14), (0.78, 0.88)]), _poly([(0.22, 0.5), (0.78, 0.5)])],
        ],
        "I": [
            [_poly([(0.3, 0.14), (0.7, 0.14)]), _poly([(0.5, 0.14), (0.5, 0.86)]), _poly([(0.3, 0.86), (0.7, 0.86)])],
        ],
        "L": [
            [_poly([(0.26, 0.14), (0.26, 0.86), (0.78, 0.86)])],
        ],
        "M": [
            [_poly([(0.16, 0.86), (0.22, 0.16), (0.5, 0.58), (0.78, 0.16), (0.84, 0.86)])],
        ],
        "N": [
            [_poly([(0.22, 0.86), (0.22, 0.16), (0.78, 0.86), (0.78, 0.16)])],
        ],
        "P": [
            [_poly([(0.26, 0.14), (0.26, 0.88)]), _poly([(0.26, 0.14)]) + _arc(0.5, 0.32, 0.26, 0.18, -pi / 2, pi / 2, 18) + _poly([(0.26, 0.5)])],
        ],
        "Q": [
            [_arc(0.5, 0.48, 0.32, 0.36, -pi / 2, 1.5 * pi, 28), _poly([(0.58, 0.62), (0.86, 0.92)])],
        ],
        "R": [
            [_poly([(0.24, 0.14), (0.24, 0.88)]), _poly([(0.24, 0.14)]) + _arc(0.48, 0.32, 0.26, 0.18, -pi / 2, pi / 2, 16) + _poly([(0.24, 0.5), (0.78, 0.88)])],
        ],
        "S": [
            [_arc(0.52, 0.32, 0.26, 0.18, -0.15 * pi, -1.5 * pi, 18) + _arc(0.48, 0.68, 0.28, 0.18, -0.5 * pi, 0.9 * pi, 18)],
        ],
        "T": [
            [_poly([(0.18, 0.16), (0.82, 0.16)]), _poly([(0.5, 0.16), (0.5, 0.88)])],
        ],
        "V": [
            [_poly([(0.18, 0.16), (0.5, 0.86), (0.82, 0.16)])],
        ],
        "X": [
            [_poly([(0.2, 0.16), (0.8, 0.86)]), _poly([(0.2, 0.86), (0.8, 0.16)])],
        ],
        "Y": [
            [_poly([(0.2, 0.16), (0.5, 0.52), (0.8, 0.16)]), _poly([(0.5, 0.52), (0.5, 0.88)])],
        ],
        "Z": [
            [_poly([(0.2, 0.16), (0.8, 0.16), (0.2, 0.86), (0.82, 0.86)])],
        ],
        "+": [
            [_poly([(0.15, 0.5), (0.85, 0.5)]), _poly([(0.5, 0.15), (0.5, 0.85)])],
            [_poly([(0.5, 0.15), (0.5, 0.85)]), _poly([(0.15, 0.5), (0.85, 0.5)])],
        ],
        "-": [
            [_poly([(0.12, 0.5), (0.88, 0.5)])],
            [_poly([(0.88, 0.5), (0.12, 0.5)])],
        ],
        "±": [
            [_poly([(0.2, 0.36), (0.8, 0.36)]), _poly([(0.5, 0.12), (0.5, 0.62)]), _poly([(0.2, 0.84), (0.8, 0.84)])],
        ],
        "×": [
            [_poly([(0.26, 0.28), (0.74, 0.72)]), _poly([(0.74, 0.28), (0.26, 0.72)]), _poly([(0.48, 0.5), (0.52, 0.5)])],
        ],
        "=": [
            [_poly([(0.14, 0.36), (0.86, 0.36)]), _poly([(0.14, 0.64), (0.86, 0.64)])],
        ],
        "/": [
            [_poly([(0.78, 0.1), (0.22, 0.9)])],
            [_poly([(0.22, 0.9), (0.78, 0.1)])],
        ],
        "<": [
            [_poly([(0.78, 0.18), (0.2, 0.5), (0.78, 0.82)])],
        ],
        ">": [
            [_poly([(0.22, 0.18), (0.8, 0.5), (0.22, 0.82)])],
        ],
        "(": [
            [_arc(0.75, 0.5, 0.4, 0.45, pi * 0.7, pi * 1.3, 24)],
        ],
        ")": [
            [_arc(0.25, 0.5, 0.4, 0.45, -pi * 0.3, pi * 0.3, 24)],
        ],
        "{": [
            [_poly([(0.72, 0.1), (0.45, 0.18), (0.45, 0.42), (0.26, 0.5), (0.45, 0.58), (0.45, 0.82), (0.72, 0.9)])],
        ],
        "}": [
            [_poly([(0.28, 0.1), (0.55, 0.18), (0.55, 0.42), (0.74, 0.5), (0.55, 0.58), (0.55, 0.82), (0.28, 0.9)])],
        ],
        "∑": [
            [_poly([(0.82, 0.14), (0.2, 0.14), (0.56, 0.5), (0.2, 0.86), (0.82, 0.86)])],
        ],
        "∏": [
            [_poly([(0.18, 0.16), (0.82, 0.16)]), _poly([(0.32, 0.16), (0.32, 0.88)]), _poly([(0.68, 0.16), (0.68, 0.88)])],
        ],
        "∫": [
            [_arc(0.68, 0.22, 0.16, 0.14, 0.0, -pi, 10) + _poly([(0.52, 0.22), (0.48, 0.78)]) + _arc(0.32, 0.78, 0.16, 0.14, 0.0, pi, 10)],
        ],
        "∂": [
            [_arc(0.5, 0.3, 0.24, 0.18, pi, -pi * 0.1, 14) + _arc(0.48, 0.68, 0.26, 0.22, -pi * 0.1, 1.8 * pi, 22)],
        ],
        "∇": [
            [_poly([(0.18, 0.18), (0.82, 0.18), (0.5, 0.86), (0.18, 0.18)])],
            [_poly([(0.82, 0.18), (0.18, 0.18), (0.5, 0.86), (0.82, 0.18)])],
        ],
        "∞": [
            [_arc(0.3, 0.5, 0.22, 0.22, 0, 2 * pi, 20) + _arc(0.7, 0.5, 0.22, 0.22, pi, -pi, 20)],
        ],
        "≤": [
            [_poly([(0.78, 0.14), (0.2, 0.42), (0.78, 0.68)]), _poly([(0.2, 0.84), (0.8, 0.84)])],
        ],
        "≥": [
            [_poly([(0.22, 0.14), (0.8, 0.42), (0.22, 0.68)]), _poly([(0.2, 0.84), (0.8, 0.84)])],
        ],
        "≠": [
            [_poly([(0.16, 0.38), (0.84, 0.38)]), _poly([(0.16, 0.62), (0.84, 0.62)]), _poly([(0.7, 0.16), (0.3, 0.84)])],
        ],
        "≈": [
            [
                _arc(0.34, 0.36, 0.18, 0.1, pi, 0, 10) + _arc(0.68, 0.36, 0.18, 0.1, pi, 2 * pi, 10),
                _arc(0.34, 0.64, 0.18, 0.1, pi, 0, 10) + _arc(0.68, 0.64, 0.18, 0.1, pi, 2 * pi, 10),
            ],
        ],
        "→": [
            [_poly([(0.12, 0.5), (0.86, 0.5)]), _poly([(0.62, 0.28), (0.88, 0.5), (0.62, 0.72)])],
            [_poly([(0.12, 0.5), (0.86, 0.5), (0.62, 0.28)]), _poly([(0.86, 0.5), (0.62, 0.72)])],
        ],
        "√": [
            [_poly([(0.12, 0.58), (0.28, 0.86), (0.5, 0.18), (0.9, 0.18)])],
        ],
        "π": [
            [_poly([(0.15, 0.25), (0.85, 0.25)]), _poly([(0.35, 0.25), (0.32, 0.85)]), _poly([(0.65, 0.25), (0.68, 0.85)])],
        ],
        "α": [
            [_arc(0.4, 0.5, 0.24, 0.24, -pi * 0.2, pi * 1.4, 22) + _poly([(0.58, 0.3), (0.84, 0.76)])],
        ],
        "β": [
            [_poly([(0.3, 0.9), (0.3, 0.16)]) + _arc(0.48, 0.3, 0.18, 0.14, pi, 0.4 * pi, 14) + _arc(0.5, 0.64, 0.22, 0.18, -0.4 * pi, pi, 16)],
        ],
        "γ": [
            [_poly([(0.2, 0.26), (0.5, 0.64), (0.78, 0.26)]), _poly([(0.52, 0.64), (0.44, 0.94)])],
        ],
        "θ": [
            [_arc(0.5, 0.5, 0.28, 0.42, 0, 2 * pi, 28), _poly([(0.22, 0.5), (0.78, 0.5)])],
        ],
        "λ": [
            [_poly([(0.26, 0.14), (0.78, 0.86)]), _poly([(0.52, 0.5), (0.22, 0.86)])],
        ],
        "μ": [
            [_poly([(0.24, 0.92), (0.24, 0.26)]), _arc(0.48, 0.58, 0.24, 0.18, pi, 0, 14) + _poly([(0.72, 0.26), (0.72, 0.78), (0.84, 0.74)])],
        ],
        "σ": [
            [_arc(0.42, 0.56, 0.22, 0.22, 0, 2 * pi, 22), _poly([(0.44, 0.34), (0.86, 0.34)])],
        ],
        "φ": [
            [_arc(0.5, 0.5, 0.28, 0.24, 0, 2 * pi, 24), _poly([(0.56, 0.12), (0.44, 0.88)])],
        ],
        "ψ": [
            [_poly([(0.2, 0.26), (0.26, 0.62)]) + _arc(0.5, 0.58, 0.24, 0.16, pi, 0, 14) + _poly([(0.74, 0.62), (0.8, 0.26)]), _poly([(0.5, 0.12), (0.5, 0.9)])],
        ],
        "ω": [
            [_arc(0.32, 0.58, 0.18, 0.22, pi * 0.9, -0.1 * pi, 14) + _arc(0.68, 0.58, 0.18, 0.22, pi * 1.1, 0.1 * pi, 14)],
        ],
        "Δ": [
            [_poly([(0.5, 0.14), (0.16, 0.84), (0.84, 0.84), (0.5, 0.14)])],
            [_poly([(0.16, 0.84), (0.84, 0.84), (0.5, 0.14), (0.16, 0.84)])],
        ],
        "ħ": [
            [_poly([(0.24, 0.12), (0.24, 0.88)]), _poly([(0.24, 0.54)]) + _arc(0.5, 0.54, 0.26, 0.16, pi, 0, 12) + _poly([(0.76, 0.88)]), _poly([(0.14, 0.3), (0.54, 0.22)])],
        ],
    }
    return t[symbol]


def synthesize_stroke_sample(
    symbol: str,
    rng: np.random.Generator,
    noisy: bool = True,
) -> list[tuple[float, float, int]]:
    """Synthesizes an augmented `(x, y, pen_down)` point sequence for `symbol`."""
    variants = canonical_templates(symbol)
    template = variants[int(rng.integers(0, len(variants)))]

    angle = float(rng.uniform(-0.16, 0.16)) if noisy else 0.0
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    sx = float(rng.uniform(0.82, 1.22)) if noisy else 1.0
    sy = float(rng.uniform(0.82, 1.22)) if noisy else 1.0
    tx = float(rng.uniform(-40.0, 40.0)) if noisy else 0.0
    ty = float(rng.uniform(-40.0, 40.0)) if noisy else 0.0
    base_scale = float(rng.uniform(40.0, 260.0)) if noisy else 100.0

    points: list[tuple[float, float, int]] = []
    for stroke in template:
        pts = _resample_polyline(np.asarray(stroke, dtype=np.float64), 24)
        for i, (px, py) in enumerate(pts):
            dx = (px - 0.5) * sx
            dy = (py - 0.5) * sy
            rx = dx * cos_a - dy * sin_a
            ry = dx * sin_a + dy * cos_a
            if noisy:
                rx += float(rng.normal(0.0, 0.018))
                ry += float(rng.normal(0.0, 0.018))
            x = (rx + 0.5) * base_scale + tx
            y = (ry + 0.5) * base_scale + ty
            pen_down = 0 if i == len(pts) - 1 else 1
            points.append((x, y, pen_down))
    return points
