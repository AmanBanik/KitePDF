"""One-command offline exporter for KitePDF ML Lab models and parity fixtures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ML_LAB_DIR = Path(__file__).resolve().parent
if str(ML_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(ML_LAB_DIR))

from fetch_ocr_model import build_ocr_fixture  # noqa: E402
from train_stroke_cnn import train_and_export  # noqa: E402


def main() -> int:
    models_dir = ML_LAB_DIR.parent / "assets" / "models"
    stroke_summary = train_and_export(models_dir)
    ocr_fixture_summary = build_ocr_fixture(models_dir)
    print(
        json.dumps(
            {
                "models_dir": str(models_dir),
                "stroke_math_snap": stroke_summary,
                "ocr_fixture": ocr_fixture_summary,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
