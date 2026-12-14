"""Shared paths and labels; all writable application state stays in the project."""
import os
from pathlib import Path

import sys
ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
NAMES = ["bed", "sofa", "chair", "table", "wardrobe"]
RUSSIAN = {"bed": "Кровать", "sofa": "Диван", "chair": "Стул", "table": "Стол", "wardrobe": "Платяной шкаф"}
COLORS = [(96, 165, 250), (167, 139, 250), (52, 211, 153), (251, 191, 36), (251, 113, 133)]
BEST = ROOT / "models" / "control.onnx"
DATA = ROOT / "configs" / "furniture.yaml"

def write_json(path, data):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
