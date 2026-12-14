"""Shared paths and labels; all writable application state stays in the project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runtime" / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runtime" / "matplotlib"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "runtime" / "torch"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts.warning=false")
for variable in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR", "TORCH_HOME"):
    Path(os.environ[variable]).mkdir(parents=True, exist_ok=True)
NAMES = ["bed", "sofa", "chair", "table", "wardrobe"]
RUSSIAN = {"bed": "Кровать", "sofa": "Диван", "chair": "Стул", "table": "Стол", "wardrobe": "Платяной шкаф"}
COLORS = [(96, 165, 250), (167, 139, 250), (52, 211, 153), (251, 191, 36), (251, 113, 133)]
BEST = ROOT / "models" / "furniture_best.pt"
DATA = ROOT / "configs" / "furniture.yaml"

def write_json(path, data):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
