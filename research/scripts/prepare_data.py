"""Validate, group visual duplicates, and prepare a reproducible furniture dataset."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import ROOT, NAMES, DATA, write_json
import hashlib
import random
import shutil
import zipfile
from collections import Counter
from PIL import Image, ImageOps
import yaml

SOURCE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/homeobjects-3K.zip"
CLASS_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 7: 4}

def parse_labels(text):
    output = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid detection label: {line}")
        raw = float(parts[0])
        if not raw.is_integer() or not 0 <= raw < 12:
            raise ValueError(f"Invalid class: {line}")
        cls = int(raw)
        coords = list(map(float, parts[1:]))
        if not all(0 <= v <= 1 for v in coords) or coords[2] <= 0 or coords[3] <= 0:
            raise ValueError(f"Invalid coordinates: {line}")
        if cls in CLASS_MAP:
            output.append((CLASS_MAP[cls], *coords))
    return output

def dhash(image):
    pixels = list(image.convert("L").resize((9, 8)).getdata())
    result = 0
    for y in range(8):
        for x in range(8):
            result = (result << 1) | (pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return result

def main():
    archive = ROOT / "data/downloads/homeobjects-3K.zip"
    raw = ROOT / "data/raw"
    target = ROOT / "data/furniture"
    if DATA.exists() or target.exists():
        raise SystemExit("Prepared data already exists; preserving it. Use a new dataset version for changes.")
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            resolved = (raw / item.filename).resolve()
            if not resolved.is_relative_to(raw.resolve()):
                raise ValueError("Archive member outside extraction directory")
        z.extractall(raw)
    rows, invalid = [], []
    for path in sorted(raw.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"} or "images" not in path.parts:
            continue
        parts = list(path.parts)
        parts[parts.index("images")] = "labels"
        label = Path(*parts).with_suffix(".txt")
        try:
            # Missing labels are not silently treated as verified negative examples.
            labels = parse_labels(label.read_text(encoding="utf-8"))
            with Image.open(path) as im:
                im.load()
                if im.getexif().get(274, 1) != 1:
                    raise ValueError("EXIF rotation needs a label-coordinate review")
                visual_hash = dhash(im)
                pixel_hash = hashlib.sha256(im.convert("RGB").tobytes() + str(im.size).encode()).hexdigest()
                size = im.size
            rows.append({"path": path, "labels": labels, "dhash": visual_hash, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "pixels": pixel_hash, "size": size})
        except Exception as exc:
            invalid.append({"file": str(path.relative_to(ROOT)), "error": str(exc)})
    if len(rows) < 100:
        raise RuntimeError(f"Only {len(rows)} valid images found; inspect archive layout")
    parent = list(range(len(rows)))
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, row in enumerate(rows):
        for j in range(i):
            if row["pixels"] == rows[j]["pixels"] or (row["dhash"] ^ rows[j]["dhash"]).bit_count() <= 4:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    groups = list(groups.values())
    random.Random(42).shuffle(groups)
    split_rows = {"train": [], "val": [], "test": []}
    # Whole duplicate groups remain in one split. Assignment uses image counts.
    for group in groups:
        if len(split_rows["test"]) < len(rows) * .10:
            split = "test"
        elif len(split_rows["val"]) < len(rows) * .15:
            split = "val"
        else:
            split = "train"
        split_rows[split].extend(group)
    manifest, counts = [], {}
    for split, indices in split_rows.items():
        for kind in ("images", "labels"):
            (target / kind / split).mkdir(parents=True, exist_ok=True)
        count = Counter()
        for index in indices:
            row = rows[index]
            name = f"{index:05d}_{row['path'].stem}"
            destination = target / "images" / split / (name + row["path"].suffix.lower())
            shutil.copy2(row["path"], destination)
            (target / "labels" / split / (name + ".txt")).write_text("\n".join(f"{c} {x:.7f} {y:.7f} {w:.7f} {h:.7f}" for c,x,y,w,h in row["labels"]), encoding="utf-8")
            count.update(NAMES[label[0]] for label in row["labels"])
            manifest.append({"source": str(row["path"].relative_to(ROOT)), "image": str(destination.relative_to(ROOT)), "split": split, "group": find(index), "sha256": row["sha256"], "objects": len(row["labels"])})
        if any(count[name] == 0 for name in NAMES):
            raise RuntimeError(f"Missing class in {split}: {count}")
        counts[split] = {"images": len(indices), "objects": dict(count), "background_images": sum(not rows[i]["labels"] for i in indices)}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(yaml.safe_dump({"path": target.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "names": dict(enumerate(NAMES))}, sort_keys=False), encoding="utf-8")
    report = {"source": SOURCE, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "seed": 42, "classes": NAMES, "splits": counts, "duplicate_groups": sum(len(g)>1 for g in groups), "largest_group": max(map(len, groups)), "rejected": invalid, "limitation": "Pixel and dHash grouping reduces duplicate leakage; it does not establish scene-level independence or prove absence of pretraining overlap."}
    write_json(ROOT / "reports/dataset.json", report)
    write_json(ROOT / "reports/dataset_manifest.json", manifest)
    print(report, flush=True)

if __name__ == "__main__":
    main()
