"""Train matched control and augmented runs without modifying the app weights."""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import BEST, DATA, NAMES, ROOT, write_json

REPORT = ROOT / 'reports/nir_extension_20261203'
RUNS = ROOT / 'results/nir_extension_20261203'
START = RUNS / 'shared_start.pt'
TRAIN = dict(epochs=6, imgsz=640, batch=16, seed=42, deterministic=True, amp=True,
             device=0, optimizer='AdamW', lr0=.0001, lrf=.1, cos_lr=True,
             warmup_epochs=1, mosaic=0., patience=0, workers=4, plots=True)


def train(arm):
    from ultralytics import YOLO

    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / arm
    if out.exists():
        raise FileExistsError(out)
    if arm == 'control' and not START.exists():
        shutil.copy2(BEST, START)
    if not START.is_file():
        raise FileNotFoundError(START)
    data = DATA if arm == 'control' else ROOT / 'data/nir_extension_20261203/expanded.yaml'
    if not data.is_file():
        raise FileNotFoundError(data)
    report = {
        'status': 'training', 'settings': TRAIN, 'data': str(data.relative_to(ROOT)),
        'start_sha256': hashlib.sha256(START.read_bytes()).hexdigest(),
        'best_selection': 'select on unchanged HomeObjects-3K validation; test after selection',
    }
    output = REPORT / f'{arm}_training.json'
    write_json(output, report)
    started = time.monotonic()
    YOLO(str(START)).train(data=str(data), **TRAIN, project=str(RUNS), name=arm, exist_ok=False)
    weights = out / 'weights' / 'best.pt'
    if not weights.is_file():
        raise FileNotFoundError(weights)
    write_json(output, {**report, 'status': 'complete', 'seconds': round(time.monotonic() - started, 1),
                        'best_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
                        'best': str(weights.relative_to(ROOT))})


def scores(metrics):
    return {
        'mAP50': float(metrics.box.map50), 'mAP50_95': float(metrics.box.map),
        'precision': float(metrics.box.mp), 'recall': float(metrics.box.mr),
        'per_class': {
            NAMES[int(class_id)]: {'AP50': float(ap50), 'AP50_95': float(ap)}
            for class_id, ap50, ap in zip(metrics.box.ap_class_index, metrics.box.ap50, metrics.box.ap, strict=True)
        },
    }


def evaluate():
    from ultralytics import YOLO

    output = REPORT / 'homeobjects_comparison.json'
    report = {}
    for arm in ('control', 'expanded'):
        state = json.loads((REPORT / f'{arm}_training.json').read_text(encoding='utf-8'))
        if state['status'] != 'complete':
            raise RuntimeError(f'Training not complete for {arm}')
        model = YOLO(str(ROOT / state['best']))
        report[arm] = {}
        for split in ('val', 'test'):
            result = model.val(data=str(DATA), split=split, imgsz=640, batch=16,
                               device=0, workers=2, project=str(RUNS), name=f'{arm}_{split}', plots=True)
            report[arm][split] = scores(result)
            print(arm, split, result.box.map, flush=True)
            write_json(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('control', 'expanded', 'evaluate'))
    args = parser.parse_args()
    if args.action == 'evaluate':
        evaluate()
    else:
        train(args.action)


if __name__ == '__main__':
    main()
