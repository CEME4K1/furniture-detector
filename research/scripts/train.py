"""Fine-tune, select by validation, evaluate the held-out test set, publish weights."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import ROOT, DATA, BEST, NAMES, write_json
import argparse
import datetime
import hashlib
import json
import os
import shutil
import time
import traceback

STATUS = ROOT / "reports/training_status.json"
STOP = ROOT / "runtime/STOP_TRAINING"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", default="furniture_yolo11n_v1")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    # Any auxiliary weights downloaded by the framework also stay with the models.
    os.chdir(ROOT / "models/pretrained")
    import torch
    from ultralytics import YOLO, settings
    settings.update({"datasets_dir": str(ROOT / "data"), "weights_dir": str(ROOT / "models/pretrained"), "runs_dir": str(ROOT / "results"), "sync": False})
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Refusing an unexpectedly slow CPU training run.")
    if STOP.exists():
        raise RuntimeError("STOP_TRAINING is present. Remove this marker before starting a new run.")
    started = time.time()
    status = {"state": "training", "started": datetime.datetime.now().astimezone().isoformat(), "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "epochs_requested": args.epochs}
    write_json(STATUS, status)
    def epoch_done(trainer):
        status.update({"epoch": min(trainer.epoch + 1, trainer.epochs), "epochs_requested": trainer.epochs, "elapsed_seconds": round(time.time()-started), "metrics": {k: float(v) for k,v in trainer.metrics.items()}, "run": str(trainer.save_dir)})
        if STOP.exists():
            trainer.stop = True
            status["stop_requested"] = True
        write_json(STATUS, status)
        print("NIR_STATUS " + json.dumps(status), flush=True)
    if not args.resume and (ROOT / "results" / args.name).exists():
        raise RuntimeError("Run already exists. Use --resume or a new --name; existing results are preserved.")
    model = YOLO(str(args.resume or ROOT / "models/pretrained/yolo11n.pt"))
    model.add_callback("on_fit_epoch_end", epoch_done)
    if args.resume:
        model.train(resume=True)
    else:
        model.train(data=str(DATA), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                    device=0, workers=4, cache=False, amp=True, seed=42, deterministic=True,
                    optimizer="AdamW", lr0=0.001, patience=6, close_mosaic=5,
                    project=str(ROOT / "results"), name=args.name, exist_ok=False,
                    plots=True, save=True, save_period=5, verbose=False)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError("Training produced no best checkpoint")
    status["state"] = "evaluating_test"
    write_json(STATUS, status)
    final = YOLO(str(best))
    metrics = final.val(data=str(DATA), split="test", imgsz=args.imgsz, batch=args.batch,
                        device=0, workers=2, plots=True, project=str(ROOT / "results"),
                        name=args.name + "_test", exist_ok=False, verbose=False)
    shutil.copy2(best, BEST)
    classes = []
    for i, name in enumerate(NAMES):
        classes.append({"class": name, "precision": float(metrics.box.p[i]), "recall": float(metrics.box.r[i]), "mAP50": float(metrics.box.ap50[i]), "mAP50_95": float(metrics.box.ap[i])})
    report = {"model": "YOLO11n", "classes": NAMES, "weights": str(BEST.relative_to(ROOT)), "weights_sha256": hashlib.sha256(BEST.read_bytes()).hexdigest(), "selection": "best validation fitness; test is not used for checkpoint selection", "test": {k: float(v) for k,v in metrics.results_dict.items()}, "per_class": classes, "speed_ms": metrics.speed, "run": str(best.parent.parent.relative_to(ROOT)), "epochs_completed": status.get("epoch"), "elapsed_seconds": round(time.time()-started), "device": torch.cuda.get_device_name(0)}
    write_json(ROOT / "reports/model_metrics.json", report)
    status.update({"state": "completed", "elapsed_seconds": round(time.time()-started), "weights": str(BEST)})
    write_json(STATUS, status)
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        previous = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
        previous.update({"state": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", "error": str(exc)})
        write_json(STATUS, previous)
        traceback.print_exc()
        sys.exit(1)
