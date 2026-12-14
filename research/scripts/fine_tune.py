"""Continue learning from trained weights; validate before replacing the active model."""
import argparse
import contextlib
import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import ROOT, BEST, DATA, NAMES, write_json

STATUS = ROOT / "reports/training_status.json"
STOP = ROOT / "runtime/STOP_TRAINING"
LOCK = ROOT / "runtime/training.lock"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def decide_promotion(baseline, candidate, min_gain=.002, max_class_drop=.03):
    """Use validation only; reject a mean gain purchased by a large class regression."""
    gain = candidate["mAP50_95"] - baseline["mAP50_95"]
    drops = {name: baseline["per_class"][name]["mAP50_95"] - candidate["per_class"][name]["mAP50_95"] for name in NAMES}
    return {"promote": gain >= min_gain and max(drops.values()) <= max_class_drop,
            "validation_gain": gain, "per_class_drops": drops,
            "min_gain": min_gain, "max_class_drop": max_class_drop,
            "selection_data": "validation only; test metrics never enter this decision"}

def pack_metrics(metrics):
    classes = {}
    positions = {int(cls): pos for pos, cls in enumerate(metrics.box.ap_class_index)}
    for cls, name in enumerate(NAMES):
        if cls not in positions:
            raise RuntimeError(f"No ground-truth class in evaluation: {name}")
        pos = positions[cls]
        classes[name] = {"precision": float(metrics.box.p[pos]), "recall": float(metrics.box.r[pos]),
                         "mAP50": float(metrics.box.ap50[pos]), "mAP50_95": float(metrics.box.ap[pos])}
    return {"mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
            "results": {k: float(v) for k,v in metrics.results_dict.items()},
            "per_class": classes, "speed_ms": {k: float(v) for k,v in metrics.speed.items()}}

@contextlib.contextmanager
def training_lock():
    import psutil
    if LOCK.exists():
        old = json.loads(LOCK.read_text(encoding="utf-8"))
        if psutil.pid_exists(old["pid"]):
            raise RuntimeError(f"Training is already running, PID {old['pid']}")
        # Only remove the known stale lock, never checkpoints or other state.
        LOCK.unlink()
    with LOCK.open("x", encoding="utf-8") as handle:
        json.dump({"pid": os.getpid()}, handle)
    try:
        yield
    finally:
        if LOCK.exists():
            LOCK.unlink()

def run(args):
    import torch
    from ultralytics import YOLO, settings
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to start a long CPU training job")
    if STOP.exists():
        raise RuntimeError("Remove runtime/STOP_TRAINING before starting training")
    settings.update({"datasets_dir": str(ROOT/"data"), "weights_dir": str(ROOT/"models/pretrained"), "runs_dir": str(ROOT/"results"), "sync": False})
    started = time.time()
    name = args.name
    resume = args.resume.resolve() if args.resume else None
    if resume:
        name = resume.parent.parent.name
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Experiment name must contain only letters, numbers, underscores or hyphens")
    report_dir = ROOT/"reports/experiments"/name
    run_dir = ROOT/"results"/name
    if not resume and (report_dir.exists() or run_dir.exists()):
        raise RuntimeError("Experiment already exists; use a new --name or --resume")
    if resume:
        metadata = json.loads((report_dir/"experiment.json").read_text(encoding="utf-8"))
        if metadata.get("completed"):
            raise RuntimeError("This experiment is completed; start a new fine-tuning run instead of resume")
        baseline_weights = ROOT/metadata["baseline_weights"]
        source = ROOT/metadata["starting_weights"]
        baseline = json.loads((report_dir/"baseline_validation.json").read_text(encoding="utf-8"))
        args.imgsz, args.batch = metadata["imgsz"], metadata["batch"]
    else:
        source = args.weights.resolve()
        if not source.is_file() or not BEST.is_file():
            raise FileNotFoundError("Starting and active model weights are required")
        report_dir.mkdir(parents=True)
        snapshots = ROOT/"models/archive"/name
        snapshots.mkdir(parents=True)
        baseline_weights = snapshots/"previous_active.pt"
        shutil.copy2(BEST, baseline_weights)
        frozen_source = snapshots/"starting_weights.pt"
        shutil.copy2(source, frozen_source)
        source = frozen_source
        for filename in ("model_metrics.json", "training_status.json", "app_verification.json", "cpu_verification.json", "environment.json"):
            original = ROOT/"reports"/filename
            if original.exists():
                shutil.copy2(original, report_dir/("previous_"+filename))
        for filename in ("EXPERIMENT_REPORT.md",):
            original = ROOT/"docs"/filename
            if original.exists():
                shutil.copy2(original, report_dir/("previous_"+filename))
        shutil.copy2(__file__, report_dir/"fine_tune_source.py")
        metadata = {"name": name, "started": datetime.datetime.now().astimezone().isoformat(),
            "baseline_weights": str(baseline_weights.relative_to(ROOT)), "baseline_sha256": sha(baseline_weights),
            "starting_weights": str(source.relative_to(ROOT)), "starting_sha256": sha(source),
            "dataset_manifest_sha256": sha(ROOT/"reports/dataset_manifest.json"),
            "epochs_requested": args.epochs, "batch": args.batch, "imgsz": args.imgsz,
            "lr0": args.lr0, "patience": args.patience, "promotion_rule": {"min_gain": .002, "max_class_drop": .03}}
        write_json(report_dir/"experiment.json", metadata)
        baseline = None
    if sha(ROOT/"reports/dataset_manifest.json") != metadata["dataset_manifest_sha256"]:
        raise RuntimeError("Dataset manifest changed since this experiment started")
    status = {"state": "baseline_validation", "experiment": name, "started": metadata["started"],
              "device": torch.cuda.get_device_name(0), "epochs_requested": metadata["epochs_requested"]}
    def update(**fields):
        status.update(fields)
        status["elapsed_seconds_this_session"] = round(time.time()-started)
        write_json(STATUS, status)
        write_json(report_dir/"status.json", status)
    update()
    os.chdir(ROOT/"models/pretrained")
    def evaluate(weights, split, suffix):
        model = YOLO(str(weights))
        if list(model.names.values()) != NAMES:
            raise RuntimeError("Model class names differ from this project's five classes")
        metrics = model.val(data=str(DATA), split=split, imgsz=args.imgsz, batch=args.batch,
            device=0, workers=2, plots=True, project=str(run_dir.parent), name=name+suffix,
            exist_ok=False, verbose=False)
        return pack_metrics(metrics)
    if baseline is None:
        baseline = evaluate(baseline_weights, "val", "_baseline_val")
        write_json(report_dir/"baseline_validation.json", baseline)
    def epoch_done(trainer):
        update(state="training", epoch=min(trainer.epoch+1, trainer.epochs), epochs_requested=trainer.epochs,
               metrics={k:float(v) for k,v in trainer.metrics.items()}, run=str(trainer.save_dir))
        if STOP.exists():
            trainer.stop = True
            update(stop_requested=True)
        print("NIR_STATUS "+json.dumps(status),flush=True)
    update(state="training")
    model = YOLO(str(resume or source))
    model.add_callback("on_fit_epoch_end",epoch_done)
    if resume:
        model.train(resume=True)
    else:
        model.train(data=str(DATA), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
            device=0, workers=4, cache=False, amp=True, seed=42, deterministic=True,
            optimizer="AdamW", lr0=args.lr0, lrf=.1, cos_lr=True, warmup_epochs=2,
            patience=args.patience, mosaic=.25, close_mosaic=5,
            project=str(ROOT/"results"), name=name, exist_ok=False,
            plots=True, save=True, save_period=5, verbose=False)
    candidate_weights = Path(model.trainer.best)
    with (Path(model.trainer.save_dir)/"results.csv").open(encoding="utf-8") as stream:
        epochs = max(int(row["epoch"].strip()) for row in csv.DictReader(stream))
    update(state="candidate_validation",epoch=epochs)
    candidate = evaluate(candidate_weights,"val","_candidate_val")
    write_json(report_dir/"candidate_validation.json",candidate)
    decision = decide_promotion(baseline,candidate)
    write_json(report_dir/"promotion_decision.json",decision)
    test = None
    if decision["promote"]:
        # Decision is already saved; the test result cannot change it.
        update(state="evaluating_test")
        test = evaluate(candidate_weights,"test","_test")
        write_json(report_dir/"candidate_test.json",test)
        if sha(BEST) != metadata["baseline_sha256"]:
            raise RuntimeError("Active model changed during training; refusing to overwrite it")
        temporary = BEST.with_suffix(".new.pt")
        shutil.copy2(candidate_weights,temporary)
        temporary.replace(BEST)
        active = {"model":"YOLO11n", "classes":NAMES, "weights":str(BEST.relative_to(ROOT)),
            "weights_sha256":sha(BEST), "selection":"validation mAP gain >= 0.002 and per-class regression <= 0.03; test not used for selection",
            "test":test["results"], "validation":candidate, "previous_validation":baseline,
            "per_class":[{"class":n,**test["per_class"][n]} for n in NAMES], "speed_ms":test["speed_ms"],
            "run":str(Path(model.trainer.save_dir).relative_to(ROOT)), "epochs_completed":epochs,
            "fine_tuning":True, "starting_weights":metadata["starting_weights"],
            "elapsed_seconds":round(time.time()-started), "device":torch.cuda.get_device_name(0)}
        write_json(ROOT/"reports/model_metrics.json",active)
    metadata.update({"completed":True,"epochs_completed":epochs,"promoted":decision["promote"],
                     "candidate_weights":str(candidate_weights.relative_to(ROOT))})
    write_json(report_dir/"experiment.json",metadata)
    update(state="completed",promoted=decision["promote"],weights=str(BEST),candidate_weights=str(candidate_weights))
    print(json.dumps({"experiment":name,"epochs":epochs,"decision":decision,"baseline_val":baseline["mAP50_95"],"candidate_val":candidate["mAP50_95"],"test":test["results"] if test else None},indent=2),flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",type=Path,default=BEST)
    parser.add_argument("--epochs",type=int,default=40)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--imgsz",type=int,default=640)
    parser.add_argument("--lr0",type=float,default=.0001)
    parser.add_argument("--patience",type=int,default=10)
    parser.add_argument("--name",default="furniture_finetune_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--resume",type=Path)
    args = parser.parse_args()
    if min(args.epochs,args.batch,args.imgsz,args.patience)<=0 or not 0<args.lr0<1:
        parser.error("Epochs, batch, image size, patience and learning rate must be positive")
    with training_lock():
        try:
            run(args)
        except BaseException as exc:
            status = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
            status.update({"state":"interrupted" if isinstance(exc,KeyboardInterrupt) else "failed","error":str(exc)})
            write_json(STATUS,status)
            raise

if __name__=="__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
