#!/usr/bin/env python3
"""
Print-failure model, Day 2: download a free labeled dataset and train a small
YOLO model on the Mac (Apple Silicon GPU via "mps").

Dataset: "3d-print-defect" on Roboflow Universe (CC BY 4.0, ~470 images,
classes: defect, spaghetti, under extrusion layer). Needs a free Roboflow
account; put your API key in ~/.zshrc yourself (never in chat or code):
  export ROBOFLOW_API_KEY='...'

Setup (once, inside this train/ folder):
  python3 -m venv .venv
  .venv/bin/pip install ultralytics roboflow

Run (keeps the Mac awake while it trains):
  caffeinate -ims .venv/bin/python train_failure_model.py
  caffeinate -ims .venv/bin/python train_failure_model.py --data spaghetti-segmentation --name v2
  options: --epochs 100  --patience 30  --data <folder in datasets/>  --name <run name>
  interrupted? continue where it stopped:
  caffeinate -ims .venv/bin/python train_failure_model.py --resume --name v2
Test the trained model on some frames:
  .venv/bin/python train_failure_model.py --test /path/to/frames --name v2
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "datasets"
RUNS = HERE / "runs"
WORKSPACE, PROJECT, VERSION = "solehin", "3d-print-defect", 1


def download():
    target = DATA_DIR / PROJECT
    if (target / "data.yaml").exists():
        print(f"dataset already here: {target}")
        return target
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("ROBOFLOW_API_KEY isn't set. Add it to ~/.zshrc yourself, then open a new Terminal window.")
    from roboflow import Roboflow
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = Roboflow(api_key=key).workspace(WORKSPACE).project(PROJECT).version(VERSION)
    ds.download("yolov11", location=str(target))
    print(f"downloaded to {target}")
    return target


def train(data_yaml, epochs, patience, name):
    from ultralytics import YOLO
    model = YOLO("yolo11n.pt")  # "nano": small and fast, good for the Pi later
    # task="detect": outline (segmentation) labels are turned into boxes automatically
    model.train(data=str(data_yaml), epochs=epochs, imgsz=640, batch=16,
                device="mps", patience=patience, project=str(RUNS), name=name,
                exist_ok=True, plots=True)
    best = RUNS / name / "weights" / "best.pt"
    print(f"\nDone. Best model: {best}")
    print(f"Charts and sample predictions: {RUNS / name}")
    return best


def test(frames, name):
    """Run the model over a folder of frames, one at a time (low memory).
    Saves only frames with detections, boxes drawn, and lists them by time."""
    from ultralytics import YOLO
    best = RUNS / name / "weights" / "best.pt"
    if not best.exists():
        sys.exit("No trained model yet. Train first.")
    out = RUNS / f"test-{name}"
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(best))
    n, hits = 0, []
    for r in model.predict(source=str(frames), conf=0.4, stream=True, verbose=False):
        n += 1
        if len(r.boxes):
            conf = max(float(c) for c in r.boxes.conf)
            hits.append((Path(r.path).name, len(r.boxes), conf))
            r.save(filename=str(out / Path(r.path).name))
        if n % 500 == 0:
            print(f"  {n} frames checked, {len(hits)} with detections so far")
    print(f"\n{n} frames checked, {len(hits)} with detections ({100 * len(hits) / max(n, 1):.1f}%)")
    for fname, k, conf in sorted(hits)[:40]:
        t = fname.split(".")[0]
        when = f"{t[:2]}:{t[2:4]}:{t[4:6]}" if t.isdigit() and len(t) == 6 else fname
        print(f"  {when}  {k} box(es), confidence {conf:.2f}")
    if len(hits) > 40:
        print(f"  ... and {len(hits) - 40} more")
    print(f"Frames with boxes drawn: {out}")


def main(a):
    if "-h" in a or "--help" in a:
        print(__doc__)
        return
    opt = lambda flag, default: a[a.index(flag) + 1] if flag in a else default
    name = opt("--name", "v1")
    if "--resume" in a:  # pick up an interrupted run where it stopped
        from ultralytics import YOLO
        last = RUNS / name / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"Nothing to resume: {last} doesn't exist.")
        YOLO(str(last)).train(resume=True)
        print(f"\nDone. Best model: {RUNS / name / 'weights' / 'best.pt'}")
        return
    if "--test" in a:
        test(a[a.index("--test") + 1], name)
        return
    epochs, patience = int(opt("--epochs", 100)), int(opt("--patience", 30))
    dataset = opt("--data", None)
    if dataset:  # a dataset you downloaded and unzipped into datasets/<name>/
        data = DATA_DIR / dataset
        if not (data / "data.yaml").exists():
            sys.exit(f"No data.yaml in {data}. Unzip the dataset there first.")
    else:
        data = download()
    train(data / "data.yaml", epochs, patience, name)


if __name__ == "__main__":
    main(sys.argv[1:])
