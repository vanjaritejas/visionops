"""Layer 4: does labelling the frames the monitor flags beat labelling random frames?

Pool      : degraded TRAIN frames (the model has never been fine-tuned on them).
Budget    : K frames get "labelled". Here the labels come from COCO, standing in
            for a human fixing auto-labels in CVAT.
Strategies: random            - pick K frames at random
            risk              - pick the K frames with the highest predicted failure risk
                                (at most --per-image frames from one source image, for variety)
            none              - fine-tune on the clean train images only (controls for the
                                effect of fine-tuning itself)
Every run fine-tunes the same pretrained YOLO11n with the same settings, then is scored on
the TEST half (never seen in selection or training): mAP50-95 on degraded and clean frames.

Runs are logged to MLflow (./mlruns) when mlflow is installed: `mlflow ui` to browse them.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visionops import config  # noqa: E402
from visionops.drift import EmbeddingDrift  # noqa: E402
from visionops.risk import RiskModel, signal_vector  # noqa: E402


def select(frames, strategy: str, k: int, seed: int, per_image: int):
    pool = [f for f in frames if f["split"] == "train" and f["cause"] != "clean"]
    if strategy == "none":
        return []
    if strategy == "random":
        rng = np.random.default_rng(seed)
        return [pool[i] for i in rng.choice(len(pool), size=k, replace=False)]
    if strategy == "risk":
        drift = EmbeddingDrift.load(config.DRIFT_MODEL)
        risk = RiskModel.load(config.RISK_MODEL)
        ref_stems = np.array([f["stem"] for f in frames if f["split"] == "train" and f["cause"] == "clean"])
        exclude = np.array([ref_stems == f["stem"] for f in pool])  # same leakage guard as evaluate.py
        d = drift.score_leave_out(np.stack([f["embedding"] for f in pool]), exclude)
        p = risk.predict([signal_vector(f["health"], f["det_stats"], di) for f, di in zip(pool, d)])
        chosen, per = [], {}
        for i in np.argsort(-p):
            s = pool[i]["stem"]
            if per.get(s, 0) >= per_image:
                continue
            per[s] = per.get(s, 0) + 1
            chosen.append(pool[i])
            if len(chosen) == k:
                break
        return chosen
    raise ValueError(strategy)


def make_dataset(run_dir: Path, bench: Path, chosen, names) -> Path:
    """Train set = clean train images + chosen degraded frames (symlinked)."""
    img_dir, lbl_dir = run_dir / "train" / "images", run_dir / "train" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    clean = sorted((bench / "train" / "clean" / "images").glob("*.jpg"))
    for ip in clean + [bench / f["image"] for f in chosen]:
        lp = Path(str(ip).replace("/images/", "/labels/")).with_suffix(".txt")
        (img_dir / ip.name).symlink_to(ip.resolve())
        (lbl_dir / lp.name).symlink_to(lp.resolve())
    y = run_dir / "data.yaml"
    y.write_text(f"path: {run_dir}\ntrain: train/images\nval: train/images\nnames: {json.dumps(names)}\n")
    return y


def test_yaml(run_dir: Path, bench: Path, names, degraded: bool) -> Path:
    conds = list(config.CAUSES) if degraded else ["clean"]
    vals = [str(bench / "test" / c / "images") for c in conds]
    y = run_dir / ("test_degraded.yaml" if degraded else "test_clean.yaml")
    y.write_text(f"path: {bench}\ntrain: {vals[0]}\nval: {json.dumps(vals)}\nnames: {json.dumps(names)}\n")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(config.DATA / "bench"))
    ap.add_argument("--budget", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.0002)
    ap.add_argument("--freeze", type=int, default=10, help="freeze the first N layers (10 = whole backbone)")
    ap.add_argument("--per-image", type=int, default=3)
    ap.add_argument("--strategies", default="none,random,risk")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(config.REPORTS / "active_learning"))
    args = ap.parse_args()

    os.environ.setdefault("MLFLOW_TRACKING_URI", f"file:{config.ROOT / 'mlruns'}")
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "visionops-active-learning")
    from ultralytics import YOLO

    bench, out = Path(args.bench), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    frames = pickle.load(open(config.REPORTS / "frames.pkl", "rb"))
    names = YOLO(config.DETECTOR_WEIGHTS).names

    # Score the untouched pretrained model once, as the reference point.
    base = YOLO(config.DETECTOR_WEIGHTS)
    ref = {}
    for deg in (True, False):
        m = base.val(data=str(test_yaml(out, bench, names, deg)), imgsz=config.IMGSZ, batch=16,
                     device=args.device, plots=False, verbose=False)
        ref["degraded" if deg else "clean"] = float(m.box.map)
    rows = [{"strategy": "pretrained (no fine-tuning)", "seed": "-", "n_labelled": 0,
             "mAP50-95 degraded": ref["degraded"], "mAP50-95 clean": ref["clean"]}]
    print(f"pretrained: degraded {ref['degraded']:.3f}  clean {ref['clean']:.3f}")

    for strategy in args.strategies.split(","):
        seeds = [int(s) for s in args.seeds.split(",")] if strategy == "random" else [0]
        for seed in seeds:
            name = f"{strategy}_s{seed}"
            run_dir = out / name
            chosen = select(frames, strategy, args.budget, seed, args.per_image)
            data = make_dataset(run_dir, bench, chosen, names)
            model = YOLO(config.DETECTOR_WEIGHTS)
            model.train(data=str(data), epochs=args.epochs, imgsz=config.IMGSZ, batch=16, device=args.device,
                        optimizer="AdamW", lr0=args.lr, freeze=args.freeze or None, warmup_epochs=1, seed=seed,
                        deterministic=False, val=False, plots=False, project=str(out / "runs"), name=name,
                        exist_ok=True, verbose=False, workers=2)
            best = YOLO(str(out / "runs" / name / "weights" / "last.pt"))
            res = {}
            for deg in (True, False):
                m = best.val(data=str(test_yaml(run_dir, bench, names, deg)), imgsz=config.IMGSZ, batch=16,
                             device=args.device, plots=False, verbose=False)
                res["degraded" if deg else "clean"] = float(m.box.map)
            mix = {}
            for f in chosen:
                mix[f["cause"]] = mix.get(f["cause"], 0) + 1
            row = {"strategy": strategy, "seed": seed, "n_labelled": len(chosen),
                   "mAP50-95 degraded": res["degraded"], "mAP50-95 clean": res["clean"],
                   "mean severity chosen": float(np.mean([f["severity"] for f in chosen])) if chosen else 0.0,
                   "causes chosen": json.dumps(mix)}
            rows.append(row)
            print(f"{name}: degraded {res['degraded']:.3f}  clean {res['clean']:.3f}  ({len(chosen)} labelled)")

    with open(out / "results.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    L = ["# Active learning: which frames are worth labelling?", "",
         f"Budget: {args.budget} degraded frames, {args.epochs} epochs fine-tuning YOLO11n "
         f"(lr {args.lr}, first {args.freeze} layers frozen), "
         "scored on the held-out test half.", "",
         "| Strategy | Seed | Labelled | mAP50-95 degraded | mAP50-95 clean |", "|---|---|---|---|---|"]
    L += [f"| {r['strategy']} | {r['seed']} | {r['n_labelled']} | {r['mAP50-95 degraded']:.3f} | "
          f"{r['mAP50-95 clean']:.3f} |" for r in rows]
    (out / "results.md").write_text("\n".join(L) + "\n")
    # keep the report folder small: drop symlinked datasets and weights
    for r in out.iterdir():
        if r.is_dir() and r.name != "runs":
            shutil.rmtree(r)
    print("\n".join(L))


if __name__ == "__main__":
    main()
