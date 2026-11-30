"""Evaluate the detector and the failure monitor on the bad-weather benchmark.

Steps
  1. Run the detector + camera-health model on every frame (cached to reports/frames.pkl).
  2. Fit the drift reference on CLEAN TRAIN frames only.
  3. Label each frame: "failure" = recall fell below half of the same image's clean recall.
  4. Fit the risk model on TRAIN frames, report AUROC / AP on TEST frames, per signal group.
  5. mAP per weather condition on TEST frames (Ultralytics val).
  6. Save models/drift_reference.joblib, models/risk_model.joblib and a report.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visionops import config  # noqa: E402
from visionops.data import label_path_for, read_yolo_labels  # noqa: E402
from visionops.detector import YoloDetector  # noqa: E402
from visionops.drift import EmbeddingDrift, mean_brightness  # noqa: E402
from visionops.health import CameraHealth  # noqa: E402
from visionops.metrics import failure_label, recall_at_iou  # noqa: E402
from visionops.risk import GROUPS, RiskModel, signal_vector  # noqa: E402


def run_frames(bench: Path, device: str | None, weights: str):
    det = YoloDetector(weights, device=device)
    health = CameraHealth()
    rows = list(csv.DictReader(open(bench / "manifest.csv")))
    out = []
    for i, r in enumerate(rows):
        ip = bench / r["image"]
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        gt_b, gt_c = read_yolo_labels(label_path_for(ip), w, h)
        d = det(img)
        hb = health(img)
        kb, _, kc = d.kept_boxes()
        out.append({
            **r,
            "severity": float(r["severity"]),
            "recall": recall_at_iou(gt_b, gt_c, kb, kc),
            "det_stats": d.stats(),
            "health": hb,
            "embedding": d.embedding,
            "brightness": mean_brightness(img),
            "latency_ms": d.latency_ms,
        })
        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{len(rows)} frames")
    return out


def ultra_val(weights: str, bench: Path, device, conditions):
    """mAP50-95 and mAP50 on each test condition with Ultralytics' own evaluator."""
    from ultralytics import YOLO

    model = YOLO(weights)
    res = {}
    tmp = config.REPORTS / "_val_yaml"
    tmp.mkdir(parents=True, exist_ok=True)
    for cond in conditions:
        y = tmp / f"{cond}.yaml"
        y.write_text(f"path: {bench / 'test' / cond}\ntrain: images\nval: images\nnames: {json.dumps(model.names)}\n")
        m = model.val(data=str(y), imgsz=config.IMGSZ, batch=16, device=device, plots=False, verbose=False)
        res[cond] = {"mAP50-95": float(m.box.map), "mAP50": float(m.box.map50)}
        print(f"  {cond:10s} mAP50-95 {m.box.map:.3f}  mAP50 {m.box.map50:.3f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(config.DATA / "bench"))
    ap.add_argument("--weights", default=config.DETECTOR_WEIGHTS)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(config.REPORTS))
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--skip-map", action="store_true")
    args = ap.parse_args()
    bench, out = Path(args.bench), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config.MODELS.mkdir(exist_ok=True)

    cache = out / "frames.pkl"
    if cache.exists() and not args.recompute:
        frames = pickle.load(open(cache, "rb"))
    else:
        print("running detector + camera health on every frame")
        frames = run_frames(bench, args.device, args.weights)
        pickle.dump(frames, open(cache, "wb"))

    # ---- drift reference: clean TRAIN frames only
    ref = [f for f in frames if f["split"] == "train" and f["cause"] == "clean"]
    drift = EmbeddingDrift().fit(np.stack([f["embedding"] for f in ref]), np.array([f["brightness"] for f in ref]))
    drift.save(config.DRIFT_MODEL)
    # A training frame must not be compared with its own clean image (leakage):
    # exclude that reference row so train-time drift matches what unseen scenes produce.
    ref_stems = np.array([f["stem"] for f in ref])
    exclude = np.array([(ref_stems == f["stem"]) if f["split"] == "train" else np.zeros(len(ref), bool)
                        for f in frames])
    dscore = drift.score_leave_out(np.stack([f["embedding"] for f in frames]), exclude)

    # ---- failure labels
    clean_recall = {(f["split"], f["stem"]): f["recall"] for f in frames if f["cause"] == "clean"}
    X, y, meta = [], [], []
    for f, ds in zip(frames, dscore):
        lab = failure_label(f["recall"], clean_recall[(f["split"], f["stem"])], config.FAILURE_RECALL_RATIO)
        if lab is None:
            continue
        X.append(signal_vector(f["health"], f["det_stats"], ds))
        y.append(lab)
        meta.append(f)
    y = np.array(y)
    tr = np.array([m["split"] == "train" for m in meta])
    te = ~tr
    Xtr, Xte = [x for x, t in zip(X, tr) if t], [x for x, t in zip(X, te) if t]
    print(f"labelled frames: train {tr.sum()} (failures {y[tr].mean():.1%}), "
          f"test {te.sum()} (failures {y[te].mean():.1%})")

    # ---- model selection on TRAIN only: grouped 5-fold CV (a source image never spans folds)
    groups_tr = np.array([m["stem"] for m, t in zip(meta, tr) if t])
    cv = GroupKFold(n_splits=5)

    def oof(feats, kind):
        p = np.zeros(int(tr.sum()))
        for a, b in cv.split(Xtr, y[tr], groups_tr):
            m = RiskModel(features=tuple(feats), kind=kind).fit([Xtr[i] for i in a], y[tr][a])
            p[b] = m.predict([Xtr[i] for i in b])
        return p

    results, scores, oofs = {}, {}, {}
    for name, feats in GROUPS.items():
        row = {}
        for kind in ("logistic", "gbm"):
            oofs[(name, kind)] = oof(feats, kind)
            row[f"cv_auroc_{kind}"] = float(roc_auc_score(y[tr], oofs[(name, kind)]))
        best_kind = max(("logistic", "gbm"), key=lambda k: row[f"cv_auroc_{k}"])
        p = RiskModel(features=tuple(feats), kind=best_kind).fit(Xtr, y[tr]).predict(Xte)
        scores[name] = p
        row.update(kind=best_kind, auroc=float(roc_auc_score(y[te], p)), ap=float(average_precision_score(y[te], p)))
        results[name] = row
        print(f"  {name:26s} CV logistic {row['cv_auroc_logistic']:.3f} gbm {row['cv_auroc_gbm']:.3f}"
              f" -> test ({best_kind}) AUROC {row['auroc']:.3f} AP {row['ap']:.3f}")

    # The deployed model is the best by CV on train; test is only looked at afterwards.
    dep_name, dep_kind = max(oofs, key=lambda k: roc_auc_score(y[tr], oofs[k]))
    deployed = RiskModel(features=tuple(GROUPS[dep_name]), kind=dep_kind).fit(Xtr, y[tr])
    deployed.calibrate_thresholds(oofs[(dep_name, dep_kind)], y[tr])  # thresholds from out-of-fold scores
    deployed.save(config.RISK_MODEL)
    weights = RiskModel(features=tuple(GROUPS[dep_name])).fit(Xtr, y[tr]).weights()
    print(f"deployed: {dep_name} / {dep_kind}  warn {deployed.warn:.2f}  fail {deployed.fail:.2f}")

    # ---- warning quality at the deployed thresholds (test)
    p_all = deployed.predict(Xte)
    warn = p_all >= deployed.warn
    is_clean = np.array([m["cause"] == "clean" for m in meta])[te]
    thresholds = {
        "deployed model (chosen by CV on train)": f"{dep_name}, {dep_kind}",
        "test AUROC of deployed model": float(roc_auc_score(y[te], p_all)),
        "warn threshold": deployed.warn, "fail threshold": deployed.fail,
        "failures caught (risk >= warn)": float(warn[y[te] == 1].mean()),
        "false alarms on non-failing frames": float(warn[y[te] == 0].mean()),
        "false alarms on clean frames": float(warn[is_clean].mean()),
    }

    # ---- by condition / severity (test)
    by = defaultdict(lambda: defaultdict(list))
    for m, p, lab in zip([m for m, t in zip(meta, te) if t], p_all, y[te]):
        by[m["cause"]][m["severity"]].append((m["recall"], p, lab))
    table = {c: {str(s): {"recall": float(np.mean([v[0] for v in vals])),
                          "risk": float(np.mean([v[1] for v in vals])),
                          "failure_rate": float(np.mean([v[2] for v in vals])), "n": len(vals)}
                 for s, vals in sorted(sv.items())} for c, sv in by.items()}

    lat = np.array([f["latency_ms"] for f in frames])
    report = {
        "dataset": "COCO128 split by image (64 train / 64 test), each re-rendered with 6 degradations x 4 severities",
        "failure_definition": f"recall@0.5 < {config.FAILURE_RECALL_RATIO} x the same image's clean recall",
        "n_test_frames": int(te.sum()), "test_failure_rate": float(y[te].mean()),
        "failure_prediction": results, "deployed_thresholds": thresholds,
        "risk_weights": weights, "by_condition": table,
        "detector_latency_ms": {"median": float(np.median(lat)), "p90": float(np.percentile(lat, 90)),
                                "device": args.device},
    }
    # Drift alone, two ways (no model fitting): kNN cosine vs Mahalanobis
    emb_te = np.stack([m["embedding"] for m, t in zip(meta, te) if t])
    report["drift_score_comparison"] = {
        "kNN cosine (used)": float(roc_auc_score(y[te], drift.score(emb_te))),
        "Mahalanobis (PCA + Ledoit-Wolf)": float(roc_auc_score(y[te], drift.mahalanobis(emb_te))),
    }
    prev = out / "metrics.json"
    if not args.skip_map:
        print("mAP per condition (test half, Ultralytics val)")
        report["map_by_condition"] = ultra_val(args.weights, bench, args.device, ("clean",) + config.CAUSES)
    elif prev.exists() and "map_by_condition" in json.load(open(prev)):
        report["map_by_condition"] = json.load(open(prev))["map_by_condition"]
    json.dump(report, open(out / "metrics.json", "w"), indent=2)
    make_plots(report, y[te], scores, out)
    write_markdown(report, out / "results.md")
    print(f"report: {out / 'results.md'}")


def make_plots(report, y_te, scores, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in scores.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, label=f"{name} ({report['failure_prediction'][name]['auroc']:.2f})",
                lw=2.5 if name.startswith("all signals") else 1.3)
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlabel="False alarm rate", ylabel="Failures caught", title="Predicting detector failure (test frames)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc_failure.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for c, sv in report["by_condition"].items():
        if c == "clean":
            continue
        s = sorted(sv, key=float)
        axes[0].plot([float(x) for x in s], [sv[k]["recall"] for k in s], "o-", label=c)
        axes[1].plot([float(x) for x in s], [sv[k]["risk"] for k in s], "o-", label=c)
    axes[0].set(xlabel="Degradation severity", ylabel="Detector recall@0.5", title="The detector degrades...")
    axes[1].set(xlabel="Degradation severity", ylabel="Mean predicted risk", title="...and the monitor sees it coming")
    warn_thr = report["deployed_thresholds"]["warn threshold"]
    axes[1].axhline(warn_thr, color="gray", ls="--", lw=1, label="warning threshold")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "recall_and_risk_vs_severity.png", dpi=150)
    plt.close(fig)

    if "map_by_condition" in report:
        m = report["map_by_condition"]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ks = list(m)
        ax.bar(ks, [m[k]["mAP50-95"] for k in ks], color=["#0B6E63"] + ["#F2A65A"] * (len(ks) - 1))
        ax.set(ylabel="mAP50-95", title="YOLO11n accuracy by condition (test half)")
        fig.tight_layout()
        fig.savefig(out / "map_by_condition.png", dpi=150)
        plt.close(fig)


def write_markdown(r, path: Path):
    L = ["# VisionOps evaluation", "", f"Data: {r['dataset']}.", "",
         f"Failure = {r['failure_definition']}. Test frames: {r['n_test_frames']}, "
         f"of which {r['test_failure_rate']:.1%} are failures.", ""]
    if "map_by_condition" in r:
        L += ["## Detector accuracy by condition", "", "| Condition | mAP50-95 | mAP50 |", "|---|---|---|"]
        L += [f"| {k} | {v['mAP50-95']:.3f} | {v['mAP50']:.3f} |" for k, v in r["map_by_condition"].items()]
        L += [""]
    L += ["## Predicting detector failure without labels", "",
          "Model type per row is chosen by grouped 5-fold CV on the train half; the test half is scored once.", "",
          "| Signals used | CV AUROC (logistic / GBM) | Test AUROC | Test average precision |", "|---|---|---|---|"]
    L += [f"| {k} | {v['cv_auroc_logistic']:.3f} / {v['cv_auroc_gbm']:.3f} | {v['auroc']:.3f} ({v['kind']}) | "
          f"{v['ap']:.3f} |" for k, v in r["failure_prediction"].items()]
    L += ["", "Per-frame drift on its own (AUROC): "
          + ", ".join(f"{k} {v:.3f}" for k, v in r["drift_score_comparison"].items())
          + ". Across many different scenes, \"unusual scene\" is a weak sign of failure; drift is "
            "more useful over a stream from one fixed camera (MMD over a window).", ""]
    L += ["## At the deployed warning threshold", ""]
    for k, v in r["deployed_thresholds"].items():
        if isinstance(v, str):
            L.append(f"- {k}: {v}")
        elif "threshold" in k or "AUROC" in k:
            L.append(f"- {k}: {v:.3f}")
        else:
            L.append(f"- {k}: {v:.1%}")
    L += ["", f"Detector latency: median {r['detector_latency_ms']['median']:.1f} ms "
              f"({r['detector_latency_ms']['device']})", ""]
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()
