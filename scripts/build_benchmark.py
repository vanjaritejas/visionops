"""Build the bad-weather benchmark.

Takes a labelled YOLO dataset (default: COCO128), splits it by image into train/test
halves, and re-renders every image with each degradation from the Camera Health
Monitor (fog, glare, rain, soiling, low light, blur) at several severities. Labels are
copied unchanged: the objects are still there, the camera just sees them worse.

Output (Ultralytics layout, so `yolo val` works on any folder):
  data/bench/<split>/<condition>/images/<stem>__<cause>_<sev>.jpg
  data/bench/<split>/<condition>/labels/<stem>__<cause>_<sev>.txt
  data/bench/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camhealth.degradations import apply_degradation  # noqa: E402

from visionops import config  # noqa: E402
from visionops.data import label_path_for, load_dataset, split_by_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(config.DATA / "coco128" / "images" / "train2017"))
    ap.add_argument("--out", default=str(config.DATA / "bench"))
    ap.add_argument("--test-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not Path(args.images).exists() and "coco128" in args.images:
        from ultralytics.utils.downloads import download

        download("https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip", dir=str(config.DATA))
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    samples = load_dataset(args.images)
    train, test = split_by_image(samples, args.test_frac, args.seed)
    rows = []
    for split, items in (("train", train), ("test", test)):
        for i, s in enumerate(items):
            img = cv2.imread(str(s.path))
            src_lbl = label_path_for(s.path)
            variants = [("clean", 0.0)] + [(c, v) for c in config.CAUSES for v in config.SEVERITIES]
            for cause, sev in variants:
                cond = "clean" if cause == "clean" else cause
                name = f"{s.stem}__{cause}_{int(sev * 100):02d}"
                im = img if cause == "clean" else apply_degradation(img, cause, sev, seed=args.seed * 1000 + i)
                ip = out / split / cond / "images" / f"{name}.jpg"
                lp = out / split / cond / "labels" / f"{name}.txt"
                ip.parent.mkdir(parents=True, exist_ok=True)
                lp.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(ip), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if src_lbl.exists():
                    shutil.copy(src_lbl, lp)
                else:
                    lp.write_text("")
                rows.append({"split": split, "stem": s.stem, "cause": cause, "severity": sev,
                             "n_objects": len(s.boxes), "image": str(ip.relative_to(out))})
        per_image = 1 + len(config.CAUSES) * len(config.SEVERITIES)
        print(f"{split}: {len(items)} images -> {len(items) * per_image} frames")
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} frames to {out}")


if __name__ == "__main__":
    main()
