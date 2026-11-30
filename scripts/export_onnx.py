"""Export the detector to ONNX and compare speed: PyTorch vs ONNX Runtime (CPU).

On an NVIDIA GPU or Jetson, the same ONNX file goes into TensorRT:
    yolo export model=weights/yolo11n.pt format=engine half=True
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visionops import config  # noqa: E402


def bench(model, img, n=30):
    for _ in range(3):
        model.predict(img, imgsz=config.IMGSZ, device="cpu", verbose=False)
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(img, imgsz=config.IMGSZ, device="cpu", verbose=False)
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=config.DETECTOR_WEIGHTS)
    args = ap.parse_args()
    from ultralytics import YOLO

    onnx_path = YOLO(args.weights).export(format="onnx", imgsz=config.IMGSZ, simplify=True, dynamic=False)
    img = cv2.imread(str(next((config.ROOT / "app" / "samples").glob("*.jpg"))))
    res = {
        "pytorch_cpu_ms": bench(YOLO(args.weights), img),
        "onnxruntime_cpu_ms": bench(YOLO(onnx_path, task="detect"), img),
        "onnx_file": str(Path(onnx_path).relative_to(config.ROOT)),
        "onnx_mb": round(Path(onnx_path).stat().st_size / 1e6, 1),
    }
    config.REPORTS.mkdir(exist_ok=True)
    json.dump(res, open(config.REPORTS / "export.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
