"""Load YOLO-format datasets (images + labels) and split them by image."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    path: Path
    boxes: np.ndarray   # (N, 4) xyxy in pixels
    classes: np.ndarray  # (N,) int

    @property
    def stem(self) -> str:
        return self.path.stem


def label_path_for(img_path: Path) -> Path:
    """Ultralytics convention: .../images/x.jpg -> .../labels/x.txt"""
    parts = list(img_path.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_yolo_labels(txt: Path, w: int, h: int):
    if not txt.exists():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    rows = [r.split() for r in txt.read_text().strip().splitlines() if r.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    a = np.array(rows, dtype=np.float32)
    cls = a[:, 0].astype(np.int64)
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    return boxes, cls


def load_dataset(images_dir: str | Path) -> list[Sample]:
    images_dir = Path(images_dir)
    out = []
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes, cls = read_yolo_labels(label_path_for(p), w, h)
        out.append(Sample(p, boxes, cls))
    return out


def split_by_image(samples: list[Sample], test_frac: float = 0.5, seed: int = 0):
    """Split on whole images so no scene appears in both halves."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(samples))
    n_test = int(round(len(samples) * test_frac))
    test = [samples[i] for i in sorted(idx[:n_test])]
    train = [samples[i] for i in sorted(idx[n_test:])]
    return train, test


def write_yolo_labels(path: Path, boxes: np.ndarray, classes: np.ndarray, w: int, h: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for (x1, y1, x2, y2), c in zip(boxes, classes):
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
