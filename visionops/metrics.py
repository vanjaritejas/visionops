"""Matching detections to ground truth, and the failure label used for training/eval."""
from __future__ import annotations

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def recall_at_iou(gt_boxes, gt_cls, pred_boxes, pred_cls, iou_thr: float = 0.5) -> float:
    """Share of ground-truth objects found (same class, IoU >= thr, greedy one-to-one)."""
    if len(gt_boxes) == 0:
        return float("nan")
    if len(pred_boxes) == 0:
        return 0.0
    iou = iou_matrix(gt_boxes, pred_boxes)
    iou[gt_cls[:, None] != pred_cls[None, :]] = 0.0
    hit, used = 0, set()
    for g in np.argsort(-iou.max(1)):
        j = int(np.argmax(iou[g]))
        if iou[g, j] >= iou_thr and j not in used:
            used.add(j)
            hit += 1
    return hit / len(gt_boxes)


def failure_label(recall_degraded: float, recall_clean: float, ratio: float) -> int | None:
    """1 if the detector lost more than (1 - ratio) of what it found on the clean frame."""
    if not np.isfinite(recall_clean) or recall_clean <= 0:
        return None
    return int(recall_degraded < ratio * recall_clean)
