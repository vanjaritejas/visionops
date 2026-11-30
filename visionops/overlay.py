"""Draw detections and a status panel on a frame."""
from __future__ import annotations

import cv2
import numpy as np

STATUS_COLOR = {"OK": (90, 200, 80), "WARNING": (40, 170, 245), "FAILURE LIKELY": (60, 60, 230)}


def draw(frame_bgr: np.ndarray, result) -> np.ndarray:
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    s = max(1.0, w / 900)
    boxes, conf, cls = result.detections.kept_boxes()
    names = result.detections.names
    for (x1, y1, x2, y2), c, k in zip(boxes.astype(int), conf, cls):
        cv2.rectangle(img, (x1, y1), (x2, y2), (196, 214, 61), max(1, int(2 * s)))
        label = f"{names[int(k)]} {c:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), (196, 214, 61), -1)
        cv2.putText(img, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (32, 23, 15), 1, cv2.LINE_AA)

    color = STATUS_COLOR.get(result.status, (200, 200, 200))
    lines = [
        f"{result.status}   risk {result.risk_smooth:.2f}",
        f"camera health {result.health.health:.0f}/100 ({result.health.cause})",
        f"drift {result.drift:.2f}   objects {len(boxes)}",
    ]
    # Status panel in the bottom-left corner (UI frameworks put labels in the top-left).
    pad, lh = int(10 * s), int(26 * s)
    panel_w, panel_h = int(430 * s), pad * 2 + lh * len(lines)
    y0 = max(0, h - panel_h)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, y0), (min(w, panel_w), h), (32, 23, 15), -1)
    img = cv2.addWeighted(overlay, 0.75, img, 0.25, 0)
    cv2.rectangle(img, (0, y0), (int(8 * s), h), color, -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (int(18 * s), y0 + pad + lh * (i + 1) - int(6 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * s, color if i == 0 else (236, 241, 238), 1 + (i == 0), cv2.LINE_AA)
    return img
