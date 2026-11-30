"""Layer 1: input health.

* Camera-health model from the Camera Health Monitor project: a 0-100 score and a cause
  (fog, glare, rain, soiling, low light, blur), from 45 classical image-quality features.
* Tamper check: has the camera been bumped or moved? ORB keypoints matched against a
  reference frame, homography fitted with RANSAC.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config


class CameraHealth:
    """Thin wrapper so the rest of VisionOps does not import camhealth directly."""

    def __init__(self, model_path: str | Path = config.HEALTH_MODEL):
        from camhealth.model import load_predictor

        self.predictor = load_predictor(model_path)

    def __call__(self, frame_bgr: np.ndarray):
        return self.predictor.assess(frame_bgr)


@dataclass
class TamperResult:
    moved: bool
    shift_px: float        # how far the image centre moved
    rotation_deg: float
    inlier_ratio: float    # share of matches that agree with the homography
    n_matches: int


class TamperDetector:
    """Compare each frame with a reference view of the same fixed camera."""

    def __init__(self, n_features: int = 1000, shift_thr_px: float = 25.0,
                 rot_thr_deg: float = 3.0, min_inlier_ratio: float = 0.25):
        self.orb = cv2.ORB_create(n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.shift_thr_px = shift_thr_px
        self.rot_thr_deg = rot_thr_deg
        self.min_inlier_ratio = min_inlier_ratio
        self.ref = None

    @staticmethod
    def _gray(img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    def set_reference(self, frame_bgr: np.ndarray) -> None:
        g = self._gray(frame_bgr)
        kp, des = self.orb.detectAndCompute(g, None)
        self.ref = (g.shape, kp, des)

    def check(self, frame_bgr: np.ndarray) -> TamperResult:
        if self.ref is None:
            self.set_reference(frame_bgr)
        shape, kp_r, des_r = self.ref
        g = self._gray(frame_bgr)
        kp, des = self.orb.detectAndCompute(g, None)
        if des is None or des_r is None or len(kp) < 8 or len(kp_r) < 8:
            # Almost no texture: the lens may be covered. Treat as moved/blocked.
            return TamperResult(True, float("inf"), 0.0, 0.0, 0)
        matches = self.matcher.match(des_r, des)
        if len(matches) < 8:
            return TamperResult(True, float("inf"), 0.0, 0.0, len(matches))
        src = np.float32([kp_r[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is None:
            return TamperResult(True, float("inf"), 0.0, 0.0, len(matches))
        inlier_ratio = float(mask.mean())
        h, w = shape[:2]
        c = np.float32([[[w / 2, h / 2]]])
        shift = float(np.linalg.norm(cv2.perspectiveTransform(c, H)[0, 0] - c[0, 0]))
        rot = float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))
        moved = shift > self.shift_thr_px or abs(rot) > self.rot_thr_deg or inlier_ratio < self.min_inlier_ratio
        return TamperResult(moved, shift, rot, inlier_ratio, len(matches))
