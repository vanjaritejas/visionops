"""The full per-frame pipeline used by the app, the API and video processing."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .detector import Detections, YoloDetector
from .drift import EmbeddingDrift
from .health import CameraHealth
from .risk import RiskModel, signal_vector


@dataclass
class FrameResult:
    detections: Detections
    health: object            # camhealth Assessment
    drift: float
    signals: dict
    risk: float               # P(detector is failing on this frame)
    risk_smooth: float        # after temporal smoothing (video)
    status: str               # OK / WARNING / FAILURE LIKELY

    def to_dict(self) -> dict:
        b, c, k = self.detections.kept_boxes()
        names = self.detections.names
        return {
            "status": self.status,
            "risk": round(self.risk, 4),
            "risk_smooth": round(self.risk_smooth, 4),
            "camera_health": round(self.health.health, 1),
            "camera_cause": self.health.cause,
            "drift": round(self.drift, 3),
            "latency_ms": round(self.detections.latency_ms, 1),
            "detections": [
                {"class": names[int(ci)], "conf": round(float(cf), 3), "box_xyxy": [round(float(v), 1) for v in bb]}
                for bb, cf, ci in zip(b, c, k)
            ],
            "signals": {k_: round(v, 4) for k_, v in self.signals.items()},
        }


@dataclass
class VisionOps:
    detector_weights: str = config.DETECTOR_WEIGHTS
    health_model: str = config.HEALTH_MODEL
    drift_path: Path = config.DRIFT_MODEL
    risk_path: Path = config.RISK_MODEL
    device: str | None = None
    ema: float = 0.6            # smoothing for video: higher = more weight on the new frame
    _risk_state: float | None = field(default=None, repr=False)
    _status: str = field(default="OK", repr=False)

    def __post_init__(self):
        self.detector = YoloDetector(self.detector_weights, device=self.device)
        self.health = CameraHealth(self.health_model)
        self.drift_model = EmbeddingDrift.load(self.drift_path)
        self.risk_model = RiskModel.load(self.risk_path)

    def reset(self) -> None:
        self._risk_state, self._status = None, "OK"

    def _next_status(self, r: float) -> str:
        # Thresholds come from training data (see RiskModel.calibrate_thresholds).
        # Hysteresis: quick to warn, slow to clear.
        warn = getattr(self.risk_model, "warn", config.RISK_WARN)
        fail = getattr(self.risk_model, "fail", config.RISK_FAIL)
        if r >= fail:
            return "FAILURE LIKELY"
        if r >= warn:
            return "WARNING"
        if self._status != "OK" and r >= 0.75 * warn:
            return "WARNING"
        return "OK"

    def process(self, frame_bgr: np.ndarray, video: bool = False) -> FrameResult:
        det = self.detector(frame_bgr)
        h = self.health(frame_bgr)
        drift = float(self.drift_model.score(det.embedding[None])[0])
        sig = signal_vector(h, det.stats(), drift)
        risk = float(self.risk_model.predict([sig])[0])
        if video and self._risk_state is not None:
            self._risk_state = self.ema * risk + (1 - self.ema) * self._risk_state
        else:
            self._risk_state = risk
        self._status = self._next_status(self._risk_state)
        return FrameResult(det, h, drift, sig, risk, self._risk_state, self._status)
