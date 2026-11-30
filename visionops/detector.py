"""YOLO detector that also returns a scene embedding and uncertainty statistics.

One forward pass gives three things:
  * the boxes a user sees (conf >= CONF_KEEP),
  * low-confidence boxes (CONF_FLOOR..CONF_KEEP) that measure how unsure the model is,
  * a 256-d embedding: the backbone's last block (C2PSA, layer 10), global-average pooled.
    The failure monitor compares it with embeddings of clean training frames.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import config


@dataclass
class Detections:
    boxes: np.ndarray        # (N, 4) xyxy, all boxes with conf >= CONF_FLOOR
    conf: np.ndarray         # (N,)
    cls: np.ndarray          # (N,)
    names: dict
    embedding: np.ndarray    # (D,)
    latency_ms: float = 0.0
    keep_thr: float = config.CONF_KEEP

    @property
    def kept(self) -> np.ndarray:
        return self.conf >= self.keep_thr

    def kept_boxes(self):
        k = self.kept
        return self.boxes[k], self.conf[k], self.cls[k]

    def stats(self) -> dict:
        """Uncertainty signals from the confidence distribution."""
        c = self.conf
        kept = c[c >= self.keep_thr]
        p = np.clip(c, 1e-6, 1 - 1e-6)
        ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
        return {
            "n_kept": float(len(kept)),
            "n_all": float(len(c)),
            "mean_conf": float(kept.mean()) if len(kept) else 0.0,
            "max_conf": float(c.max()) if len(c) else 0.0,
            "uncertain_ratio": float((len(c) - len(kept)) / (len(c) + 1.0)),
            "mean_entropy": float(ent.mean()) if len(c) else 0.0,
        }


@dataclass
class YoloDetector:
    weights: str = config.DETECTOR_WEIGHTS
    imgsz: int = config.IMGSZ
    conf_floor: float = config.CONF_FLOOR
    device: str | None = None
    embed_layer: int = 10
    _feat: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        from ultralytics import YOLO

        self.model = YOLO(self.weights)
        self.names = self.model.names
        self._hooked = False

    def _hook(self):
        # The predictor builds its own (fused) copy of the network on first call;
        # register the hook on that copy.
        net = self.model.predictor.model.model if self.model.predictor else self.model.model
        layers = net.model if hasattr(net, "model") else net
        layers[self.embed_layer].register_forward_hook(lambda m, i, o: self._feat.append(o.detach()))
        self._hooked = True

    def _predict(self, frame_bgr):
        return self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf_floor,
                                  device=self.device, verbose=False)[0]

    def __call__(self, frame_bgr: np.ndarray) -> Detections:
        if not self._hooked:
            self._predict(frame_bgr)  # warm-up builds the predictor
            self._hook()
        self._feat.clear()
        t0 = time.perf_counter()
        r = self._predict(frame_bgr)
        dt = (time.perf_counter() - t0) * 1000.0
        emb = self._feat[-1].float().mean(dim=(2, 3))[0].cpu().numpy() if self._feat else np.zeros(1)
        b = r.boxes
        return Detections(
            boxes=b.xyxy.cpu().numpy().astype(np.float32),
            conf=b.conf.cpu().numpy().astype(np.float32),
            cls=b.cls.cpu().numpy().astype(np.int64),
            names=self.names,
            embedding=emb.astype(np.float32),
            latency_ms=dt,
        )
