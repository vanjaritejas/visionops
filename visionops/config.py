"""Paths and defaults shared by scripts, the app and the API."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

# Detector weights. Ultralytics downloads the file on first use if it is missing.
DETECTOR_WEIGHTS = os.environ.get("VISIONOPS_WEIGHTS", str(ROOT / "weights" / "yolo11n.pt"))
# Camera-health model from the Camera Health Monitor project (feature model, CPU only).
HEALTH_MODEL = os.environ.get("VISIONOPS_HEALTH_MODEL", str(MODELS / "feature_model.joblib"))
RISK_MODEL = MODELS / "risk_model.joblib"
DRIFT_MODEL = MODELS / "drift_reference.joblib"

# Detection thresholds
CONF_KEEP = 0.25      # boxes shown to the user
CONF_FLOOR = 0.05     # low-confidence boxes still count toward uncertainty signals
IMGSZ = 640

# Benchmark: every clean image is re-rendered with each cause at each severity.
CAUSES = ("fog", "glare", "rain", "soiling", "low_light", "blur")
SEVERITIES = (0.2, 0.4, 0.6, 0.8)

# A frame "fails" when the detector finds less than half of the objects it finds on the clean frame.
FAILURE_RECALL_RATIO = 0.5

# Risk thresholds used by the live status
RISK_WARN = 0.4
RISK_FAIL = 0.7
