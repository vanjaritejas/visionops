"""End-to-end: real detector, real camera-health model, real risk model, through the HTTP API."""
from pathlib import Path

import cv2
import pytest

from visionops import config

pytestmark = pytest.mark.skipif(
    not (config.RISK_MODEL.exists() and config.DRIFT_MODEL.exists()),
    reason="run scripts/evaluate.py first to create the risk and drift models",
)

SAMPLE = next((Path(config.ROOT) / "app" / "samples").glob("*.jpg"))


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        yield c


def test_predict_clean_image(client):
    with open(SAMPLE, "rb") as f:
        r = client.post("/predict", files={"file": ("x.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    out = r.json()
    assert out["status"] in {"OK", "WARNING", "FAILURE LIKELY"}
    assert 0 <= out["risk"] <= 1
    assert len(out["detections"]) > 0


def test_heavy_fog_raises_risk(client):
    from camhealth.degradations import apply_degradation

    img = cv2.imread(str(SAMPLE))
    risks = []
    for im in (img, apply_degradation(img, "fog", 0.9, seed=1)):
        ok, buf = cv2.imencode(".jpg", im)
        risks.append(client.post("/predict", files={"file": ("x.jpg", buf.tobytes(), "image/jpeg")}).json()["risk"])
    assert risks[1] > risks[0]


def test_bad_upload_and_metrics(client):
    assert client.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 400
    m = client.get("/metrics").text
    assert "visionops_failure_risk" in m and "visionops_frames_total" in m
