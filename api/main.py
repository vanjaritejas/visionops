"""REST API with Prometheus metrics.

    uvicorn api.main:app --host 0.0.0.0 --port 8000

POST /predict   multipart image -> detections, camera health, failure risk, status
GET  /healthz   liveness
GET  /metrics   Prometheus scrape endpoint
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from functools import lru_cache

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from visionops import __version__
from visionops.pipeline import VisionOps


@asynccontextmanager
async def lifespan(_app):
    system()  # load models before the first request
    yield


app = FastAPI(title="VisionOps API", version=__version__, lifespan=lifespan)

FRAMES = Counter("visionops_frames_total", "Frames processed", ["status"])
LATENCY = Histogram("visionops_request_seconds", "End-to-end request latency",
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
RISK = Gauge("visionops_failure_risk", "Failure risk of the last frame")
HEALTH = Gauge("visionops_camera_health", "Camera health (0-100) of the last frame")
DRIFT = Gauge("visionops_scene_drift", "Embedding drift of the last frame (1 = normal)")
OBJECTS = Gauge("visionops_objects", "Objects detected in the last frame")


@lru_cache(maxsize=1)
def system() -> VisionOps:
    return VisionOps()


@app.get("/healthz")
def healthz():
    return {"ok": True, "version": __version__}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    t0 = time.perf_counter()
    data = np.frombuffer(await file.read(), np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "could not decode image")
    res = system().process(frame)
    out = res.to_dict()
    FRAMES.labels(res.status).inc()
    RISK.set(res.risk)
    HEALTH.set(res.health.health)
    DRIFT.set(res.drift)
    OBJECTS.set(len(out["detections"]))
    LATENCY.observe(time.perf_counter() - t0)
    return out


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
