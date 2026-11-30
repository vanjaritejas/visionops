# VisionOps

**An object detector that knows when it's failing, says why, and learns from its mistakes.**

<p>
  <a href="https://visionops.streamlit.app"><img alt="Open the live web app" src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" height="32"></a>
</p>

**👉 Try it now: [visionops.streamlit.app](https://visionops.streamlit.app)**. Nothing to install: pick a sample or upload a photo, add fog, rain or blur with a slider, and watch the failure risk rise.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

![Fog builds up: the detector loses objects, the monitor's risk rises and the status changes](docs/images/fog_rampup.gif)

<sub>Real output of the pipeline. As fog builds up, YOLO11n loses objects one by one. The failure monitor's risk climbs and the status moves from OK to WARNING before most objects are gone.</sub>

## Why this project

Computer vision models usually work in the lab and then **fail quietly in the real world**. Fog, glare, a dirty lens or a bumped camera can halve a detector's accuracy, and nothing in the output says so: the model still returns boxes, just fewer and worse ones. Teams name this "lab vs reality" gap, the cost of labelling data, and the need for constant monitoring among the biggest problems in production computer vision.

VisionOps asks three questions about every frame:

1. **Can the camera see?** Camera health from 45 classical image-quality features (reused from my [Camera Health Monitor](https://github.com/vanjaritejas/camera-health-monitor)), plus ORB + RANSAC tamper detection.
2. **Is the detector right?** A failure monitor predicts, **without any labels**, whether YOLO11n is missing objects.
3. **How does it get better?** Active learning: label the frames the monitor flags, not random ones, and fine-tune.

## Architecture

```mermaid
flowchart LR
    A[Camera feed] --> B[Layer 1 · Input health<br/>45 image-quality features<br/>ORB + RANSAC tamper check]
    A --> C[Layer 2 · Detector<br/>YOLO11n · PyTorch / ONNX]
    C -- boxes + confidences --> D[Layer 3 · Failure monitor<br/>confidence stats · kNN embedding drift<br/>logistic risk model]
    C -- 256-d backbone embedding --> D
    B -- health + cause --> D
    D -- risky frames --> E[Layer 4 · Active learning<br/>pick → label → fine-tune]
    E -- new weights --> C
    D --> F[FastAPI /metrics<br/>Prometheus → Grafana]
```

| Layer | What it does | Techniques |
|---|---|---|
| Input health | Scores the view 0–100 and names the cause | Laplacian variance, dark channel prior, histograms, gradient-boosted classifier; ORB keypoints + RANSAC homography for a moved camera |
| Detector | Finds objects; one forward pass also gives uncertainty and an embedding | YOLO11n (CSP backbone, PAN-FPN neck, anchor-free head); forward hook on the C2PSA block |
| Failure monitor | Probability that the detector is failing on this frame | Confidence and entropy statistics, deep kNN out-of-distribution distance, MMD and Kolmogorov–Smirnov tests for streams, logistic regression chosen by grouped CV |
| Active learning | Chooses which frames are worth labelling | Risk-ranked selection with a per-scene cap vs random baseline, fine-tuning, MLflow tracking |
| Serving | Real-time API and monitoring | FastAPI, Prometheus metrics, Grafana dashboard, Docker, ONNX Runtime |

## Results

**Benchmark.** COCO128 split **by image** into 64 train and 64 test images. Every image is re-rendered with 6 camera problems (fog, glare, rain, dirt, low light, blur) at 4 severities: 3,200 frames with the original labels. A frame counts as a **failure** when the detector finds less than half of the objects it finds on the same clean image.

### 1. The detector breaks in bad conditions

| Condition | mAP50-95 | vs clean |
|---|---|---|
| clean | **0.512** | |
| glare | 0.426 | −17% |
| low light | 0.409 | −20% |
| dirt on lens | 0.349 | −32% |
| rain | 0.289 | −44% |
| fog | 0.228 | −55% |
| blur | 0.148 | −71% |

### 2. The monitor predicts those failures without labels

Model type and signal set were chosen by **grouped 5-fold cross-validation on the train half**. The test half was scored once.

| Signals used | Test AUROC | Test average precision |
|---|---|---|
| Camera health only | 0.861 | 0.681 |
| Detector confidence only | 0.922 | 0.852 |
| Embedding drift only | 0.587 | 0.295 |
| **All signals (deployed)** | **0.943** | **0.881** |

At the deployed warning threshold (set on training data for a 10% false-alarm rate), the monitor **catches 78% of failures** with **6.9% false alarms**, and only **1.7% on clean frames**.

![Recall falls and predicted risk rises with severity](reports/recall_and_risk_vs_severity.png)

### 3. Active learning

**Question:** with a budget of 150 labelled frames, is it better to label the frames the monitor flags, or random ones? The pool is the degraded train half. Labels come from COCO, standing in for a human reviewer. Every model is scored on the held-out test half.

| Strategy | mAP50-95 degraded | mAP50-95 clean |
|---|---|---|
| Pretrained YOLO11n, no fine-tuning | **0.285** | **0.512** |
| Fine-tune on clean train images only | 0.252 | 0.449 |
| + 150 random degraded frames (2 seeds) | 0.213 / 0.212 | 0.403 / 0.402 |
| + 150 highest-risk degraded frames | 0.202 | 0.378 |

<sub>Frozen backbone (first 10 layers), AdamW, lr 2e-4, 10 epochs. A first attempt that fine-tuned every layer did worse across the board ([results](reports/active_learning_v1/results.md)).</sub>

**This is a negative result, and the setup explains it.** Every fine-tuned model is *worse* than the pretrained one, so this benchmark can't measure fine-tuning gains:

- **The test images were in YOLO11n's training set.** COCO128 is a slice of COCO train2017. The pretrained model has effectively memorized the test half, and any fine-tuning moves it away from that.
- **Risk-based selection picks the hardest frames** (mean severity 0.67, mostly heavy fog and blur), where many labelled objects are barely visible. Those labels teach noise, a known active-learning failure mode. Fixes to try: skip the most extreme frames, mix in uncertainty sampling, and use pseudo-label consistency.

The selection code, MLflow tracking and evaluation are ready for a fair test: fine-tune on **BDD100K** and evaluate on **ACDC**, which the detector has never seen.

### 4. Speed

| | Median latency |
|---|---|
| YOLO11n, PyTorch on Apple M5 GPU (MPS) | 10.5 ms |
| YOLO11n, PyTorch on CPU | 31 ms |
| YOLO11n, ONNX Runtime on CPU | 22 ms (1.4× faster) |

## What I learned (honest findings)

- **I found and fixed a data leak.** Embedding drift first looked strong in cross-validation (AUROC 0.84) but weak on test (0.63). Training frames were being compared with a reference set that contained their *own* clean image. Scoring each training frame with its own image left out made train and test agree. The deployed model, thresholds and active-learning selection all use the leak-free version.
- **"Unusual scene" is not the same as "failing detector".** Across 64 very different scenes, per-frame drift is a weak signal on its own (kNN 0.59, Mahalanobis 0.56). It earns its place over a *stream* from one fixed camera, which is what the MMD window test is for.
- **Confidence is the strongest single signal, but camera health adds the "why".** Combining them gives the best AUROC, and the camera-health model names the cause (fog, glare...), which confidence alone can't.
- **The monitor misses some failures.** Glare and low light reduce recall but barely move the risk score (see the plot): the remaining detections stay confident. These are the next thing to improve.

## Quickstart

```bash
git clone https://github.com/vanjaritejas/visionops.git && cd visionops
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-api.txt
streamlit run streamlit_app.py    # web demo on http://localhost:8501
```

The trained risk and drift models are in `models/`. YOLO11n weights download automatically on first run.

## Reproduce everything

```bash
pip install mlflow onnx onnxruntime onnxslim matplotlib pytest httpx
python scripts/build_benchmark.py      # downloads COCO128 (7 MB), renders 3,200 degraded frames (~1 min)
python scripts/evaluate.py             # signals, risk model, mAP per condition, plots (~5 min on M-series)
python scripts/active_learning.py      # 4 fine-tuning runs, logged to MLflow (~30-60 min)
python scripts/export_onnx.py          # ONNX export + latency comparison
python scripts/make_figures.py         # README figures
pytest -q                              # 9 tests, including the API end to end
mlflow ui                              # browse training runs
```

## API and monitoring

```bash
docker compose up --build
curl -F "file=@app/samples/bus.jpg" localhost:8000/predict
```

| Service | URL |
|---|---|
| FastAPI (interactive docs) | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana dashboard "VisionOps" | http://localhost:3000 |

`/predict` returns the detections, camera health and cause, drift, failure risk and status. `/metrics` exports risk, health, drift, object count, latency histogram and frames by status for Prometheus.

## Deploy the web app

The Streamlit app runs free on **Streamlit Community Cloud** ([live here](https://visionops.streamlit.app)): at [share.streamlit.io](https://share.streamlit.io), create an app from this repo with main file `streamlit_app.py` and Python 3.11. `requirements.txt` installs CPU-only PyTorch, and `packages.txt` adds the system library OpenCV needs.

The API container runs anywhere Docker does (Google Cloud Run, Render, Fly.io, AWS App Runner).

## Project structure

```
visionops/            the package
  detector.py         YOLO11n + embedding hook + confidence statistics
  health.py           camera health (camhealth) + ORB/RANSAC tamper detector
  drift.py            kNN / Mahalanobis drift, MMD, KS test
  risk.py             signals -> failure probability; threshold calibration
  pipeline.py         per-frame pipeline with temporal smoothing and hysteresis
  metrics.py          IoU matching, recall, failure label
streamlit_app.py      Streamlit web app (image, video, results)
api/main.py           FastAPI + Prometheus metrics
scripts/              benchmark, evaluation, active learning, ONNX export, figures, deploy
ops/                  Prometheus config, Grafana dashboard, GitHub Actions CI template (ci.yml.example)
tests/                unit tests + end-to-end API tests
reports/              metrics.json, results.md, plots
```

## Limitations and next steps

- **COCO128 images are part of YOLO11n's training set**, so clean accuracy is optimistic. The degradation drops and failure-prediction results are still meaningful, but the next step is real driving data: train on **BDD100K** (clear weather), test on **ACDC** (real fog, night, rain, snow).
- Degradations are simulated. Real weather also changes the scene itself (wet roads, headlights).
- Labels in the active-learning loop come from COCO, standing in for a human. Next: pre-label with **Grounding DINO + SAM 2** and review in **CVAT**.
- Next models: **RT-DETR** (transformer detector) head to head with YOLO, and **TensorRT** FP16/INT8 on a Jetson.

## License

AGPL-3.0, because VisionOps builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. Sample images are from COCO (CC BY 4.0).
