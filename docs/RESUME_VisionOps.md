# VisionOps: Resume Content Kit

Everything you need to put VisionOps on a resume, LinkedIn, portfolio or in an interview.
Each number here comes from the repo's `reports/metrics.json` and README, so you can defend all of them.

- **Live app:** https://visionops.streamlit.app
- **Code:** https://github.com/vanjaritejas/visionops

---

## 1. Title options

Pick one for the resume project heading.

| Style | Title |
|---|---|
| **Recommended** | **VisionOps: Self-Monitoring Object Detection for Real-World Camera Failures** |
| Production / MLOps roles | VisionOps: Production CV Pipeline with Label-Free Failure Detection and Monitoring |
| Research-leaning roles | Predicting Object Detector Failure Without Labels Under Adverse Conditions |
| Autonomous driving / robotics | Robust Perception Monitoring: Detecting When a Detector Can't See, and Why |
| Short (one line) | VisionOps: A Detector That Knows When It's Failing |

**Resume heading line (copy-paste):**

> **VisionOps: Self-Monitoring Object Detection** | PyTorch, YOLO11, OpenCV, scikit-learn, FastAPI, Prometheus, Docker | [Live demo](https://visionops.streamlit.app) · [GitHub](https://github.com/vanjaritejas/visionops)

---

## 2. One-line pitch (for summary, LinkedIn, or interview opener)

> I built a system that watches a YOLO object detector in real time and predicts, **without any ground-truth labels**, when it is failing because of fog, rain, glare, blur, a dirty lens or a moved camera. It names the cause, catching **78% of failures at a 1.7% false-alarm rate on clean frames (AUROC 0.943)**.

**30-second version:**

> Vision models work in the lab and fail quietly in the field: they still return boxes, just fewer and wrong ones. VisionOps adds a failure monitor around YOLO11n. It fuses three signals: classical camera-health features, the detector's own confidence statistics, and deep embedding drift from a forward hook in the backbone. A calibrated risk model turns them into one failure probability. I built a 3,200-frame weather benchmark to evaluate it, found and fixed a data leak, ran an active-learning experiment, and deployed it as a live web app plus a FastAPI service with Prometheus and Grafana monitoring.

---

## 3. Resume bullets

Pick **3–4** for the resume. Every bullet follows *action → technique → measurable result*.

### Core (use these first)

- **Built a label-free failure monitor for YOLO11n** that fuses camera-health features, detector confidence/entropy statistics and kNN backbone-embedding drift into a calibrated risk score, **predicting detector failure with 0.943 AUROC** and catching **78% of failures at 1.7% false alarms** on clean frames.
- **Designed a 3,200-frame adverse-condition benchmark** (6 camera faults × 4 severities on COCO, split by image) that showed YOLO11n losing **up to 71% mAP50-95** under blur and **55% under fog**, which quantifies the lab-to-field gap.
- **Extracted 256-d deep features via a PyTorch forward hook** on YOLO11's C2PSA attention block and compared kNN cosine, Mahalanobis (PCA + Ledoit-Wolf), MMD and KS-test drift detectors for out-of-distribution detection.
- **Found and fixed a train/test data leak** in drift scoring (CV AUROC 0.84 vs test 0.63) with leave-one-image-out referencing. Model selection then used **grouped 5-fold CV**, with alert thresholds calibrated on out-of-fold scores for target false-alarm rates.

### Engineering / MLOps

- **Deployed a real-time inference service** (FastAPI + Prometheus metrics + Grafana dashboard, containerized with Docker Compose) and a **public Streamlit web app** for image and video analysis. Optimized it for a shared CPU server with cgroup-aware thread limits, frame sampling and result caching.
- **Exported the detector to ONNX**, cutting CPU latency **1.4×** (31 → 22 ms per frame). Added EMA smoothing and hysteresis so video alerts don't flicker.
- **Ran an active-learning study** (risk-based vs random frame selection, fine-tuning with frozen backbone, MLflow tracking) and diagnosed a negative result: benchmark images overlapped the pretrained model's training set.

### Classical CV (shows breadth)

- **Implemented camera tamper detection** with ORB keypoints, Hamming matching and RANSAC homography, flagging shifts > 25 px, rotations > 3° or low inlier ratios. Reused a 45-feature image-quality model (Laplacian variance, dark channel prior, histograms, gradient boosting) to name the fault cause.

### Short versions (if space is tight)

- Built a label-free failure monitor for a YOLO11 detector (**0.943 AUROC**, 78% recall at 1.7% clean false alarms) by fusing camera-health, confidence and deep-embedding drift signals.
- Built a 3,200-frame weather benchmark showing up to 71% mAP loss. Deployed a live Streamlit app and a FastAPI + Prometheus + Grafana service, with ONNX export (1.4× faster on CPU).

---

## 4. Skills section

Copy the lines that match the job.

**Computer Vision:** Object detection (YOLO11, anchor-free heads, PAN-FPN), feature extraction from CNN/attention backbones, out-of-distribution detection, image-quality assessment, image degradation modelling (fog, rain, glare, blur, low light, lens soiling), keypoint matching, homography estimation, mAP/IoU evaluation

**Machine Learning:** Uncertainty estimation, distribution-shift detection (kNN, Mahalanobis, MMD, KS test), logistic regression, gradient boosting, grouped cross-validation, threshold calibration, active learning, transfer learning / fine-tuning, leakage detection

**Deep Learning Frameworks:** PyTorch, Ultralytics YOLO, ONNX, ONNX Runtime

**Classical CV / Imaging:** OpenCV (ORB, BFMatcher, RANSAC, Laplacian, histograms), scikit-image, dark channel prior

**MLOps & Deployment:** FastAPI, Docker, Docker Compose, Prometheus, Grafana, MLflow, Streamlit Community Cloud, model export and latency benchmarking

**Engineering:** Python, NumPy, pandas, SciPy, scikit-learn, pytest, ruff, Git/GitHub, reproducible experiment scripts

---

## 5. Tools and frameworks: what each one did in this project

Useful for interviews ("why did you use X?").

| Tool / Framework | Role in VisionOps |
|---|---|
| **PyTorch** | Runs YOLO11n; forward hook pulls a 256-d embedding from the backbone in the same pass |
| **Ultralytics YOLO11n** | The detector being monitored; also used for mAP evaluation and fine-tuning |
| **OpenCV** | Video I/O, degradations, ORB + RANSAC tamper detection, overlays |
| **scikit-learn** | Risk model (logistic regression / gradient boosting), GroupKFold CV, PCA, Ledoit-Wolf covariance |
| **SciPy** | KS test for brightness shift, statistics |
| **camhealth** (my earlier project) | 45 classical image-quality features plus a cause classifier |
| **ONNX / ONNX Runtime** | Export and CPU speed-up (1.4×) |
| **MLflow** | Tracks active-learning fine-tuning runs |
| **FastAPI** | `/predict`, `/healthz`, `/metrics` endpoints |
| **Prometheus + Grafana** | Live risk, health, drift, latency and status dashboards |
| **Docker / Compose** | One-command stack: API + Prometheus + Grafana |
| **Streamlit** | Public web demo (image, video, results tabs) |
| **pytest, ruff** | 9 unit and end-to-end API tests; linting |

---

## 6. Architecture diagram

GitHub, Notion and most Markdown viewers render this Mermaid diagram.

```mermaid
flowchart LR
    A[Camera frame] --> B[Layer 1: Camera health<br/>45 image-quality features<br/>ORB + RANSAC tamper check]
    A --> C[Layer 2: Detector<br/>YOLO11n, PyTorch / ONNX]
    C -- boxes + confidences --> D[Layer 3: Failure monitor<br/>confidence stats + kNN drift<br/>calibrated risk model]
    C -- 256-d embedding via forward hook --> D
    B -- health score + cause --> D
    D --> S{Status<br/>OK / WARNING / FAILURE LIKELY}
    D -- risky frames --> E[Layer 4: Active learning<br/>select, label, fine-tune]
    E -- new weights --> C
    S --> F[FastAPI /metrics<br/>Prometheus to Grafana]
    S --> G[Streamlit web app]
```

**Plain-text version** (for places that don't render Mermaid):

```
 Camera frame
     │
     ├──► [1] Camera Health ──── health 0-100 + cause (fog/glare/blur/...)
     │        45 classical features, ORB+RANSAC tamper check           │
     │                                                                 ▼
     └──► [2] YOLO11n detector ── boxes, confidences ──► [3] Failure Monitor
              (PyTorch / ONNX)  ── 256-d embedding ───►   confidence stats
                                                          + kNN drift
                                                          + risk model
                                                              │
                                   ┌──────────────────────────┼─────────────┐
                                   ▼                          ▼             ▼
                         OK / WARNING / FAILURE      [4] Active learning   API /metrics
                         (EMA + hysteresis)          pick → label →        Prometheus
                                                     fine-tune             → Grafana
```

---

## 7. Pipeline: what happens to every frame

1. **Input check (classical CV).** Compute 45 image-quality features (sharpness via Laplacian variance, haze via dark channel prior, brightness and contrast histograms, glare and saturation ratios). A gradient-boosted classifier outputs a **health score (0–100)** and **cause**. ORB + RANSAC homography against a reference frame flags a **moved or tampered camera**.
2. **Detection (deep learning).** YOLO11n runs once. That single pass yields **boxes**, **per-box confidences**, and, via a forward hook on layer 10 (C2PSA), a **256-d global embedding**.
3. **Signal extraction.**
   - *Confidence signals:* mean and max confidence, share of uncertain boxes, entropy, number of kept boxes.
   - *Drift signal:* kNN cosine distance of the embedding to a clean reference set, scaled by the reference's own spread.
   - *Health signals:* health score plus per-cause probabilities.
4. **Risk model.** A logistic regression (chosen over gradient boosting by grouped CV) maps the signal vector to a **probability that the detector is failing**.
5. **Decision.** Thresholds are calibrated on out-of-fold training scores (**warn at 10% FAR, fail at 2% FAR**). On video, **EMA smoothing + hysteresis** stops the status from flickering.
6. **Act.** Expose metrics to Prometheus and Grafana, show the result in the web app, and queue high-risk frames for labelling (active learning).

**Definition of failure (the label for training and evaluation):** the detector's recall@IoU 0.5 on a degraded frame drops below **half** of its recall on the same clean image.

---

## 8. Key logic and design decisions (interview talking points)

| Decision | Why |
|---|---|
| **Predict failure without labels** | In production you never have ground truth for live frames. The monitor uses only what the model and image already give you. |
| **Fuse three signal families** | Confidence alone gave 0.922 AUROC, health alone 0.861, all combined 0.943. Health also explains **why**, which confidence can't. |
| **Forward hook, not a second model** | The embedding comes free from the same YOLO pass, so there's no extra latency. |
| **kNN cosine over Mahalanobis** | Mahalanobis scored below chance (0.44) on this data. kNN makes no Gaussian assumption. |
| **Split by image, grouped CV** | All degraded versions of one image stay in the same fold. Otherwise the model memorizes scenes. |
| **Leave-one-image-out drift** | Fixed a leak: each training frame was being compared with its own clean image. |
| **Calibrate thresholds to false-alarm rates** | Operators care about "how often will this page me for nothing?", not about raw probabilities. |
| **Hysteresis + EMA on video** | Real alert systems must not flicker between OK and WARNING every frame. |
| **Report the negative result** | The active-learning loss is explained (test-set overlap with COCO pretraining) instead of hidden. Interviewers value this. |

---

## 9. Results at a glance

| Metric | Value |
|---|---|
| Failure prediction, test AUROC (all signals) | **0.943** |
| Failure prediction, test average precision | **0.881** |
| Failures caught at warning level | **78%** |
| False alarms overall / on clean frames | **6.9% / 1.7%** |
| Benchmark size | **3,200 frames**, 6 faults × 4 severities |
| mAP50-95 clean → fog / blur | **0.512 → 0.228 / 0.148** (−55% / −71%) |
| Latency: PyTorch CPU → ONNX Runtime CPU | **31 → 22 ms** (1.4×) |
| Latency on Apple GPU (MPS) | **10.5 ms** |
| Tests | 9 (unit + end-to-end API) |

**Signal ablation (test AUROC):** camera health 0.861 · confidence 0.922 · drift 0.587 · **all 0.943**

---

## 10. Industry problems it maps to

Use these to tailor the project to each company.

| Industry | How VisionOps applies |
|---|---|
| **Autonomous driving / ADAS** | Know when perception is degraded by fog, glare or a dirty lens, and hand control back or slow down |
| **Robotics / warehouses** | Flag cameras that are blocked, moved or blurred before picks fail |
| **Video surveillance / smart cities** | Detect tampered or obscured cameras across large fleets without manual checks |
| **Manufacturing inspection** | Catch lighting changes or lens contamination that silently lower defect recall |
| **Drones / agriculture** | Monitor detection reliability as weather and light change in the field |
| **ML platform / MLOps teams** | Label-free model monitoring, drift detection and alerting in production |

---

## 11. Interview Q&A prep

**Q: How do you know the detector is failing if you have no labels?**
A: I learned the relationship offline. On a benchmark with labels I defined failure as recall dropping below half of the clean recall, then trained a model that predicts it from label-free signals: confidence statistics, embedding drift and image quality. At run time only those signals are needed.

**Q: What was the hardest bug?**
A: A data leak in drift scoring. Cross-validation said 0.84 AUROC but the test set said 0.63. Training frames were compared with a reference set containing their own clean image. Leave-one-image-out scoring made CV and test agree.

**Q: What doesn't work yet?**
A: Glare and low light lower recall but barely move risk, because the remaining boxes stay confident. Active learning didn't help on COCO128 because those images were in YOLO's training set. The fix is training on BDD100K and testing on ACDC (real fog, night, rain).

**Q: What would you do next?**
A: Evaluate on real adverse-weather data (ACDC), compare RT-DETR against YOLO, auto-label with Grounding DINO + SAM 2, and deploy with TensorRT on a Jetson.

---

## 12. Extra lines for LinkedIn / portfolio

- **LinkedIn project description:**
  > A production-style computer vision system that monitors a YOLO11 object detector and predicts, without labels, when fog, glare, blur, rain or a dirty lens make it fail (0.943 AUROC). It includes a 3,200-frame weather benchmark, active-learning experiments, ONNX export, a FastAPI + Prometheus + Grafana service, and a live web demo.
- **Hashtags / keywords for ATS:** computer vision, object detection, YOLO, PyTorch, OpenCV, out-of-distribution detection, model monitoring, drift detection, MLOps, ONNX, FastAPI, Docker, Prometheus, Grafana, MLflow, active learning, uncertainty estimation, autonomous driving, robustness
- **Related project to list next to it:** *Camera Health Monitor*: classical-CV camera fault classifier (45 features, gradient boosting). VisionOps builds on it.

---

> **Honesty note for interviews:** the Docker Compose stack is written but was not run on my Mac (Docker isn't installed there). The API itself is tested end to end with pytest. The weather is simulated on COCO images, not real driving footage. Say this if asked. It reads as maturity, not weakness.
