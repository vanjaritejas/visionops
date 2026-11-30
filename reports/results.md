# VisionOps evaluation

Data: COCO128 split by image (64 train / 64 test), each re-rendered with 6 degradations x 4 severities.

Failure = recall@0.5 < 0.5 x the same image's clean recall. Test frames: 1500, of which 24.0% are failures.

## Detector accuracy by condition

| Condition | mAP50-95 | mAP50 |
|---|---|---|
| clean | 0.512 | 0.677 |
| fog | 0.228 | 0.313 |
| glare | 0.426 | 0.583 |
| rain | 0.289 | 0.398 |
| soiling | 0.349 | 0.521 |
| low_light | 0.409 | 0.544 |
| blur | 0.148 | 0.217 |

## Predicting detector failure without labels

Model type per row is chosen by grouped 5-fold CV on the train half; the test half is scored once.

| Signals used | CV AUROC (logistic / GBM) | Test AUROC | Test average precision |
|---|---|---|---|
| camera health only | 0.744 / 0.722 | 0.861 (logistic) | 0.681 |
| detector confidence only | 0.934 / 0.907 | 0.922 (logistic) | 0.852 |
| embedding drift only | 0.533 / 0.540 | 0.587 (gbm) | 0.295 |
| confidence + drift | 0.933 / 0.900 | 0.928 (logistic) | 0.861 |
| all signals | 0.934 / 0.909 | 0.943 (logistic) | 0.881 |

Per-frame drift on its own (AUROC): kNN cosine (used) 0.633, Mahalanobis (PCA + Ledoit-Wolf) 0.561. Across many different scenes, "unusual scene" is a weak sign of failure; drift is more useful over a stream from one fixed camera (MMD over a window).

## At the deployed warning threshold

- deployed model (chosen by CV on train): all signals, logistic
- test AUROC of deployed model: 0.943
- warn threshold: 0.324
- fail threshold: 0.773
- failures caught (risk >= warn): 78.1%
- false alarms on non-failing frames: 6.9%
- false alarms on clean frames: 1.7%

Detector latency: median 10.5 ms (mps)
