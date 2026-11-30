import numpy as np
import pytest

from visionops.drift import EmbeddingDrift
from visionops.health import TamperDetector
from visionops.metrics import failure_label, iou_matrix, recall_at_iou
from visionops.risk import ALL_FEATURES, RiskModel


def test_iou_identical_and_disjoint():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
    iou = iou_matrix(a, b)
    assert iou[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert iou[0, 1] == 0.0


def test_recall_respects_class_and_one_to_one():
    gt = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
    gc = np.array([0, 1])
    pred = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], np.float32)
    assert recall_at_iou(gt, gc, pred, np.array([0, 0])) == 0.5   # one GT can't be matched twice
    assert recall_at_iou(gt, gc, pred[:1], np.array([1])) == 0.0  # wrong class
    assert recall_at_iou(gt, gc, np.zeros((0, 4)), np.zeros(0, int)) == 0.0


def test_failure_label():
    assert failure_label(0.2, 0.8, 0.5) == 1
    assert failure_label(0.6, 0.8, 0.5) == 0
    assert failure_label(0.0, 0.0, 0.5) is None


def test_drift_scores_shifted_data_higher():
    # Embeddings are ReLU-like features: clean frames share a direction, a new condition points elsewhere.
    rng = np.random.default_rng(0)
    clean_dir, other_dir = rng.random(64), rng.random(64)
    ref = clean_dir + rng.normal(0, 0.15, (200, 64))
    d = EmbeddingDrift(n_components=8).fit(ref, ref.mean(1))
    same = clean_dir + rng.normal(0, 0.15, (50, 64))
    shifted = other_dir + rng.normal(0, 0.15, (50, 64))
    assert d.score(shifted).mean() > 2 * d.score(same).mean()
    assert d.mmd(shifted) > d.mmd(same)
    # leave-out: excluding a frame's own reference row can only raise its score
    ex = np.zeros((1, len(ref)), bool)
    ex[0, 0] = True
    assert d.score_leave_out(ref[:1], ex)[0] >= d.score(ref[:1])[0]


def test_tamper_detector_flags_a_shifted_camera():
    rng = np.random.default_rng(1)
    base = (rng.random((240, 320)) * 255).astype(np.uint8)
    base = np.dstack([base] * 3)
    t = TamperDetector()
    t.set_reference(base)
    assert not t.check(base).moved
    M = np.float32([[1, 0, 40], [0, 1, 25]])
    import cv2

    moved = cv2.warpAffine(base, M, (320, 240), borderMode=cv2.BORDER_REFLECT)
    r = t.check(moved)
    assert r.moved and r.shift_px > 30


def test_risk_model_learns_obvious_signal():
    rng = np.random.default_rng(2)
    rows, y = [], []
    for _ in range(300):
        bad = rng.random() < 0.5
        r = {f: float(rng.normal()) for f in ALL_FEATURES}
        r["mean_conf"] = float(rng.normal(0.3 if bad else 0.8, 0.1))
        rows.append(r)
        y.append(int(bad))
    m = RiskModel().fit(rows, np.array(y))
    p = m.predict(rows)
    assert p[np.array(y) == 1].mean() > p[np.array(y) == 0].mean() + 0.4
