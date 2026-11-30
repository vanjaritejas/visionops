"""Layer 3b: turn every signal into one probability that the detector is failing.

Signals come from three places:
  * camera health (input):    1 - health/100, cause probabilities
  * detector confidence:      mean/max confidence, share of low-confidence boxes, entropy
  * embedding drift:          Mahalanobis distance from clean frames

A logistic regression, fitted on frames where we know whether the detector failed,
learns how much each signal matters. It stays small and explainable on purpose.
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HEALTH_FEATURES = ["health_risk", "p_fog", "p_glare", "p_rain", "p_soiling", "p_low_light", "p_blur"]
CONF_FEATURES = ["mean_conf", "max_conf", "uncertain_ratio", "mean_entropy", "log_n_kept"]
DRIFT_FEATURES = ["drift"]
ALL_FEATURES = HEALTH_FEATURES + CONF_FEATURES + DRIFT_FEATURES

GROUPS = {
    "camera health only": HEALTH_FEATURES,
    "detector confidence only": CONF_FEATURES,
    "embedding drift only": DRIFT_FEATURES,
    "confidence + drift": CONF_FEATURES + DRIFT_FEATURES,
    "all signals": ALL_FEATURES,
}


def signal_vector(health, det_stats: dict, drift: float) -> dict:
    """Flatten one frame's signals into a dict of named numbers."""
    s = {
        "health_risk": 1.0 - health.health / 100.0,
        "mean_conf": det_stats["mean_conf"],
        "max_conf": det_stats["max_conf"],
        "uncertain_ratio": det_stats["uncertain_ratio"],
        "mean_entropy": det_stats["mean_entropy"],
        "log_n_kept": float(np.log1p(det_stats["n_kept"])),
        "drift": float(drift),
    }
    for c in ("fog", "glare", "rain", "soiling", "low_light", "blur"):
        s[f"p_{c}"] = float(health.probs.get(c, 0.0))
    return s


@dataclass
class RiskModel:
    features: tuple = tuple(ALL_FEATURES)
    kind: str = "logistic"       # "logistic" (explainable) or "gbm" (gradient-boosted trees)
    C: float = 1.0
    warn: float = 0.4            # thresholds, set from training data by calibrate_thresholds()
    fail: float = 0.7

    def fit(self, rows: list[dict], y: np.ndarray) -> RiskModel:
        X = self._X(rows)
        if self.kind == "gbm":
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                      l2_regularization=1.0, random_state=0)
        else:
            self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))
        self.clf.fit(X, y)
        return self

    def calibrate_thresholds(self, scores: np.ndarray, y: np.ndarray,
                             warn_far: float = 0.10, fail_far: float = 0.02) -> None:
        """Pick thresholds that give a target false-alarm rate on non-failing training frames."""
        neg = np.sort(np.asarray(scores)[np.asarray(y) == 0])
        self.warn = float(np.quantile(neg, 1 - warn_far))
        self.fail = float(max(np.quantile(neg, 1 - fail_far), self.warn + 1e-3))

    def _X(self, rows):
        return np.array([[r[f] for f in self.features] for r in rows], np.float64)

    def predict(self, rows: list[dict]) -> np.ndarray:
        return self.clf.predict_proba(self._X(rows))[:, 1]

    def weights(self) -> dict:
        """Standardised logistic-regression weights (empty for the tree model)."""
        if self.kind != "logistic":
            return {}
        lr = self.clf[-1]
        return {f: float(w) for f, w in zip(self.features, lr.coef_[0])}

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> RiskModel:
        return joblib.load(path)
