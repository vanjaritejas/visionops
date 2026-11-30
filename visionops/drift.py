"""Layer 3a: distribution drift, with no labels.

* Per frame: k-nearest-neighbour cosine distance of the detector's embedding to clean
  training frames (deep kNN out-of-distribution score), scaled so a typical clean frame
  scores about 1. `mahalanobis()` is kept for comparison: on our benchmark it scored
  worse than chance (AUROC 0.44 vs 0.63 for kNN), see reports/results.md.
* Per window of frames: Maximum Mean Discrepancy (RBF kernel) between recent
  embeddings and the reference set, and a Kolmogorov-Smirnov test on brightness.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import joblib
import numpy as np
from scipy.stats import ks_2samp
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA


@dataclass
class EmbeddingDrift:
    n_components: int = 16

    def fit(self, ref_embeddings: np.ndarray, ref_brightness: np.ndarray | None = None) -> EmbeddingDrift:
        X = np.asarray(ref_embeddings, np.float64)
        k = int(min(self.n_components, X.shape[0] - 1, X.shape[1]))
        self.pca = PCA(n_components=k, random_state=0).fit(X)
        Z = self.pca.transform(X)
        self.cov = LedoitWolf().fit(Z)
        self.ref_z = Z
        self.mahal_scale = float(np.median(self._mahal(Z))) or 1.0
        # kNN reference: unit vectors; scale by the leave-one-out nearest-neighbour distance.
        self.ref_unit = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        S = self.ref_unit @ self.ref_unit.T
        np.fill_diagonal(S, -np.inf)
        self.scale = float(np.median(1 - S.max(1))) or 1.0
        self.ref_brightness = None if ref_brightness is None else np.asarray(ref_brightness)
        # RBF bandwidth: median pairwise distance of the reference set
        diff = Z[:, None, :] - Z[None, :, :]
        self.gamma = 1.0 / (np.median((diff ** 2).sum(-1)) + 1e-9)
        return self

    def _mahal(self, Z):
        return np.sqrt(np.maximum(self.cov.mahalanobis(Z), 0.0))

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """Per-frame kNN cosine distance to the clean reference; ~1 for in-distribution frames."""
        E = np.atleast_2d(np.asarray(embeddings, np.float64))
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        return (1 - (E @ self.ref_unit.T).max(1)) / self.scale

    def score_leave_out(self, embeddings: np.ndarray, exclude_ref: np.ndarray) -> np.ndarray:
        """Like score(), but frame i ignores reference rows where exclude_ref[i] is True.

        Used for frames whose own clean image is in the reference set (training frames);
        without it, the training signal is optimistic and does not match deployment.
        """
        E = np.atleast_2d(np.asarray(embeddings, np.float64))
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        S = E @ self.ref_unit.T
        S[np.asarray(exclude_ref, bool)] = -np.inf
        return (1 - S.max(1)) / self.scale

    def mahalanobis(self, embeddings: np.ndarray) -> np.ndarray:
        """Alternative per-frame score (PCA + Ledoit-Wolf covariance), kept for comparison."""
        Z = self.pca.transform(np.atleast_2d(np.asarray(embeddings, np.float64)))
        return self._mahal(Z) / self.mahal_scale

    def mmd(self, embeddings: np.ndarray) -> float:
        """Squared MMD between a window of frames and the reference (0 = same distribution)."""
        Y = self.pca.transform(np.atleast_2d(np.asarray(embeddings, np.float64)))
        X = self.ref_z

        def k(a, b):
            d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
            return np.exp(-self.gamma * d)

        return float(k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean())

    def brightness_shift(self, frames_brightness: np.ndarray) -> tuple[float, float]:
        """KS statistic and p-value: has the brightness distribution changed?"""
        if self.ref_brightness is None or len(frames_brightness) < 2:
            return 0.0, 1.0
        r = ks_2samp(self.ref_brightness, frames_brightness)
        return float(r.statistic), float(r.pvalue)

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> EmbeddingDrift:
        return joblib.load(path)


def mean_brightness(frame_bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).mean())
