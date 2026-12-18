"""Q4-only probability calibration and frozen alert-cutoff selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(probability: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(probability, float), 1e-6, 1 - 1e-6)
    return np.log(values / (1.0 - values))


@dataclass(frozen=True)
class PlattCalibrator:
    coefficient: float
    intercept: float
    identity: bool = False

    def predict(self, probability: np.ndarray) -> np.ndarray:
        values = np.clip(np.asarray(probability, float), 1e-6, 1 - 1e-6)
        if self.identity:
            return values
        score = self.coefficient * _logit(values) + self.intercept
        return np.clip(1.0 / (1.0 + np.exp(-score)), 1e-6, 1 - 1e-6)


def fit_platt_calibrator(probability: np.ndarray, actual: np.ndarray) -> PlattCalibrator:
    probability = np.asarray(probability, float)
    actual = np.asarray(actual, int)
    valid = np.isfinite(probability) & np.isfinite(actual)
    if np.unique(actual[valid]).size < 2:
        return PlattCalibrator(1.0, 0.0, True)
    model = LogisticRegression(C=1e6, max_iter=500, random_state=42).fit(
        _logit(probability[valid]).reshape(-1, 1), actual[valid]
    )
    return PlattCalibrator(float(model.coef_[0, 0]), float(model.intercept_[0]), False)


def select_youden_cutoff(probability: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    probability = np.asarray(probability, float)
    actual = np.asarray(actual, int)
    valid = np.isfinite(probability) & np.isfinite(actual)
    probability = probability[valid]
    actual = actual[valid]
    if np.unique(actual).size < 2:
        return 0.5, np.nan
    candidates = np.unique(np.r_[0.01, np.linspace(0.02, 0.98, 97), 0.99])
    best_cutoff = 0.5
    best_j = -np.inf
    for cutoff in candidates:
        alert = probability >= cutoff
        sensitivity = np.mean(alert[actual == 1])
        specificity = np.mean(~alert[actual == 0])
        score = sensitivity + specificity - 1.0
        if score > best_j + 1e-12 or (np.isclose(score, best_j) and abs(cutoff - 0.5) < abs(best_cutoff - 0.5)):
            best_cutoff = float(cutoff)
            best_j = float(score)
    return best_cutoff, best_j
