"""Probabilistic regression and direct event-classification baselines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass
class BayesianRidgeDistribution:
    scaler: StandardScaler
    model: BayesianRidge

    def predict_distribution(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, std = self.model.predict(self.scaler.transform(x), return_std=True)
        return np.asarray(mean, float), np.maximum(np.asarray(std, float), 1e-6)


def fit_bayesian_ridge_distribution(x: np.ndarray, y: np.ndarray) -> BayesianRidgeDistribution:
    scaler = StandardScaler().fit(x)
    model = BayesianRidge(compute_score=False).fit(scaler.transform(x), y)
    return BayesianRidgeDistribution(scaler=scaler, model=model)


@dataclass
class EventClassifier:
    scaler: StandardScaler | None
    model: object
    constant_probability: float | None = None

    def predict_probability(self, x: np.ndarray) -> np.ndarray:
        if self.constant_probability is not None:
            return np.full(len(x), self.constant_probability, dtype=float)
        transformed = self.scaler.transform(x) if self.scaler is not None else x
        return np.clip(self.model.predict_proba(transformed)[:, 1], 1e-6, 1 - 1e-6)


def _smoothed_prevalence(y: np.ndarray) -> float:
    return float((np.sum(y) + 1.0) / (len(y) + 2.0))


def fit_logistic_event_classifier(x: np.ndarray, y: np.ndarray, seed: int) -> EventClassifier:
    y = np.asarray(y, dtype=int)
    if np.unique(y).size < 2:
        return EventClassifier(None, None, _smoothed_prevalence(y))
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(
        C=1.0,
        max_iter=500,
        class_weight=None,
        random_state=seed,
    ).fit(scaler.transform(x), y)
    return EventClassifier(scaler, model)


def fit_random_forest_event_classifier(x: np.ndarray, y: np.ndarray, seed: int) -> EventClassifier:
    y = np.asarray(y, dtype=int)
    if np.unique(y).size < 2:
        return EventClassifier(None, None, _smoothed_prevalence(y))
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=10,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    ).fit(x, y)
    model.n_jobs = 1
    return EventClassifier(None, model)


@dataclass
class TransitionRiskBaseline:
    """Training-only event rates conditional on current state and horizon."""

    probability_by_state_horizon: dict[tuple[int, int], float]

    def predict_probability(self, current_below: np.ndarray, horizon: np.ndarray) -> np.ndarray:
        return np.asarray(
            [self.probability_by_state_horizon[(int(state), int(step))] for state, step in zip(current_below, horizon)],
            float,
        )


def fit_transition_risk_baseline(facilities: dict, threshold: float, maximum_horizon: int = 7) -> TransitionRiskBaseline:
    counts: dict[tuple[int, int], list[int]] = {
        (state, horizon): [] for state in (0, 1) for horizon in range(1, maximum_horizon + 1)
    }
    for item in facilities.values():
        raw = item.train_z * item.std + item.mean
        for origin_index in range(14, len(raw) - maximum_horizon + 1):
            current_below = int(raw[origin_index - 1] < threshold)
            for horizon in range(1, maximum_horizon + 1):
                counts[(current_below, horizon)].append(int(raw[origin_index + horizon - 1] < threshold))
    probabilities = {
        key: float((np.sum(values) + 1.0) / (len(values) + 2.0)) for key, values in counts.items()
    }
    return TransitionRiskBaseline(probabilities)
