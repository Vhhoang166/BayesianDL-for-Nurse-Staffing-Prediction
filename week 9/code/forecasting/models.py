"""Classical local baselines and a chronological-early-stopped MLP."""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


@dataclass
class ScaledPredictor:
    scaler: StandardScaler
    model: object

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(self.scaler.transform(x)), dtype=float)


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> ScaledPredictor:
    scaler = StandardScaler().fit(x)
    return ScaledPredictor(scaler, Ridge(alpha=alpha).fit(scaler.transform(x), y))


def fit_bayesian_ridge(x: np.ndarray, y: np.ndarray) -> ScaledPredictor:
    scaler = StandardScaler().fit(x)
    return ScaledPredictor(scaler, BayesianRidge().fit(scaler.transform(x), y))


def fit_random_forest(
    x: np.ndarray, y: np.ndarray, estimators: int, max_depth: int, seed: int,
    n_jobs: int = 1,
) -> ScaledPredictor:
    scaler = StandardScaler().fit(x)
    model = RandomForestRegressor(
        n_estimators=estimators, max_depth=max_depth, min_samples_leaf=3,
        random_state=seed, n_jobs=n_jobs,
    ).fit(scaler.transform(x), y)
    # Rolling-origin evaluation predicts one row at a time. Parallel prediction
    # adds substantial joblib overhead, so use parallelism only for fitting.
    model.n_jobs = 1
    return ScaledPredictor(scaler, model)


def fit_chronological_mlp(
    x: np.ndarray,
    y: np.ndarray,
    candidate: dict,
    stop_days: int,
    patience: int,
    maximum_epochs: int,
    seed: int,
) -> tuple[ScaledPredictor, dict]:
    """Stop on the final training-only block; validation outcomes never drive epochs."""
    if len(x) <= stop_days + 20:
        raise ValueError("Not enough training samples for chronological MLP early stopping.")
    split = len(x) - stop_days
    x_fit, y_fit = x[:split], y[:split]
    x_stop, y_stop = x[split:], y[split:]
    scaler = StandardScaler().fit(x_fit)
    model = MLPRegressor(
        hidden_layer_sizes=tuple(candidate["hidden_layers"]), activation="relu",
        solver="adam", alpha=float(candidate["alpha"]),
        learning_rate_init=float(candidate["learning_rate_init"]),
        batch_size=min(32, len(x_fit)), shuffle=False, max_iter=1,
        warm_start=False, random_state=seed,
    )
    best_loss = np.inf
    best_epoch = 1
    best_coefs = None
    best_intercepts = None
    wait = 0
    epoch = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for epoch in range(1, maximum_epochs + 1):
            # partial_fit preserves Adam's optimizer state across epochs.
            model.partial_fit(scaler.transform(x_fit), y_fit)
            predictions = model.predict(scaler.transform(x_stop))
            loss = float(np.mean((y_stop - predictions) ** 2))
            if loss < best_loss - 1e-5:
                best_loss = loss
                best_epoch = epoch
                best_coefs = copy.deepcopy(model.coefs_)
                best_intercepts = copy.deepcopy(model.intercepts_)
                wait = 0
            else:
                wait += 1
            if wait >= patience:
                break
    model.coefs_ = best_coefs
    model.intercepts_ = best_intercepts
    return ScaledPredictor(scaler, model), {
        "best_epoch": best_epoch,
        "training_only_stop_mse_z": best_loss,
        "epochs_run": epoch,
        "fit_rows": len(x_fit),
        "early_stop_rows": len(x_stop),
    }
