"""A dependency-light Bayesian last-layer MLP prototype.

The nonlinear encoder is a deterministic MLP trained only on Jan--Jun 2024.
The output layer is replaced by Bayesian ridge regression over the learned
hidden representation.  This is a real posterior-predictive neural baseline,
but it is intentionally described as *last-layer Bayesian*: it does not put a
variational posterior over every hidden-layer weight.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


@dataclass
class BayesianLastLayerMLP:
    scaler: StandardScaler
    hidden_weights: list[np.ndarray]
    hidden_intercepts: list[np.ndarray]
    bayesian_head: BayesianRidge
    training_summary: dict

    def hidden_features(self, x: np.ndarray) -> np.ndarray:
        values = self.scaler.transform(x)
        for weights, intercepts in zip(self.hidden_weights, self.hidden_intercepts):
            values = np.maximum(0.0, values @ weights + intercepts)
        return values

    def predict_distribution(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, std = self.bayesian_head.predict(self.hidden_features(x), return_std=True)
        return np.asarray(mean, float), np.maximum(np.asarray(std, float), 1e-6)


def fit_bayesian_last_layer_mlp(
    x: np.ndarray,
    y: np.ndarray,
    target_dates: np.ndarray,
    seed: int = 42,
    maximum_epochs: int = 80,
    patience: int = 12,
    stop_days: int = 28,
) -> BayesianLastLayerMLP:
    dates = np.asarray(target_dates, dtype="datetime64[D]")
    cutoff = dates.max() - np.timedelta64(stop_days - 1, "D")
    fit_mask = dates < cutoff
    stop_mask = ~fit_mask
    scaler = StandardScaler().fit(x[fit_mask])
    selection_model = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        batch_size=256,
        shuffle=False,
        max_iter=1,
        random_state=seed,
    )
    best_loss = np.inf
    best_epoch = 0
    best_coefs = None
    best_intercepts = None
    wait = 0
    order = np.lexsort((np.arange(len(dates)), dates))
    fit_order = order[fit_mask[order]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for epoch in range(1, maximum_epochs + 1):
            selection_model.partial_fit(scaler.transform(x[fit_order]), y[fit_order])
            prediction = selection_model.predict(scaler.transform(x[stop_mask]))
            loss = float(np.mean((y[stop_mask] - prediction) ** 2))
            if loss < best_loss - 1e-5:
                best_loss = loss
                best_epoch = epoch
                best_coefs = True
                wait = 0
            else:
                wait += 1
            if wait >= patience:
                break
    if best_coefs is None:
        raise RuntimeError("Bayesian last-layer MLP did not produce a fitted encoder.")
    # Epoch selection uses only the internal chronological split.  Once the
    # epoch count is frozen, refit a fresh scaler and a fresh encoder on every
    # Jan--Jun row for exactly that many epochs, then fit the Bayesian head.
    scaler = StandardScaler().fit(x)
    refit_model = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        batch_size=256,
        shuffle=False,
        max_iter=1,
        random_state=seed,
    )
    full_order = np.lexsort((np.arange(len(dates)), dates))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for _ in range(best_epoch):
            refit_model.partial_fit(scaler.transform(x[full_order]), y[full_order])
    hidden_weights = [weights.copy() for weights in refit_model.coefs_[:-1]]
    hidden_intercepts = [values.copy() for values in refit_model.intercepts_[:-1]]
    hidden = scaler.transform(x)
    for weights, intercepts in zip(hidden_weights, hidden_intercepts):
        hidden = np.maximum(0.0, hidden @ weights + intercepts)
    head = BayesianRidge(compute_score=False).fit(hidden, y)
    return BayesianLastLayerMLP(
        scaler=scaler,
        hidden_weights=hidden_weights,
        hidden_intercepts=hidden_intercepts,
        bayesian_head=head,
        training_summary={
            "architecture": [32, 16],
            "posterior_scope": "Bayesian output layer only",
            "best_epoch": int(best_epoch),
            "epochs_run": int(epoch),
            "training_only_stop_mse_z": best_loss,
            "fit_rows": int(fit_mask.sum()),
            "stop_rows": int(stop_mask.sum()),
            "encoder_refit_rows": int(len(x)),
            "encoder_refit_epochs": int(best_epoch),
            "encoder_refit_after_selection": True,
            "bayesian_head_rows": int(len(x)),
        },
    )
