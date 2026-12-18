"""Model fitting and Jan-June/July-September hyperparameter selection."""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .week10_features import feature_vector, supervised_arrays


@dataclass
class ScaledRegressor:
    x_scaler: StandardScaler
    model: object
    y_mean: float = 0.0
    y_std: float = 1.0

    def predict(self, x: np.ndarray) -> np.ndarray:
        prediction = np.asarray(self.model.predict(self.x_scaler.transform(x)), dtype=float)
        return self.y_mean + self.y_std * prediction


def rolling_one_step_mae(model, full_values: np.ndarray, validation_start_index: int) -> float:
    errors = []
    for index in range(validation_start_index, len(full_values)):
        prediction = float(model.predict(feature_vector(full_values[:index]).reshape(1, -1))[0])
        errors.append(abs(full_values[index] - prediction))
    return float(np.mean(errors))


def fit_scaled(estimator, x: np.ndarray, y: np.ndarray, scale_y: bool = False) -> ScaledRegressor:
    x_scaler = StandardScaler().fit(x)
    y_mean = float(y.mean()) if scale_y else 0.0
    y_std = float(y.std(ddof=0)) if scale_y else 1.0
    if y_std < 1e-8:
        y_std = 1.0
    estimator.fit(x_scaler.transform(x), (y - y_mean) / y_std)
    return ScaledRegressor(x_scaler, estimator, y_mean, y_std)


def select_standard_model(name: str, fit_values: np.ndarray, validation_values: np.ndarray, seed: int):
    full = np.r_[fit_values, validation_values]
    x_fit, y_fit = supervised_arrays(fit_values)
    validation_start = len(fit_values)
    if name == "Ridge":
        candidates = [(f"alpha={alpha}", Ridge(alpha=alpha)) for alpha in [0.1, 1.0, 10.0, 100.0]]
        scale_y = False
    elif name == "Lasso":
        candidates = [(f"alpha={alpha}", Lasso(alpha=alpha, max_iter=50000)) for alpha in [0.001, 0.01, 0.1, 1.0]]
        scale_y = True
    elif name == "Decision Tree":
        candidates = [
            ("depth=3", DecisionTreeRegressor(max_depth=3, min_samples_leaf=3, random_state=seed)),
            ("depth=5", DecisionTreeRegressor(max_depth=5, min_samples_leaf=3, random_state=seed)),
            ("depth=None", DecisionTreeRegressor(max_depth=None, min_samples_leaf=3, random_state=seed)),
        ]
        scale_y = False
    elif name == "Random Forest":
        candidates = [
            ("trees=150,depth=4", RandomForestRegressor(n_estimators=150, max_depth=4, min_samples_leaf=3, random_state=seed, n_jobs=-1)),
            ("trees=200,depth=None", RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=3, random_state=seed, n_jobs=-1)),
        ]
        scale_y = False
    elif name == "Gradient Boosting":
        candidates = [
            ("depth=2,l2=1", HistGradientBoostingRegressor(max_iter=150, max_depth=2, l2_regularization=1.0, random_state=seed)),
            ("depth=3,l2=1", HistGradientBoostingRegressor(max_iter=150, max_depth=3, l2_regularization=1.0, random_state=seed)),
        ]
        scale_y = False
    elif name == "SVR":
        candidates = [(f"C={c},epsilon=0.1", SVR(C=c, epsilon=0.1, gamma="scale")) for c in [1.0, 10.0, 100.0]]
        scale_y = True
    elif name == "AutoReg":
        candidates = [(f"lags={p}", Ridge(alpha=1e-8)) for p in [1, 7, 14]]
        scale_y = False
    else:
        raise ValueError(name)

    scores = []
    fitted = []
    for label, estimator in candidates:
        if name == "AutoReg":
            p = int(label.split("=")[1])
            model = fit_scaled(estimator, x_fit[:, :p], y_fit, scale_y=False)
            original_predict = model.predict
            model.predict = lambda x, original_predict=original_predict, p=p: original_predict(x[:, :p])
        else:
            model = fit_scaled(estimator, x_fit, y_fit, scale_y=scale_y)
        score = rolling_one_step_mae(model, full, validation_start)
        scores.append((score, label))
        fitted.append((score, label, estimator, scale_y))
    best_score, best_label, best_estimator, best_scale_y = min(fitted, key=lambda item: item[0])
    x_full, y_full = supervised_arrays(full)
    if name == "AutoReg":
        p = int(best_label.split("=")[1])
        final = fit_scaled(clone(best_estimator), x_full[:, :p], y_full)
        original_predict = final.predict
        final.predict = lambda x, original_predict=original_predict, p=p: original_predict(x[:, :p])
    else:
        final = fit_scaled(clone(best_estimator), x_full, y_full, scale_y=best_scale_y)
    return final, {"selected_setting": best_label, "validation_mae": best_score}


def select_mlp(fit_values: np.ndarray, validation_values: np.ndarray, seed: int):
    x_fit, y_fit = supervised_arrays(fit_values)
    full = np.r_[fit_values, validation_values]
    validation_start = len(fit_values)
    candidates = [
        {"hidden": (32, 16), "alpha": 1e-4, "lr": 0.001},
        {"hidden": (32,), "alpha": 1e-3, "lr": 0.001},
    ]
    candidate_rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for candidate in candidates:
            x_scaler = StandardScaler().fit(x_fit)
            y_mean, y_std = float(y_fit.mean()), max(float(y_fit.std(ddof=0)), 1e-8)
            model = MLPRegressor(
                hidden_layer_sizes=candidate["hidden"], alpha=candidate["alpha"],
                learning_rate_init=candidate["lr"], batch_size=32, shuffle=False,
                max_iter=1, random_state=seed,
            )
            best = (np.inf, 1, None, None)
            wait = 0
            for epoch in range(1, 301):
                model.partial_fit(x_scaler.transform(x_fit), (y_fit - y_mean) / y_std)
                wrapped = ScaledRegressor(x_scaler, model, y_mean, y_std)
                score = rolling_one_step_mae(wrapped, full, validation_start)
                if score < best[0] - 1e-4:
                    best = (score, epoch, copy.deepcopy(model.coefs_), copy.deepcopy(model.intercepts_))
                    wait = 0
                else:
                    wait += 1
                if wait >= 25:
                    break
            candidate_rows.append((best[0], candidate, best[1]))
    score, candidate, epochs = min(candidate_rows, key=lambda item: item[0])
    x_full, y_full = supervised_arrays(full)
    x_scaler = StandardScaler().fit(x_full)
    y_mean, y_std = float(y_full.mean()), max(float(y_full.std(ddof=0)), 1e-8)
    final = MLPRegressor(
        hidden_layer_sizes=candidate["hidden"], alpha=candidate["alpha"],
        learning_rate_init=candidate["lr"], batch_size=32, shuffle=False,
        max_iter=1, random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for _ in range(epochs):
            final.partial_fit(x_scaler.transform(x_full), (y_full - y_mean) / y_std)
    return ScaledRegressor(x_scaler, final, y_mean, y_std), {
        "selected_setting": f"hidden={candidate['hidden']},alpha={candidate['alpha']},lr={candidate['lr']}",
        "selected_epochs": epochs,
        "validation_mae": score,
    }
