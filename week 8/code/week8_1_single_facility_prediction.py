"""
Week 8: single-facility staffing prediction pilot.

Purpose
-------
Use the Week 7 CNA composite clusters as the bridge from exploratory
clustering to prediction. The pilot selects one clean facility, uses Q1 2025
as the historical window, predicts April-May 2025 CNA minutes per resident, and
evaluates point accuracy and interval accuracy.

The script is intentionally self-contained. It does not require sklearn,
xgboost, torch, pymc, or statsmodels, so the pilot can run in the current
workspace before heavier Bayesian deep-learning packages are introduced.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
DATA_DIR = ROOT / "dataset"
WEEK7_DIR = ROOT / 'week 7' / 'visualizations'
OUT_DIR = ROOT / 'week 8' / 'visualizations'
REPORT_DIR = ROOT / 'week 8' / 'documents'

Q1_FILE = DATA_DIR / "pbj_data_florida_with_rating_q1_2025.csv"
Q2_FILE = DATA_DIR / "pbj_data_florida_with_rating_q2_2025.csv"
CNA_CLUSTER_DIR = (
    WEEK7_DIR
    / "selected_clean_composite_clusters"
    / "cna_grid_clean_dtw25_corr10_level65_complete_t0p21"
)
CNA_ASSIGNMENT_FILE = CNA_CLUSTER_DIR / "cluster_assignment.csv"
CNA_STATS_FILE = CNA_CLUSTER_DIR / "facility_cluster_stats.csv"

DATE_COL = "WorkDate"
FACILITY_COL = "PROVNUM"
OUTCOME_HOURS_COL = "Hrs_CNA"
OUTCOME_NAME = "CNA minutes per resident"
INTERVAL_ALPHA = 0.10  # 90% prediction interval for MIS.
RANDOM_SEED = 42
PREDICTION_START = pd.Timestamp("2025-04-01")
PREDICTION_END = pd.Timestamp("2025-05-31")
DEFAULT_PEER_GROUP_SIZE = 55
MC_DROPOUT_SAMPLES = 200
RANDOM_PEER_REPEATS = 30
MULTI_FACILITY_TARGET = 8
Q1_COMPOSITE_CANDIDATE_SIZE = 140
MULTI_Q1_COMPOSITE_CANDIDATE_SIZE = 70
Q1_DTW_WINDOW_DAYS = 14
Q1_COMPOSITE_WEIGHTS = {"dtw_z": 0.25, "corr_z": 0.10, "level_diff": 0.65}


def reset_output_dir() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "week8_figures").mkdir(parents=True, exist_ok=True)


def load_quarter(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL].astype(str), format="%Y%m%d")
    df[FACILITY_COL] = df[FACILITY_COL].astype(str)
    df["cna_minutes_per_resident"] = np.where(
        df["MDScensus"].astype(float) > 0,
        df[OUTCOME_HOURS_COL].astype(float) * 60.0 / df["MDScensus"].astype(float),
        np.nan,
    )
    return df.sort_values([FACILITY_COL, DATE_COL]).reset_index(drop=True)


def facility_series(df: pd.DataFrame, facility_id: str) -> pd.DataFrame:
    cols = [
        FACILITY_COL,
        "PROVNAME",
        "CITY",
        "COUNTY_NAME",
        "overall_rating",
        DATE_COL,
        "cna_minutes_per_resident",
        "MDScensus",
    ]
    out = df.loc[df[FACILITY_COL] == facility_id, cols].copy()
    out = out.sort_values(DATE_COL).reset_index(drop=True)
    return out


def select_facility(q1: pd.DataFrame, q2: pd.DataFrame) -> dict:
    assignment = pd.read_csv(CNA_ASSIGNMENT_FILE)
    assignment[FACILITY_COL] = assignment[FACILITY_COL].astype(str)

    q1_counts = q1.groupby(FACILITY_COL).size().rename("q1_days")
    q2_counts = q2.groupby(FACILITY_COL).size().rename("q2_days")
    q1_features = q1_feature_table(q1)
    facility_info = (
        q1.sort_values(DATE_COL)
        .groupby(FACILITY_COL)
        .tail(1)[[FACILITY_COL, "PROVNAME", "CITY", "COUNTY_NAME", "overall_rating"]]
        .copy()
    )
    merged = q1_features.merge(facility_info, on=FACILITY_COL, how="left")
    merged = merged.merge(assignment, on=FACILITY_COL, how="left")
    merged = merged.merge(q1_counts, left_on=FACILITY_COL, right_index=True, how="left")
    merged = merged.merge(q2_counts, left_on=FACILITY_COL, right_index=True, how="left")
    merged["q1_days"] = merged["q1_days"].fillna(0).astype(int)
    merged["q2_days"] = merged["q2_days"].fillna(0).astype(int)

    cluster_sizes = assignment.groupby("cluster").size().rename("cluster_size")
    merged = merged.merge(cluster_sizes, on="cluster", how="left")
    merged["cluster_size"] = merged["cluster_size"].fillna(0).astype(int)

    eligible = merged[
        (merged["q1_days"] >= 80)
        & (merged["q2_days"] >= 80)
        & (merged["q1_zero_fraction"] <= 0.001)
        & merged["overall_rating"].notna()
    ].copy()
    if eligible.empty:
        raise RuntimeError("No eligible facility found for the Week 8 prediction pilot.")

    # Choose a clean, central Q1 facility without selecting on April-May values.
    # Q2 availability is used only to ensure the holdout window can be evaluated.
    q1_median = eligible["q1_mean"].median()
    eligible["distance_to_q1_median"] = (eligible["q1_mean"] - q1_median).abs()
    row = eligible.sort_values(["distance_to_q1_median", "q1_range", FACILITY_COL]).iloc[0]

    q2_series = facility_series(q2, str(row[FACILITY_COL]))
    q2_y = q2_series["cna_minutes_per_resident"].astype(float).to_numpy()

    return {
        "facility_id": str(row[FACILITY_COL]),
        "cluster": int(row["cluster"]) if not pd.isna(row["cluster"]) else -1,
        "cluster_size": int(row["cluster_size"]),
        "facility_name": str(row["PROVNAME"]),
        "city": str(row["CITY"]),
        "county": str(row["COUNTY_NAME"]),
        "overall_rating": float(row["overall_rating"]),
        "q1_days": int(row["q1_days"]),
        "q2_days": int(row["q2_days"]),
        "q2_mean": float(np.nanmean(q2_y)),
        "q2_std": float(np.nanstd(q2_y, ddof=0)),
        "q2_range": float(np.nanmax(q2_y) - np.nanmin(q2_y)),
        "q2_zero_day_fraction": float(np.nanmean(np.isclose(q2_y, 0.0))),
        "selection_rule": (
            "Facility with complete Q1/Q2 coverage, no Q1 zero-day signal, "
            "and Q1 mean CNA minutes per resident closest to the Q1 statewide "
            "median among eligible facilities. Week 7 Q2 cluster membership is "
            "reported only as retrospective context."
        ),
    }


def make_features_from_history(history: list[float], date: pd.Timestamp, step: int) -> np.ndarray:
    arr = np.asarray(history, dtype=float)
    lag1 = arr[-1]
    lag2 = arr[-2] if len(arr) >= 2 else arr[-1]
    lag7 = arr[-7] if len(arr) >= 7 else arr[0]
    lag14 = arr[-14] if len(arr) >= 14 else arr[0]
    roll7 = float(np.mean(arr[-7:]))
    roll14 = float(np.mean(arr[-14:]))
    std7 = float(np.std(arr[-7:], ddof=0))
    dow = int(date.dayofweek)
    weekend = 1.0 if dow >= 5 else 0.0
    dow_sin = math.sin(2 * math.pi * dow / 7)
    dow_cos = math.cos(2 * math.pi * dow / 7)
    trend = float(step)
    return np.array(
        [lag1, lag2, lag7, lag14, roll7, roll14, std7, weekend, dow_sin, dow_cos, trend],
        dtype=float,
    )


FEATURE_NAMES = [
    "lag1",
    "lag2",
    "lag7",
    "lag14",
    "rolling7_mean",
    "rolling14_mean",
    "rolling7_std",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "trend",
]


def build_supervised_frame(series: pd.DataFrame, start_step: int = 0) -> pd.DataFrame:
    y = series["cna_minutes_per_resident"].astype(float).to_numpy()
    dates = list(series[DATE_COL])
    rows = []
    for i in range(14, len(series)):
        history = list(y[:i])
        rows.append(
            {
                "date": dates[i],
                "y": y[i],
                **dict(zip(FEATURE_NAMES, make_features_from_history(history, dates[i], start_step + i))),
            }
        )
    return pd.DataFrame(rows)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-8] = 1.0
        return cls(mean=mean, std=std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


@dataclass
class RidgeModel:
    beta: np.ndarray
    standardizer: Standardizer
    residual_std: float
    lambda_: float

    def predict_one(self, x: np.ndarray) -> float:
        xs = self.standardizer.transform(x.reshape(1, -1))
        xb = np.r_[1.0, xs.ravel()]
        return float(max(0.0, xb @ self.beta))


def fit_ridge(train: pd.DataFrame, lambda_: float = 4.0) -> RidgeModel:
    X = train[FEATURE_NAMES].to_numpy(dtype=float)
    y = train["y"].to_numpy(dtype=float)
    scaler = Standardizer.fit(X)
    Xs = scaler.transform(X)
    X_design = np.c_[np.ones(len(Xs)), Xs]
    penalty = np.eye(X_design.shape[1]) * lambda_
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(X_design.T @ X_design + penalty, X_design.T @ y)
    fitted = X_design @ beta
    resid = y - fitted
    residual_std = float(np.std(resid, ddof=min(X_design.shape[1], len(y) - 1)))
    residual_std = max(residual_std, 1e-6)
    return RidgeModel(beta=beta, standardizer=scaler, residual_std=residual_std, lambda_=lambda_)


@dataclass
class BayesianRidgeModel:
    beta_mean: np.ndarray
    beta_cov: np.ndarray
    standardizer: Standardizer
    sigma2: float
    lambda_: float

    def predict_one(self, x: np.ndarray) -> tuple[float, float]:
        xs = self.standardizer.transform(x.reshape(1, -1))
        xb = np.r_[1.0, xs.ravel()]
        mean = float(xb @ self.beta_mean)
        var = float(self.sigma2 + xb @ self.beta_cov @ xb.T)
        return max(0.0, mean), max(var, 1e-6)


def fit_bayesian_ridge(train: pd.DataFrame, lambda_: float = 4.0) -> BayesianRidgeModel:
    X = train[FEATURE_NAMES].to_numpy(dtype=float)
    y = train["y"].to_numpy(dtype=float)
    scaler = Standardizer.fit(X)
    Xs = scaler.transform(X)
    X_design = np.c_[np.ones(len(Xs)), Xs]
    penalty = np.eye(X_design.shape[1]) * lambda_
    penalty[0, 0] = 0.0
    precision = X_design.T @ X_design + penalty
    beta_mean = np.linalg.solve(precision, X_design.T @ y)
    resid = y - X_design @ beta_mean
    dof = max(len(y) - X_design.shape[1], 1)
    sigma2 = float((resid @ resid) / dof)
    beta_cov = sigma2 * np.linalg.pinv(precision)
    return BayesianRidgeModel(
        beta_mean=beta_mean,
        beta_cov=beta_cov,
        standardizer=scaler,
        sigma2=max(sigma2, 1e-6),
        lambda_=lambda_,
    )


class SimpleRegressionTree:
    def __init__(self, max_depth: int = 4, min_leaf: int = 8):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.tree: dict | None = None
        self.residual_std = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleRegressionTree":
        self.tree = self._build(X, y, depth=0)
        fitted = np.array([self._predict_row(row, self.tree) for row in X])
        self.residual_std = max(float(np.std(y - fitted, ddof=1)), 1e-6)
        return self

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> dict:
        value = float(np.mean(y))
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf:
            return {"value": value}

        best = None
        parent_sse = float(np.sum((y - value) ** 2))
        for j in range(X.shape[1]):
            values = np.unique(np.quantile(X[:, j], [0.2, 0.35, 0.5, 0.65, 0.8]))
            for threshold in values:
                left = X[:, j] <= threshold
                right = ~left
                if left.sum() < self.min_leaf or right.sum() < self.min_leaf:
                    continue
                left_mean = y[left].mean()
                right_mean = y[right].mean()
                sse = float(np.sum((y[left] - left_mean) ** 2) + np.sum((y[right] - right_mean) ** 2))
                gain = parent_sse - sse
                if best is None or gain > best["gain"]:
                    best = {"feature": j, "threshold": float(threshold), "gain": gain, "left": left}

        if best is None or best["gain"] <= 1e-8:
            return {"value": value}

        left_mask = best["left"]
        return {
            "value": value,
            "feature": best["feature"],
            "threshold": best["threshold"],
            "left": self._build(X[left_mask], y[left_mask], depth + 1),
            "right": self._build(X[~left_mask], y[~left_mask], depth + 1),
        }

    def _predict_row(self, row: np.ndarray, node: dict) -> float:
        if "feature" not in node:
            return float(node["value"])
        branch = "left" if row[node["feature"]] <= node["threshold"] else "right"
        return self._predict_row(row, node[branch])

    def predict_one(self, x: np.ndarray) -> float:
        if self.tree is None:
            raise RuntimeError("Tree model has not been fit.")
        return max(0.0, self._predict_row(x, self.tree))


def fit_tree(train: pd.DataFrame) -> SimpleRegressionTree:
    X = train[FEATURE_NAMES].to_numpy(dtype=float)
    y = train["y"].to_numpy(dtype=float)
    return SimpleRegressionTree(max_depth=4, min_leaf=8).fit(X, y)


class RandomForestLite:
    def __init__(self, n_trees: int = 40, max_depth: int = 5, min_leaf: int = 6, seed: int = RANDOM_SEED):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.seed = seed
        self.trees: list[SimpleRegressionTree] = []
        self.residual_std = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestLite":
        rng = np.random.default_rng(self.seed)
        self.trees = []
        n = len(y)
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, size=n)
            tree = SimpleRegressionTree(max_depth=self.max_depth, min_leaf=self.min_leaf)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        fitted = np.array([self._predict_mean(row) for row in X])
        self.residual_std = max(float(np.std(y - fitted, ddof=1)), 1e-6)
        return self

    def _predict_samples(self, x: np.ndarray) -> np.ndarray:
        return np.asarray([tree.predict_one(x) for tree in self.trees], dtype=float)

    def _predict_mean(self, x: np.ndarray) -> float:
        return float(self._predict_samples(x).mean())

    def predict_one(self, x: np.ndarray) -> tuple[float, float]:
        samples = self._predict_samples(x)
        pred = float(samples.mean())
        var = float(samples.var(ddof=1) + self.residual_std**2)
        return max(0.0, pred), max(var, 1e-6)


def fit_random_forest(train: pd.DataFrame) -> RandomForestLite:
    X = train[FEATURE_NAMES].to_numpy(dtype=float)
    y = train["y"].to_numpy(dtype=float)
    return RandomForestLite().fit(X, y)


@dataclass
class MCDropoutMLP:
    standardizer: Standardizer
    y_mean: float
    y_std: float
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    dropout_rate: float
    residual_std: float
    rng_seed: int = RANDOM_SEED

    def _forward(self, X: np.ndarray, training: bool, rng: np.random.Generator | None = None) -> np.ndarray:
        H = np.maximum(0.0, X @ self.W1 + self.b1)
        if training and self.dropout_rate > 0:
            if rng is None:
                rng = np.random.default_rng(self.rng_seed)
            keep = 1.0 - self.dropout_rate
            mask = rng.binomial(1, keep, size=H.shape) / keep
            H = H * mask
        return H @ self.W2 + self.b2

    def predict_one(self, x: np.ndarray, n_samples: int = MC_DROPOUT_SAMPLES) -> tuple[float, float]:
        xs = self.standardizer.transform(x.reshape(1, -1))
        rng = np.random.default_rng(self.rng_seed)
        samples = []
        for _ in range(n_samples):
            pred_z = self._forward(xs, training=True, rng=rng).ravel()[0]
            samples.append(pred_z * self.y_std + self.y_mean)
        samples = np.maximum(0.0, np.asarray(samples, dtype=float))
        return float(samples.mean()), float(samples.var(ddof=1) + self.residual_std**2)


def fit_mc_dropout_mlp(
    train: pd.DataFrame,
    hidden: int = 24,
    dropout_rate: float = 0.15,
    epochs: int = 900,
    learning_rate: float = 0.015,
    l2: float = 1e-4,
) -> MCDropoutMLP:
    X = train[FEATURE_NAMES].to_numpy(dtype=float)
    y = train["y"].to_numpy(dtype=float)
    scaler = Standardizer.fit(X)
    Xs = scaler.transform(X)
    y_mean = float(y.mean())
    y_std = float(y.std(ddof=0))
    if y_std < 1e-8:
        y_std = 1.0
    yz = (y - y_mean) / y_std

    rng = np.random.default_rng(RANDOM_SEED)
    W1 = rng.normal(0, 0.20, size=(Xs.shape[1], hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.20, size=hidden)
    b2 = np.array(0.0)
    keep = 1.0 - dropout_rate

    # Full-batch gradient descent is enough for this small pilot and keeps the
    # implementation transparent without requiring a deep-learning framework.
    for _ in range(epochs):
        Z1 = Xs @ W1 + b1
        H = np.maximum(0.0, Z1)
        mask = rng.binomial(1, keep, size=H.shape) / keep
        H_drop = H * mask
        pred = H_drop @ W2 + b2
        err = pred - yz
        grad_pred = 2.0 * err / len(yz)
        grad_W2 = H_drop.T @ grad_pred + l2 * W2
        grad_b2 = np.array(grad_pred.sum())
        grad_H = np.outer(grad_pred, W2) * mask
        grad_Z1 = grad_H * (Z1 > 0)
        grad_W1 = Xs.T @ grad_Z1 + l2 * W1
        grad_b1 = grad_Z1.sum(axis=0)

        W1 -= learning_rate * grad_W1
        b1 -= learning_rate * grad_b1
        W2 -= learning_rate * grad_W2
        b2 -= learning_rate * grad_b2

    model = MCDropoutMLP(
        standardizer=scaler,
        y_mean=y_mean,
        y_std=y_std,
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2,
        dropout_rate=dropout_rate,
        residual_std=1.0,
    )
    train_pred = []
    for row in X:
        mean_pred, _ = model.predict_one(row, n_samples=50)
        train_pred.append(mean_pred)
    model.residual_std = max(float(np.std(y - np.asarray(train_pred), ddof=1)), 1e-6)
    return model


def recursive_forecast(
    model_name: str,
    model,
    train_values: np.ndarray,
    test_dates: list[pd.Timestamp],
) -> pd.DataFrame:
    history = list(np.asarray(train_values, dtype=float))
    rows = []
    for step, date in enumerate(test_dates, start=1):
        if model_name == "Historical mean":
            pred = float(np.mean(train_values))
            pred_var = float(np.var(train_values, ddof=1))
        elif model_name == "Last value naive":
            pred = float(history[-1])
            pred_var = float(np.var(np.diff(train_values), ddof=1))
        elif model_name == "Seasonal naive 7-day":
            pred = float(history[-7])
            pred_var = float(np.var(np.asarray(train_values[7:]) - np.asarray(train_values[:-7]), ddof=1))
        elif model_name == "Rolling 7-day mean":
            pred = float(np.mean(history[-7:]))
            residuals = np.asarray(train_values[7:]) - pd.Series(train_values).rolling(7).mean().shift(1).to_numpy()[7:]
            pred_var = float(np.nanvar(residuals, ddof=1))
        elif model_name == "Ridge regression":
            x = make_features_from_history(history, date, step)
            pred = model.predict_one(x)
            pred_var = model.residual_std**2
        elif model_name == "Regression tree":
            x = make_features_from_history(history, date, step)
            pred = model.predict_one(x)
            pred_var = model.residual_std**2
        elif model_name == "Random forest ensemble":
            x = make_features_from_history(history, date, step)
            pred, pred_var = model.predict_one(x)
        elif model_name in {
            "Bayesian ridge",
            "Q1 local composite-cluster Bayesian ridge",
            "Retrospective Week 7 cluster Bayesian ridge",
            "Q1-only peer Bayesian ridge",
            "All-facility pooled Bayesian ridge",
            "Random-peer pooled Bayesian ridge",
        }:
            x = make_features_from_history(history, date, step)
            pred, pred_var = model.predict_one(x)
        elif model_name == "MC Dropout neural net":
            x = make_features_from_history(history, date, step)
            pred, pred_var = model.predict_one(x)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        pred = max(0.0, float(pred))
        pred_var = max(float(pred_var), 1e-6)
        rows.append({"date": date, "model": model_name, "prediction": pred, "prediction_var": pred_var})
        history.append(pred)
    return pd.DataFrame(rows)


def interval_bounds(pred: np.ndarray, var: np.ndarray, alpha: float = INTERVAL_ALPHA) -> tuple[np.ndarray, np.ndarray]:
    # 90% normal interval. Use a fixed z value for alpha=0.10 to avoid scipy dependency.
    z = 1.6448536269514722 if abs(alpha - 0.10) < 1e-12 else 1.96
    half = z * np.sqrt(np.maximum(var, 1e-6))
    lower = np.maximum(0.0, pred - half)
    upper = pred + half
    return lower, upper


def mean_interval_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float = INTERVAL_ALPHA) -> float:
    y = np.asarray(y, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    score = (upper - lower).copy()
    score += (2.0 / alpha) * (lower - y) * (y < lower)
    score += (2.0 / alpha) * (y - upper) * (y > upper)
    return float(np.mean(score))


def evaluate_predictions(predictions: pd.DataFrame, actual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    actual_map = actual[[DATE_COL, "cna_minutes_per_resident"]].rename(
        columns={DATE_COL: "date", "cna_minutes_per_resident": "actual"}
    )
    full = predictions.merge(actual_map, on="date", how="left")
    lower, upper = interval_bounds(full["prediction"].to_numpy(), full["prediction_var"].to_numpy())
    full["lower_90"] = lower
    full["upper_90"] = upper
    full["error"] = full["actual"] - full["prediction"]
    full["squared_error"] = full["error"] ** 2
    full["absolute_error"] = full["error"].abs()
    full["covered_90"] = (full["actual"] >= full["lower_90"]) & (full["actual"] <= full["upper_90"])

    rows = []
    for model, sub in full.groupby("model", sort=False):
        y = sub["actual"].to_numpy(dtype=float)
        pred = sub["prediction"].to_numpy(dtype=float)
        mse = float(np.mean((y - pred) ** 2))
        rmse = float(np.sqrt(mse))
        mean_actual = float(np.mean(y))
        rows.append(
            {
                "model": model,
                "mse": mse,
                "rmse": rmse,
                "nrmse_mean": float(rmse / mean_actual) if mean_actual > 1e-8 else np.nan,
                "mae": float(np.mean(np.abs(y - pred))),
                "bias_actual_minus_pred": float(np.mean(y - pred)),
                "coverage_90": float(sub["covered_90"].mean()),
                "mean_interval_width_90": float((sub["upper_90"] - sub["lower_90"]).mean()),
                "mis_90": mean_interval_score(
                    y,
                    sub["lower_90"].to_numpy(dtype=float),
                    sub["upper_90"].to_numpy(dtype=float),
                ),
            }
        )
    metrics = pd.DataFrame(rows).sort_values(["mse", "mis_90"]).reset_index(drop=True)
    return full, metrics


def forecast_single_model(model_name: str, model, train_series: pd.DataFrame, test_series: pd.DataFrame) -> pd.DataFrame:
    train_values = train_series["cna_minutes_per_resident"].to_numpy(dtype=float)
    test_dates = list(test_series[DATE_COL])
    raw = recursive_forecast(model_name, model, train_values, test_dates)
    _, metrics = evaluate_predictions(raw, test_series)
    return metrics


def zscore_array(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    std = float(np.std(arr, ddof=0))
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def dtw_distance(values_a: np.ndarray, values_b: np.ndarray, window: int = Q1_DTW_WINDOW_DAYS) -> float:
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    n, m = len(a), len(b)
    window = max(int(window), abs(n - m))
    D = np.full((n + 1, m + 1), np.inf, dtype=float)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        ai = a[i - 1]
        prev = D[i - 1]
        curr = D[i]
        j_start = max(1, i - window)
        j_end = min(m, i + window)
        for j in range(j_start, j_end + 1):
            cost = abs(ai - b[j - 1])
            curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
    return float(D[n, m])


def correlation_distance(values_a: np.ndarray, values_b: np.ndarray) -> float:
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    n = min(len(a), len(b))
    if n < 2:
        return 1.0
    a = a[:n]
    b = b[:n]
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 1.0
    corr = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(corr):
        return 1.0
    return 1.0 - corr


def normalize_distance_matrix(D: np.ndarray) -> np.ndarray:
    out = np.asarray(D, dtype=float).copy()
    idx = np.triu_indices_from(out, k=1)
    vals = out[idx]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.zeros_like(out)
    vmin = float(vals.min())
    vmax = float(vals.max())
    if np.isclose(vmin, vmax):
        return np.zeros_like(out)
    out = (out - vmin) / (vmax - vmin)
    np.fill_diagonal(out, 0.0)
    return out


def pairwise_q1_composite_distance(q1: pd.DataFrame, facilities: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    series = {
        facility_id: facility_series(q1, facility_id)["cna_minutes_per_resident"].astype(float).to_numpy()
        for facility_id in facilities
    }
    n = len(facilities)
    dtw = np.zeros((n, n), dtype=float)
    corr = np.zeros((n, n), dtype=float)
    level = np.zeros((n, n), dtype=float)
    z_series = {facility_id: zscore_array(values) for facility_id, values in series.items()}
    means = {facility_id: float(np.mean(values)) for facility_id, values in series.items()}
    for i in range(n):
        fi = facilities[i]
        for j in range(i + 1, n):
            fj = facilities[j]
            dtw_ij = dtw_distance(z_series[fi], z_series[fj])
            corr_ij = correlation_distance(z_series[fi], z_series[fj])
            level_ij = abs(means[fi] - means[fj])
            dtw[i, j] = dtw[j, i] = dtw_ij
            corr[i, j] = corr[j, i] = corr_ij
            level[i, j] = level[j, i] = level_ij
    component_mats = {"dtw_z": dtw, "corr_z": corr, "level_diff": level}
    composite = sum(
        weight * normalize_distance_matrix(component_mats[name])
        for name, weight in Q1_COMPOSITE_WEIGHTS.items()
    )
    composite = composite / sum(Q1_COMPOSITE_WEIGHTS.values())
    np.fill_diagonal(composite, 0.0)
    return composite, component_mats


def q1_local_composite_cluster_group(
    q1: pd.DataFrame,
    selected_facility: str,
    target_size: int,
    candidate_size: int = Q1_COMPOSITE_CANDIDATE_SIZE,
) -> tuple[list[str], pd.DataFrame]:
    summary_peers, summary_table = q1_historical_peer_group(q1, selected_facility, candidate_size)
    if selected_facility not in summary_peers:
        summary_peers = [selected_facility] + summary_peers
    composite, components = pairwise_q1_composite_distance(q1, summary_peers)
    Z = linkage(squareform(composite, checks=False), method="complete")
    selected_idx = summary_peers.index(selected_facility)
    best_labels = None
    best_score = None
    best_cluster_members: list[str] = []
    heights = np.unique(Z[:, 2])
    for threshold in heights:
        labels = fcluster(Z, t=float(threshold), criterion="distance")
        selected_label = labels[selected_idx]
        members = [summary_peers[i] for i, label in enumerate(labels) if label == selected_label]
        size_gap = abs(len(members) - target_size)
        # Prefer a same-size cluster, then a tighter selected cluster, then a
        # slightly larger cluster over a very tiny one.
        member_idx = [summary_peers.index(m) for m in members]
        mean_selected_distance = float(np.mean(composite[selected_idx, member_idx])) if member_idx else np.inf
        score = (size_gap, mean_selected_distance, -len(members))
        if best_score is None or score < best_score:
            best_score = score
            best_labels = labels
            best_cluster_members = members
    if best_labels is None or not best_cluster_members:
        best_cluster_members = summary_peers[:target_size]
        best_labels = np.arange(len(summary_peers))

    label_map = pd.DataFrame(
        {
            FACILITY_COL: summary_peers,
            "q1_local_composite_cluster": best_labels,
            "is_selected_facility_cluster": [
                facility_id in set(best_cluster_members) for facility_id in summary_peers
            ],
            "selected_composite_distance": composite[selected_idx],
            "dtw_z_distance": components["dtw_z"][selected_idx],
            "corr_z_distance": components["corr_z"][selected_idx],
            "level_diff_distance": components["level_diff"][selected_idx],
        }
    )
    label_map = label_map.merge(summary_table, on=FACILITY_COL, how="left")
    return best_cluster_members, label_map.sort_values(
        ["is_selected_facility_cluster", "selected_composite_distance"], ascending=[False, True]
    ).reset_index(drop=True)


def random_peer_repeat_summary(
    q1: pd.DataFrame,
    selected_facility: str,
    train_series: pd.DataFrame,
    test_series: pd.DataFrame,
    size: int,
    n_repeats: int = RANDOM_PEER_REPEATS,
) -> pd.DataFrame:
    rows = []
    for repeat in range(n_repeats):
        seed = RANDOM_SEED + repeat
        members = random_peer_group(q1, selected_facility, size, seed=seed)
        sup = training_frame_for_members(q1, members, selected_facility)
        model = fit_bayesian_ridge(sup)
        metrics = forecast_single_model("Random-peer pooled Bayesian ridge", model, train_series, test_series).iloc[0]
        rows.append(
            {
                "seed": seed,
                "facilities": len(members),
                "training_rows": len(sup),
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "coverage_90": metrics["coverage_90"],
                "mean_interval_width_90": metrics["mean_interval_width_90"],
                "mis_90": metrics["mis_90"],
            }
        )
    return pd.DataFrame(rows)


def evaluate_core_models_for_facility(
    q1: pd.DataFrame,
    q2: pd.DataFrame,
    facility_id: str,
    all_facility_bayes: BayesianRidgeModel,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_series = facility_series(q1, facility_id).dropna(subset=["cna_minutes_per_resident"])
    test_series = primary_test_series(q2, facility_id)
    if len(train_series) < 80 or len(test_series) < 50:
        return pd.DataFrame(), pd.DataFrame()

    train_supervised = build_supervised_frame(train_series)
    bayes = fit_bayesian_ridge(train_supervised)
    q1_members, _ = q1_historical_peer_group(q1, facility_id, DEFAULT_PEER_GROUP_SIZE)
    q1_peer_bayes = fit_bayesian_ridge(training_frame_for_members(q1, q1_members, facility_id))
    q1_composite_members, q1_composite_table = q1_local_composite_cluster_group(
        q1,
        facility_id,
        target_size=min(DEFAULT_PEER_GROUP_SIZE, MULTI_Q1_COMPOSITE_CANDIDATE_SIZE),
        candidate_size=MULTI_Q1_COMPOSITE_CANDIDATE_SIZE,
    )
    q1_composite_table["anchor_facility"] = facility_id
    q1_composite_bayes = fit_bayesian_ridge(training_frame_for_members(q1, q1_composite_members, facility_id))
    random_members = random_peer_group(q1, facility_id, DEFAULT_PEER_GROUP_SIZE, seed=RANDOM_SEED)
    random_bayes = fit_bayesian_ridge(training_frame_for_members(q1, random_members, facility_id))

    frames = []
    for model_name, model in [
        ("Rolling 7-day mean", None),
        ("Bayesian ridge", bayes),
        ("Q1-only peer Bayesian ridge", q1_peer_bayes),
        ("Q1 local composite-cluster Bayesian ridge", q1_composite_bayes),
        ("All-facility pooled Bayesian ridge", all_facility_bayes),
        ("Random-peer pooled Bayesian ridge", random_bayes),
    ]:
        train_values = train_series["cna_minutes_per_resident"].to_numpy(dtype=float)
        raw = recursive_forecast(model_name, model, train_values, list(test_series[DATE_COL]))
        _, metrics = evaluate_predictions(raw, test_series)
        metrics[FACILITY_COL] = facility_id
        frames.append(metrics)
    return pd.concat(frames, ignore_index=True), q1_composite_table


def multi_facility_benchmark(q1: pd.DataFrame, q2: pd.DataFrame, selected_facility: str, all_facility_bayes: BayesianRidgeModel) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    portfolio = select_facility_portfolio(q1, q2, selected_facility)
    frames = []
    composite_group_frames = []
    for facility_id in portfolio[FACILITY_COL].astype(str):
        result, composite_group = evaluate_core_models_for_facility(q1, q2, facility_id, all_facility_bayes)
        if not result.empty:
            frames.append(result)
        if not composite_group.empty:
            composite_group_frames.append(composite_group)
    per_facility = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    composite_groups = pd.concat(composite_group_frames, ignore_index=True) if composite_group_frames else pd.DataFrame()
    if per_facility.empty:
        return portfolio, per_facility, pd.DataFrame(), composite_groups
    summary = (
        per_facility.groupby("model")
        .agg(
            facilities=(FACILITY_COL, "nunique"),
            mean_mse=("mse", "mean"),
            median_mse=("mse", "median"),
            mean_nrmse=("nrmse_mean", "mean"),
            median_nrmse=("nrmse_mean", "median"),
            mean_mis=("mis_90", "mean"),
            median_mis=("mis_90", "median"),
            mean_coverage_90=("coverage_90", "mean"),
            median_coverage_90=("coverage_90", "median"),
            mean_interval_width_90=("mean_interval_width_90", "mean"),
        )
        .reset_index()
    )
    winners = per_facility.loc[per_facility.groupby(FACILITY_COL)["mse"].idxmin(), ["PROVNUM", "model"]]
    win_counts = winners["model"].value_counts().rename_axis("model").reset_index(name="mse_win_count")
    summary = summary.merge(win_counts, on="model", how="left")
    summary["mse_win_count"] = summary["mse_win_count"].fillna(0).astype(int)
    mis_winners = per_facility.loc[per_facility.groupby(FACILITY_COL)["mis_90"].idxmin(), ["PROVNUM", "model"]]
    mis_win_counts = mis_winners["model"].value_counts().rename_axis("model").reset_index(name="mis_win_count")
    summary = summary.merge(mis_win_counts, on="model", how="left")
    summary["mis_win_count"] = summary["mis_win_count"].fillna(0).astype(int)
    summary = summary.sort_values(["mean_mse", "mean_mis"]).reset_index(drop=True)
    return portfolio, per_facility, summary, composite_groups


def cluster_training_frame(q1: pd.DataFrame, cluster: int, selected_facility: str) -> pd.DataFrame:
    assignment = pd.read_csv(CNA_ASSIGNMENT_FILE)
    assignment[FACILITY_COL] = assignment[FACILITY_COL].astype(str)
    members = assignment.loc[assignment["cluster"] == cluster, FACILITY_COL].tolist()
    return training_frame_for_members(q1, members, selected_facility)


def training_frame_for_members(q1: pd.DataFrame, members: list[str], selected_facility: str) -> pd.DataFrame:
    frames = []
    for facility_id in members:
        ser = facility_series(q1, facility_id)
        if len(ser) >= 80 and ser["cna_minutes_per_resident"].notna().all():
            sup = build_supervised_frame(ser)
            if not sup.empty:
                sup[FACILITY_COL] = facility_id
                frames.append(sup)
    if not frames:
        raise RuntimeError("No valid training rows found for the requested facility members.")
    pooled = pd.concat(frames, ignore_index=True)
    pooled["is_selected_facility"] = (pooled[FACILITY_COL] == selected_facility).astype(int)
    return pooled


def q1_feature_table(q1: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for facility_id, sub in q1.groupby(FACILITY_COL):
        ser = sub.sort_values(DATE_COL).copy()
        y = ser["cna_minutes_per_resident"].astype(float).to_numpy()
        if len(y) < 80 or np.isnan(y).any():
            continue
        day_num = np.arange(len(y), dtype=float)
        slope = float(np.polyfit(day_num, y, 1)[0]) if len(y) >= 2 else 0.0
        weekday = ser[pd.to_datetime(ser[DATE_COL]).dt.dayofweek < 5]["cna_minutes_per_resident"].mean()
        weekend = ser[pd.to_datetime(ser[DATE_COL]).dt.dayofweek >= 5]["cna_minutes_per_resident"].mean()
        autocorr7 = np.corrcoef(y[7:], y[:-7])[0, 1] if len(y) > 14 and np.std(y[7:]) > 0 and np.std(y[:-7]) > 0 else 0.0
        rows.append(
            {
                FACILITY_COL: str(facility_id),
                "q1_mean": float(np.mean(y)),
                "q1_std": float(np.std(y, ddof=0)),
                "q1_min": float(np.min(y)),
                "q1_max": float(np.max(y)),
                "q1_range": float(np.max(y) - np.min(y)),
                "q1_zero_fraction": float(np.mean(np.isclose(y, 0.0))),
                "q1_weekend_minus_weekday": float(weekend - weekday),
                "q1_slope_per_day": slope,
                "q1_autocorr7": float(autocorr7),
            }
        )
    return pd.DataFrame(rows)


def q1_historical_peer_group(q1: pd.DataFrame, selected_facility: str, size: int = DEFAULT_PEER_GROUP_SIZE) -> tuple[list[str], pd.DataFrame]:
    features = q1_feature_table(q1)
    feature_cols = [c for c in features.columns if c != FACILITY_COL]
    if selected_facility not in set(features[FACILITY_COL]):
        raise RuntimeError("Selected facility is missing from Q1 historical feature table.")
    X = features[feature_cols].to_numpy(dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-8] = 1.0
    Z = (X - mean) / std
    selected_idx = features.index[features[FACILITY_COL] == selected_facility][0]
    dist = np.sqrt(((Z - Z[selected_idx]) ** 2).sum(axis=1))
    out = features.copy()
    out["distance_to_selected_q1"] = dist
    out = out.sort_values(["distance_to_selected_q1", FACILITY_COL]).reset_index(drop=True)
    peers = out.head(size)[FACILITY_COL].astype(str).tolist()
    return peers, out.head(size)


def all_facility_members(q1: pd.DataFrame) -> list[str]:
    features = q1_feature_table(q1)
    return features[FACILITY_COL].astype(str).tolist()


def random_peer_group(q1: pd.DataFrame, selected_facility: str, size: int = DEFAULT_PEER_GROUP_SIZE, seed: int = RANDOM_SEED) -> list[str]:
    rng = np.random.default_rng(seed)
    candidates = [f for f in all_facility_members(q1) if f != selected_facility]
    chosen = rng.choice(candidates, size=max(size - 1, 0), replace=False).astype(str).tolist()
    return [selected_facility] + chosen


def primary_test_series(q2: pd.DataFrame, facility_id: str) -> pd.DataFrame:
    test_series = facility_series(q2, facility_id).dropna(subset=["cna_minutes_per_resident"])
    return test_series[
        (test_series[DATE_COL] >= PREDICTION_START) & (test_series[DATE_COL] <= PREDICTION_END)
    ].reset_index(drop=True)


def facility_profile_table(q1: pd.DataFrame, q2: pd.DataFrame) -> pd.DataFrame:
    q1_features = q1_feature_table(q1)
    info = (
        q1.sort_values(DATE_COL)
        .groupby(FACILITY_COL)
        .tail(1)[[FACILITY_COL, "PROVNAME", "CITY", "COUNTY_NAME", "overall_rating"]]
        .copy()
    )
    rows = []
    for facility_id in q1_features[FACILITY_COL].astype(str):
        train = facility_series(q1, facility_id)
        test = primary_test_series(q2, facility_id)
        if len(train) < 80 or len(test) < 50:
            continue
        y_test = test["cna_minutes_per_resident"].astype(float).to_numpy()
        rows.append(
            {
                FACILITY_COL: facility_id,
                "primary_mean": float(np.nanmean(y_test)),
                "primary_std": float(np.nanstd(y_test, ddof=0)),
                "primary_range": float(np.nanmax(y_test) - np.nanmin(y_test)),
                "primary_zero_fraction": float(np.nanmean(np.isclose(y_test, 0.0))),
                "prediction_days": int(len(test)),
            }
        )
    out = q1_features.merge(info, on=FACILITY_COL, how="left").merge(pd.DataFrame(rows), on=FACILITY_COL, how="inner")
    out["mean_shift"] = out["primary_mean"] - out["q1_mean"]
    return out


def select_facility_portfolio(q1: pd.DataFrame, q2: pd.DataFrame, selected_facility: str) -> pd.DataFrame:
    profiles = facility_profile_table(q1, q2)
    profiles = profiles[(profiles["prediction_days"] >= 50) & profiles["overall_rating"].notna()].copy()
    picks: list[pd.Series] = []
    used: set[str] = set()

    def add_pick(label: str, frame: pd.DataFrame, sort_cols: list[str], ascending=True) -> None:
        if frame.empty:
            return
        ordered = frame.sort_values(sort_cols, ascending=ascending if isinstance(ascending, list) else [ascending] * len(sort_cols))
        for _, row in ordered.iterrows():
            fid = str(row[FACILITY_COL])
            if fid not in used:
                picked = row.copy()
                picked["portfolio_role"] = label
                picks.append(picked)
                used.add(fid)
                return

    selected_row = profiles[profiles[FACILITY_COL] == selected_facility]
    add_pick("central clean selected facility", selected_row, [FACILITY_COL])
    add_pick("stable high-rating facility", profiles[profiles["overall_rating"] >= 4], ["q1_std", "q1_range"], [True, True])
    add_pick("low-rating facility", profiles[profiles["overall_rating"] <= 2], ["overall_rating", "q1_std"], [True, True])
    add_pick("high-volatility facility", profiles, ["q1_std"], False)
    add_pick("large Q1-to-test shift facility", profiles, ["mean_shift"], False)
    add_pick("low staffing-level facility", profiles, ["q1_mean"], True)
    add_pick("high staffing-level facility", profiles, ["q1_mean"], False)
    add_pick("test-period volatile facility", profiles, ["primary_std"], False)
    add_pick("zero-day/anomaly facility", profiles[profiles["q1_zero_fraction"] > 0], ["q1_zero_fraction"], False)

    # Fill to the requested count with facilities farthest from the already
    # selected examples in Q1 mean/std space.
    while len(picks) < MULTI_FACILITY_TARGET:
        remaining = profiles[~profiles[FACILITY_COL].isin(used)].copy()
        if remaining.empty:
            break
        if picks:
            centers = np.array([[p["q1_mean"], p["q1_std"]] for p in picks], dtype=float)
            vals = remaining[["q1_mean", "q1_std"]].to_numpy(dtype=float)
            dist = np.min(((vals[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
            remaining["diversity_distance"] = dist
            add_pick("diversity fill facility", remaining, ["diversity_distance"], False)
        else:
            add_pick("diversity fill facility", remaining, [FACILITY_COL])
    return pd.DataFrame(picks).head(MULTI_FACILITY_TARGET).reset_index(drop=True)


def make_plots(
    selected: dict,
    train_series: pd.DataFrame,
    test_series: pd.DataFrame,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    q2: pd.DataFrame,
) -> list[Path]:
    figure_paths: list[Path] = []
    selected_id = selected["facility_id"]
    cluster = selected["cluster"]

    def savefig(name: str) -> Path:
        path = OUT_DIR / name
        plt.tight_layout()
        plt.savefig(path, dpi=180, bbox_inches="tight")
        plt.close()
        figure_paths.append(path)
        shutil.copy2(path, REPORT_DIR / "week8_figures" / name)
        return path

    actual = test_series[[DATE_COL, "cna_minutes_per_resident"]].rename(
        columns={DATE_COL: "date", "cna_minutes_per_resident": "actual"}
    )
    plot_models = [
        "Bayesian ridge",
        "Q1-only peer Bayesian ridge",
        "Q1 local composite-cluster Bayesian ridge",
        "MC Dropout neural net",
        "Rolling 7-day mean",
    ]

    plt.figure(figsize=(12, 5))
    plt.plot(train_series[DATE_COL], train_series["cna_minutes_per_resident"], color="#748094", label="Q1 history")
    plt.plot(test_series[DATE_COL], test_series["cna_minutes_per_resident"], color="#17233c", label="Q2 actual")
    best = predictions[predictions["model"] == metrics.iloc[0]["model"]]
    plt.plot(best["date"], best["prediction"], color="#c6532b", label=f"Best model: {metrics.iloc[0]['model']}")
    plt.fill_between(best["date"], best["lower_90"], best["upper_90"], color="#c6532b", alpha=0.18, label="90% interval")
    plt.title(f"Selected facility prediction pilot: {selected_id} ({selected['facility_name']})")
    plt.ylabel(OUTCOME_NAME)
    plt.legend(loc="best")
    plt.grid(alpha=0.2)
    savefig("week8_selected_facility_prediction.png")

    plt.figure(figsize=(12, 5))
    plt.plot(actual["date"], actual["actual"], color="#17233c", linewidth=2.2, label="Actual")
    for model in plot_models:
        sub = predictions[predictions["model"] == model]
        if not sub.empty:
            plt.plot(sub["date"], sub["prediction"], linewidth=1.7, label=model)
    plt.title("April-May 2025 recursive forecasts by model")
    plt.ylabel(OUTCOME_NAME)
    plt.legend(loc="best")
    plt.grid(alpha=0.2)
    savefig("week8_model_forecast_comparison.png")

    plt.figure(figsize=(10, 4.8))
    ordered = metrics.sort_values("mse")
    x = np.arange(len(ordered))
    plt.bar(x - 0.18, ordered["mse"], width=0.36, color="#3c6e71", label="MSE")
    plt.bar(x + 0.18, ordered["mis_90"], width=0.36, color="#c6532b", label="MIS 90%")
    plt.xticks(x, ordered["model"], rotation=35, ha="right")
    plt.title("Point accuracy and interval accuracy")
    plt.ylabel("Score; lower is better")
    plt.legend()
    plt.grid(axis="y", alpha=0.2)
    savefig("week8_model_metrics.png")

    assignment = pd.read_csv(CNA_ASSIGNMENT_FILE)
    assignment[FACILITY_COL] = assignment[FACILITY_COL].astype(str)
    members = assignment.loc[assignment["cluster"] == cluster, FACILITY_COL].tolist()
    q2_cluster = q2[q2[FACILITY_COL].isin(members)].copy()
    bands = (
        q2_cluster.groupby(DATE_COL)["cna_minutes_per_resident"]
        .agg(
            p10=lambda s: np.nanpercentile(s, 10),
            p50=lambda s: np.nanpercentile(s, 50),
            p90=lambda s: np.nanpercentile(s, 90),
        )
        .reset_index()
    )
    plt.figure(figsize=(12, 5))
    plt.fill_between(bands[DATE_COL], bands["p10"], bands["p90"], color="#9fb8c9", alpha=0.28, label="Cluster 10-90% band")
    plt.plot(bands[DATE_COL], bands["p50"], color="#3c6e71", linewidth=2, label="Cluster median")
    plt.plot(test_series[DATE_COL], test_series["cna_minutes_per_resident"], color="#17233c", linewidth=2, label="Selected facility")
    plt.title(f"Week 7 CNA cluster context for selected facility (cluster {cluster}, n={selected['cluster_size']})")
    plt.ylabel(OUTCOME_NAME)
    plt.legend(loc="best")
    plt.grid(alpha=0.2)
    savefig("week8_cluster_context.png")

    multi_summary_path = OUT_DIR / "multi_facility_model_summary.csv"
    if multi_summary_path.exists():
        multi_summary = pd.read_csv(multi_summary_path)
        if not multi_summary.empty:
            ordered_multi = multi_summary.sort_values("mean_mse").copy()
            labels = ordered_multi["model"].str.replace(" Bayesian ridge", "", regex=False)
            x = np.arange(len(ordered_multi))
            plt.figure(figsize=(11, 4.8))
            plt.bar(x - 0.18, ordered_multi["mean_mse"], width=0.36, color="#3c6e71", label="Mean MSE")
            plt.bar(x + 0.18, ordered_multi["mean_mis"], width=0.36, color="#c6532b", label="Mean MIS 90%")
            plt.xticks(x, labels, rotation=30, ha="right")
            plt.title("8-facility benchmark: mean point and interval scores")
            plt.ylabel("Score; lower is better")
            plt.legend()
            plt.grid(axis="y", alpha=0.2)
            savefig("week8_multi_facility_summary.png")

    return figure_paths


def write_report(selected: dict, metrics: pd.DataFrame, figure_paths: list[Path]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "week8_single_facility_prediction_report.md"
    best = metrics.iloc[0]
    best_interval = metrics.sort_values("mis_90").iloc[0]
    bayes = metrics[metrics["model"] == "Bayesian ridge"].iloc[0]
    q1_peer = metrics[metrics["model"] == "Q1-only peer Bayesian ridge"].iloc[0]
    q1_composite = metrics[metrics["model"] == "Q1 local composite-cluster Bayesian ridge"].iloc[0]
    retrospective = metrics[metrics["model"] == "Retrospective Week 7 cluster Bayesian ridge"].iloc[0]
    random_forest = metrics[metrics["model"] == "Random forest ensemble"].iloc[0]
    mc_dropout = metrics[metrics["model"] == "MC Dropout neural net"].iloc[0]
    q1_peer_mse_increase = 100.0 * (q1_peer["mse"] - bayes["mse"]) / bayes["mse"]
    q1_peer_mis_reduction = 100.0 * (bayes["mis_90"] - q1_peer["mis_90"]) / bayes["mis_90"]
    q1_peer_coverage_gain = 100.0 * (q1_peer["coverage_90"] - bayes["coverage_90"])
    random_repeats = pd.read_csv(OUT_DIR / "random_peer_repeat_results.csv") if (OUT_DIR / "random_peer_repeat_results.csv").exists() else pd.DataFrame()
    multi_summary = pd.read_csv(OUT_DIR / "multi_facility_model_summary.csv") if (OUT_DIR / "multi_facility_model_summary.csv").exists() else pd.DataFrame()
    portfolio = pd.read_csv(OUT_DIR / "multi_facility_portfolio.csv") if (OUT_DIR / "multi_facility_portfolio.csv").exists() else pd.DataFrame()
    random_repeat_text = ""
    if not random_repeats.empty:
        q1_beats_random_mse = 100.0 * float((random_repeats["mse"] > q1_peer["mse"]).mean())
        q1_beats_random_mis = 100.0 * float((random_repeats["mis_90"] > q1_peer["mis_90"]).mean())
        random_repeat_text = (
            f"Across **{len(random_repeats)}** random-peer repetitions, random pooling has mean MSE "
            f"**{random_repeats['mse'].mean():.2f}** (SD **{random_repeats['mse'].std(ddof=1):.2f}**) and mean MIS "
            f"**{random_repeats['mis_90'].mean():.2f}** (SD **{random_repeats['mis_90'].std(ddof=1):.2f}**). "
            f"The Q1-only peer model beats **{q1_beats_random_mse:.0f}%** of random-peer repeats on MSE and "
            f"**{q1_beats_random_mis:.0f}%** on MIS."
        )
    model_group_rows = [
        {
            "Model group": "Simple local-history baselines",
            "Best role": "Persistence benchmark",
            "Current finding": "Rolling/last-value baselines remain competitive and set a useful minimum bar.",
        },
        {
            "Model group": "Facility-only ridge/Bayesian ridge",
            "Best role": "Clean single-facility baseline",
            "Current finding": f"Facility-only Bayesian ridge has MSE {bayes['mse']:.2f} and MIS {bayes['mis_90']:.2f}; it is strong for this stable facility.",
        },
        {
            "Model group": "Q1-only peer pooling",
            "Best role": "No-leakage peer-sharing test",
            "Current finding": f"Worse MSE than facility-only, but better Bayesian interval score with MIS {q1_peer['mis_90']:.2f}; not yet evidence of better point forecasting.",
        },
        {
            "Model group": "Q1 local composite clustering",
            "Best role": "No-leakage bridge to Week 7 method",
            "Current finding": f"Uses Q1 DTW/correlation/level clustering; MSE {q1_composite['mse']:.2f}, MIS {q1_composite['mis_90']:.2f}.",
        },
        {
            "Model group": "Random forest ensemble",
            "Best role": "Stronger tree-based baseline",
            "Current finding": f"Best interval-score model in the selected facility with MIS {random_forest['mis_90']:.2f}.",
        },
        {
            "Model group": "Random/all-facility pooling",
            "Best role": "Generic pooling controls",
            "Current finding": "Best point accuracy in the single-facility pilot, but intervals are wide and cluster-specific value is not proven.",
        },
        {
            "Model group": "MC Dropout neural net",
            "Best role": "Neural uncertainty scaffold",
            "Current finding": f"Bayesian-deep-learning-style baseline; under-covers with coverage {mc_dropout['coverage_90']:.2f}.",
        },
    ]
    model_group_table = pd.DataFrame(model_group_rows)
    interval_interpretation_table = pd.DataFrame(
        [
            {
                "Model type": "All-facility pooled Bayesian ridge",
                "Point accuracy": "Strong in selected facility",
                "Coverage": "High",
                "Interval width": "Wide",
                "Interpretation": "Good MSE, but less sharp uncertainty intervals.",
            },
            {
                "Model type": "Random forest ensemble",
                "Point accuracy": "Moderate",
                "Coverage": "High",
                "Interval width": "Narrower",
                "Interpretation": "Best selected-facility MIS; tree baselines deserve stronger follow-up.",
            },
            {
                "Model type": "Q1-only peer Bayesian ridge",
                "Point accuracy": "Weaker",
                "Coverage": "High",
                "Interval width": "Narrow",
                "Interpretation": "Good Bayesian interval score, but not evidence of better point forecasting.",
            },
            {
                "Model type": "MC Dropout neural net",
                "Point accuracy": "Moderate",
                "Coverage": "Low",
                "Interval width": "Narrow",
                "Interpretation": "Useful neural scaffold, but under-calibrated.",
            },
        ]
    )

    def md_table(df: pd.DataFrame) -> str:
        headers = list(df.columns)
        rows = []
        for _, row in df.iterrows():
            vals = []
            for value in row:
                if isinstance(value, (float, np.floating)):
                    vals.append(f"{value:.3f}")
                else:
                    vals.append(str(value))
            rows.append(vals)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        lines.extend("| " + " | ".join(vals) + " |" for vals in rows)
        return "\n".join(lines)

    lines = [
        "# Week 8 Report: Single-Facility CNA Forecasting Pilot and Cluster-Pooled Bayesian Baseline",
        "",
        "## Executive Summary",
        "",
        "Week 8 moves from clustering to forecasting. The analysis uses one nursing home facility as a prediction pilot, trains on its Q1 2025 CNA staffing trajectory, and predicts CNA minutes per resident for April-May 2025. This report builds the forecasting scaffold requested after the clustering stage. It now includes simple baselines, regression/tree comparisons, Bayesian ridge models, same-cluster and control pooling comparisons, and a lightweight MC Dropout neural-network uncertainty model. It is still a pilot, not the final Bayesian deep-learning or transfer-learning model.",
        "",
        f"The selected facility is **{selected['facility_name']}** (`PROVNUM={selected['facility_id']}`), a {selected['overall_rating']:.0f}-star facility in {selected['county']} County. It belongs to retrospective Week 7 CNA composite cluster **{selected['cluster']}**, which contains **{selected['cluster_size']}** facilities. The primary prediction window contains **{selected['prediction_days']}** daily observations.",
        "",
        f"The best point-accuracy model is **{best['model']}** with MSE **{best['mse']:.2f}**, RMSE **{best['rmse']:.2f}**, MAE **{best['mae']:.2f}**, and MIS **{best['mis_90']:.2f}**. The best interval-score model is **{best_interval['model']}** with MIS **{best_interval['mis_90']:.2f}**.",
        "",
        f"The leakage-aware information-sharing result is nuanced. The **Q1-only peer Bayesian ridge** model is not the best point-accuracy model, but it gives the best interval score among the Bayesian pooling models without using April-May outcomes to define the peer group. Compared with facility-only Bayesian ridge, Q1-only peer pooling **increases MSE by {q1_peer_mse_increase:.1f}%**, **reduces MIS by {q1_peer_mis_reduction:.1f}%**, and does not change 90% interval coverage. Because random-peer and all-facility pooling are also strong, this one-facility result does **not** prove that cluster-specific pooling is superior yet.",
        "",
        f"A new no-leakage **Q1 local composite-cluster Bayesian ridge** model directly tests the Week 7 idea using only Q1 trajectories. It uses DTW, correlation, and level difference inside a local candidate pool and has MSE **{q1_composite['mse']:.2f}** and MIS **{q1_composite['mis_90']:.2f}**. This model is methodologically important, but it is not yet performance-superior.",
        "",
        f"In the 8-facility extension, **facility-only Bayesian ridge** performs best on mean MSE, which reinforces that cluster/peer pooling is not yet proven to improve prediction broadly.",
        "",
        f"The MC Dropout neural network adds a Bayesian-deep-learning-style result to the Week 8 benchmark. It has MSE **{mc_dropout['mse']:.2f}**, coverage **{mc_dropout['coverage_90']:.2f}**, and MIS **{mc_dropout['mis_90']:.2f}**. This model is intentionally lightweight and self-contained, but it establishes the neural uncertainty workflow needed for the next version.",
        "",
        random_repeat_text,
        "",
        "Overall, this pilot establishes the forecasting and uncertainty-evaluation framework, but the current evidence does not yet support a strong claim that composite-cluster pooling improves prediction across facilities.",
        "",
        "## 1. Purpose",
        "",
        "The purpose of this week is to build a prediction pipeline after the clustering stage. Previous work identified groups of facilities with similar CNA and RN staffing trajectories. This report asks whether those clusters can begin to support prediction for a single facility. The immediate task is narrow: use recent historical staffing output from one facility to forecast future CNA minutes per resident and evaluate both point prediction and uncertainty intervals.",
        "",
        "The broader research logic is:",
        "",
        "1. Cluster facilities using trajectory similarity.",
        "2. Select one facility and establish a baseline forecasting task.",
        "3. Compare simple baselines, regression-style methods, and Bayesian uncertainty-aware methods.",
        "4. Test whether information from facilities in the same cluster improves individual-facility prediction.",
        "5. Use this framework later for Bayesian deep learning or transfer-learning models.",
        "",
        "The table below maps the current report to the requested next step.",
        "",
        "| Requested item | Current status |",
        "| --- | --- |",
        "| One nursing home facility | Completed. |",
        "| Use 3-4 months of historical performance | Completed using Q1 2025 daily CNA history. |",
        "| Predict next 1-2 months | Completed using April-May 2025. |",
        "| Report MSE | Completed for all models. |",
        "| Report interval accuracy / MIS | Completed for 90% intervals. |",
        "| Regression/tree comparison | Completed with ridge regression, a lightweight regression tree, and a random-forest-style tree ensemble; XGBoost/LightGBM remain future work. |",
        "| Bayesian deep learning | Not completed as a full Bayesian deep learning model; an initial Bayesian-deep-learning-style scaffold is completed with a lightweight MC Dropout neural network, while full PyTorch/Pyro Bayesian neural models remain future work. |",
        "| Share information within cluster | Partially completed as a pilot comparison through Q1 summary peers, Q1 local composite-cluster peers, and retrospective Week 7 cluster pooling; final full pre-forecast composite-cluster sharing remains future work. |",
        "| Compare all-facility and random pooling controls | Completed for Bayesian ridge. |",
        f"| Multiple facilities | Extended with a small {len(portfolio) if not portfolio.empty else 0}-facility benchmark portfolio; larger all-eligible evaluation remains future work. |",
        "",
        "## 2. Selected Facility",
        "",
        f"The selected facility is **{selected['facility_name']}** (`PROVNUM={selected['facility_id']}`), located in {selected['city']}, {selected['county']} County. It belongs to Week 7 CNA composite cluster **{selected['cluster']}**, which contains **{selected['cluster_size']}** facilities.",
        "",
        f"Selection rule: {selected['selection_rule']}",
        "",
        "| Field | Value |",
        "|---|---:|",
        f"| Overall CMS rating | {selected['overall_rating']:.1f} |",
        f"| Q1 2025 history days | {selected['q1_days']} |",
        f"| Q2 2025 available days | {selected['q2_days']} |",
        f"| Primary prediction window | {PREDICTION_START.date()} to {PREDICTION_END.date()} |",
        f"| Primary prediction days | {selected['prediction_days']} |",
        f"| Facility-only training rows | {selected['facility_training_rows']} |",
        f"| Q1-only peer training facilities | {selected['q1_peer_training_facilities']} |",
        f"| Q1-only peer training rows | {selected['q1_peer_training_rows']} |",
        f"| Q1 local composite-cluster training facilities | {selected['q1_composite_training_facilities']} |",
        f"| Q1 local composite-cluster training rows | {selected['q1_composite_training_rows']} |",
        f"| Retrospective Week 7 cluster training facilities | {selected['retrospective_cluster_training_facilities']} |",
        f"| Retrospective Week 7 cluster training rows | {selected['retrospective_cluster_training_rows']} |",
        f"| All-facility pooled training facilities | {selected['all_facility_training_facilities']} |",
        f"| Random-peer pooled training facilities | {selected['random_peer_training_facilities']} |",
        f"| Q1-only peer group rule | {selected['q1_peer_group_rule']} |",
        f"| Q1 local composite-cluster rule | {selected['q1_composite_group_rule']} |",
        f"| Q1 mean CNA minutes per resident | {selected['q1_mean']:.2f} |",
        f"| April-May mean CNA minutes per resident | {selected['primary_mean']:.2f} |",
        f"| Mean change from Q1 to April-May | {selected['mean_change']:.2f} |",
        f"| Full Q2 mean CNA minutes per resident | {selected['q2_mean']:.2f} |",
        f"| Full Q2 standard deviation | {selected['q2_std']:.2f} |",
        f"| Full Q2 range | {selected['q2_range']:.2f} |",
        f"| Q2 zero-day fraction | {selected['q2_zero_day_fraction']:.3f} |",
        "",
        "This facility is useful as an initial demonstration case because it has complete Q1 and Q2 coverage and no Q1 zero-day reporting signal. It is also a relatively stable 5-star facility, so it should not be treated as representative of difficult forecasting cases. The model inputs and peer definitions use pre-forecast Q1 information; Q2 completeness is used only to ensure that the holdout window can be evaluated, not to select a facility with favorable April-May outcomes.",
        "",
        "## 3. Prediction Design",
        "",
        "The training window is Q1 2025 and the primary prediction window is April-May 2025, which matches the requested one-to-two-month future horizon. Forecasts are recursive: after the first future day, lagged features use previous predictions rather than future observed values. This avoids test-period leakage.",
        "",
        "A key correction in this version is the treatment of cluster membership. The Week 7 composite clusters were created from Q2 2025 trajectories, so using those clusters directly for April-May prediction would be retrospective and could leak future outcome information. Therefore, the primary leakage-aware pooling comparisons use Q1-only information: one historical peer group from Q1 summary features and one local composite-cluster peer group from Q1 DTW, correlation, and level distance. The Week 7 cluster-pooled model is retained but explicitly labeled as retrospective/oracle context rather than a strict forecasting design.",
        "",
        f"The Q1 local composite-cluster model uses a {Q1_COMPOSITE_CANDIDATE_SIZE}-candidate pool for the selected facility as a computational compromise: it makes constrained DTW feasible without a fast DTW backend while still giving the local clustering enough candidate facilities. The selected facility's local Q1 composite cluster contains **{selected['q1_composite_training_facilities']}** facilities after complete-linkage clustering and cut selection. In the 8-facility extension, Q1 summary-peer and random-peer controls use **{DEFAULT_PEER_GROUP_SIZE}** facilities for comparability, while the local composite model uses a smaller {MULTI_Q1_COMPOSITE_CANDIDATE_SIZE}-candidate pool for feasible DTW clustering.",
        "",
        "The outcome is CNA minutes per resident, computed as:",
        "",
        "`CNA minutes per resident = 60 * Hrs_CNA / MDScensus`",
        "",
        "The evaluation uses mean squared error (MSE) for point prediction and mean interval score (MIS) for 90% prediction intervals. Lower values are better for both metrics. Coverage reports the fraction of April-May days where the actual value falls inside the 90% prediction interval.",
        "",
        "The main evaluation formulas are:",
        "",
        "`MSE = mean((actual_t - prediction_t)^2)`",
        "",
        "`MIS_alpha = mean((upper_t - lower_t) + (2/alpha)(lower_t - actual_t)I(actual_t < lower_t) + (2/alpha)(actual_t - upper_t)I(actual_t > upper_t))`",
        "",
        "For this report, `alpha = 0.10`, corresponding to a 90% prediction interval.",
        "",
        "## 4. Models Compared",
        "",
        "The pilot compares fourteen models. The first four are simple baselines: historical mean, last-value naive, seasonal naive using the value seven days earlier, and rolling 7-day mean. These baselines are important because staffing trajectories can be locally persistent; a future complex model must outperform them to be worthwhile.",
        "",
        f"The next three models are regression/tree comparisons: ridge regression with lag and calendar features, a lightweight regression tree, and a random-forest-style ensemble with 40 bootstrap trees. The neural model is a lightweight MC Dropout multilayer perceptron with one hidden layer of 24 units, dropout rate 0.15, {MC_DROPOUT_SAMPLES} Monte Carlo samples at prediction time, 900 full-batch training epochs, and learning rate 0.015. Inputs are standardized using training data only. During recursive prediction, the mean MC Dropout forecast is appended to the history for the next day, and the 90% interval is computed from a normal approximation using MC predictive variance plus training residual variance.",
        "",
        "The Bayesian ridge comparisons test information sharing. Facility-only Bayesian ridge trains only on the selected facility. Q1-only peer Bayesian ridge trains on facilities selected from pre-forecast Q1 similarity features. Q1 local composite-cluster Bayesian ridge trains on a local no-leakage composite cluster built from Q1 DTW, correlation, and level difference. All-facility pooled Bayesian ridge tests whether simply adding more data helps. Random-peer pooled Bayesian ridge tests whether any same-size peer group helps. Retrospective Week 7 cluster Bayesian ridge uses the Week 7 Q2 composite cluster only as an oracle/context comparison.",
        "",
        "Prediction intervals are constructed consistently from model-specific predictive variance. Historical, seasonal, rolling, ridge, tree, and forest models use residual- or ensemble-based normal intervals fit only from Q1 training data. Bayesian ridge uses posterior predictive variance. MC Dropout uses Monte Carlo predictive variance plus training residual variance. These intervals are preliminary and are not yet conformally calibrated.",
        "",
        "The feature set includes lag 1, lag 2, lag 7, lag 14, rolling 7-day mean, rolling 14-day mean, rolling 7-day standard deviation, weekend indicator, day-of-week sine and cosine terms, and a forecast-step trend term.",
        "",
        "## 5. Results",
        "",
        md_table(metrics[["model", "mse", "rmse", "mae", "coverage_90", "mean_interval_width_90", "mis_90"]]),
        "",
        f"The best point-prediction model is **{best['model']}** with MSE **{best['mse']:.2f}**, RMSE **{best['rmse']:.2f}**, MAE **{best['mae']:.2f}**, 90% coverage **{best['coverage_90']:.2f}**, and MIS **{best['mis_90']:.2f}**.",
        "",
        f"The facility-only Bayesian ridge model has MSE **{bayes['mse']:.2f}**, 90% coverage **{bayes['coverage_90']:.2f}**, and MIS **{bayes['mis_90']:.2f}**. Its point predictions are competitive for this stable facility, which is a useful reminder that a clean single facility can sometimes be forecast well without borrowing much information.",
        "",
        f"The Q1-only peer Bayesian ridge model has MSE **{q1_peer['mse']:.2f}**, 90% coverage **{q1_peer['coverage_90']:.2f}**, and MIS **{q1_peer['mis_90']:.2f}**. This is the primary no-leakage peer-pooling result because the peer group is built only from Q1 data. It improves interval score relative to several alternatives, but it does not improve point MSE for this facility. The retrospective Week 7 cluster Bayesian ridge model has MSE **{retrospective['mse']:.2f}**, 90% coverage **{retrospective['coverage_90']:.2f}**, and MIS **{retrospective['mis_90']:.2f}**, but it should not be interpreted as a strict forecasting result because the Week 7 cluster was built from Q2 trajectories.",
        "",
        f"The Q1 local composite-cluster Bayesian ridge model has MSE **{q1_composite['mse']:.2f}**, 90% coverage **{q1_composite['coverage_90']:.2f}**, and MIS **{q1_composite['mis_90']:.2f}**. This model is the closest Week 8 bridge to the Week 7 composite-clustering idea while avoiding April-May leakage. The current local composite-cluster result is methodologically important but not yet performance-superior; it needs full-state Q1 recomputation and multi-facility testing before it can support a stronger prediction claim.",
        "",
        f"The random forest ensemble has the best MIS in the selected-facility pilot, with MIS **{random_forest['mis_90']:.2f}**. This suggests stronger tree-based baselines may be competitive for interval prediction and should remain in the next benchmark.",
        "",
        "Ridge regression and Bayesian ridge have the same point predictions in this implementation because the Bayesian ridge posterior mean is the ridge solution under the same Gaussian prior/penalty. Their difference is uncertainty: Bayesian ridge additionally estimates posterior predictive variance and therefore produces different interval metrics.",
        "",
        "The MSE-versus-MIS tradeoff is important. Random-peer and all-facility pooled Bayesian ridge have the best point accuracy, but their 100% coverage comes with very wide intervals, so their MIS is relatively high. Q1-only peer pooling has worse point accuracy, but it has the best MIS among Bayesian pooling models because it keeps full coverage with a much narrower interval. This means the current one-facility result supports the value of evaluating both point accuracy and interval quality, but it does not yet prove that the chosen peer/cluster definition is better than broader or random pooling.",
        "",
        "The repeated random-peer control is important because one random peer group can be lucky. The current repeated-control result is:",
        "",
        random_repeat_text if random_repeat_text else "Random-peer repeat results were not available.",
        "",
        "The model groups can be summarized as follows:",
        "",
        md_table(model_group_table),
        "",
        "Coverage alone is not enough. Some models reach very high coverage by producing wide intervals, while other models produce sharper intervals but miss too often. Therefore, MSE, coverage, interval width, and MIS should be read together.",
        "",
        md_table(interval_interpretation_table),
        "",
        "## 6. Multi-Facility Extension",
        "",
        f"To reduce dependence on one stable facility, the pipeline now also evaluates a small portfolio of **{len(portfolio) if not portfolio.empty else 0}** facilities selected to cover different roles such as stable high-rating, low-rating, high-volatility, large-shift, low-level, high-level, and test-period volatile cases. This is still not a full generalization study, but it is a stronger diagnostic than one facility alone.",
        "",
        md_table(
            multi_summary[
                [
                    "model",
                    "facilities",
                    "mean_mse",
                    "median_mse",
                    "mean_nrmse",
                    "median_nrmse",
                    "mean_mis",
                    "median_mis",
                    "mean_coverage_90",
                    "median_coverage_90",
                    "mse_win_count",
                    "mis_win_count",
                ]
            ]
        )
        if not multi_summary.empty
        else "Multi-facility summary was not available.",
        "",
        "The multi-facility table should be read as a pilot diagnostic, not as a final model ranking. It helps reveal whether single-facility conclusions are stable across several facility types. The portfolio includes difficult high-volatility and large-shift facilities, so average MSE is much larger than the selected stable facility. Because MSE is scale-dependent, the table also reports normalized RMSE (`mean_nrmse` and `median_nrmse`), computed as RMSE divided by each facility's actual mean CNA minutes per resident in the evaluation window. Median metrics and per-facility results should be interpreted alongside mean metrics because mean MSE is sensitive to difficult cases. Per-facility results are saved in `multi_facility_model_results.csv`.",
        "",
        "In this small portfolio, Q1 local composite-cluster pooling is close to Q1 summary-peer pooling but does not outperform it on mean MSE or mean MIS in the standardized 55-peer comparison. Both remain worse than facility-only Bayesian ridge. Facility-only Bayesian ridge has the lowest mean MSE and the most MSE wins. That finding strengthens the caution in this report: the current evidence supports the forecasting scaffold and pooling controls, but it does not yet show that Q1 peers or retrospective clusters improve prediction broadly.",
        "",
        "## 7. Key Interpretation",
        "",
        "There are four main findings from Week 8:",
        "",
        "1. **The prediction task is now operational.** The pipeline creates a training window, a future test window, recursive forecasts, MSE, coverage, MIS, daily predictions, and figures.",
        "2. **Pooling can help in the selected facility, but the 8-facility extension does not yet show broad pooling benefit.** Facility-only Bayesian ridge performs best on mean MSE across the small portfolio, so cluster-specific value remains unproven.",
        "3. **Leakage-aware controls are now included.** Q1-only summary peer pooling, Q1 local composite-cluster pooling, all-facility pooling, random-peer pooling, and retrospective Week 7 cluster pooling are reported separately. This prevents the report from overclaiming based on a Q2-derived cluster.",
        "4. **The neural uncertainty model is now present but preliminary.** MC Dropout provides a Bayesian-deep-learning-style baseline, but it is still a small MLP rather than the final PyTorch/Pyro Bayesian model.",
        "",
        "This result should be presented carefully. The strongest conclusion is not that the Bayesian, neural, or cluster method is already best. The strongest conclusion is that the evaluation scaffold is now leakage-aware, uncertainty-aware, and able to test whether cluster-based information sharing is truly better than generic pooling.",
        "",
        "The main contribution of Week 8 is not a final superior model, but a leakage-aware forecasting benchmark that can now test whether pre-forecast cluster-based information sharing improves individual-facility prediction.",
        "",
        "## 8. Generated Output Files",
        "",
        "The Week 8 pipeline writes the following reproducible outputs:",
        "",
        "| Output | Purpose |",
        "| --- | --- |",
        "| `selected_facility_metadata.csv` | Facility identity, cluster membership, data coverage, and staffing summary. |",
        "| `selected_facility_q1_history.csv` | Q1 2025 daily CNA history used for facility-only training. |",
        "| `selected_facility_q2_actual.csv` | April-May 2025 actual CNA values used for evaluation. |",
        "| `selected_facility_training_features.csv` | Facility-only supervised lag/calendar feature table. |",
        "| `q1_only_peer_group.csv` | No-leakage Q1-only historical peer group used for the primary peer-pooling comparison. |",
        "| `q1_only_peer_training_features.csv` | Q1-only peer pooled training rows. |",
        "| `q1_local_composite_cluster_group.csv` | Local no-leakage Q1 composite cluster built from DTW, correlation, and level distance. |",
        "| `q1_local_composite_cluster_training_features.csv` | Q1 local composite-cluster pooled training rows. |",
        "| `retrospective_week7_cluster_training_features.csv` | Week 7 Q2 cluster pooled rows, retained only as retrospective/oracle context. |",
        "| `all_facility_training_features.csv` | All eligible Q1 facilities used as a broad pooling control. |",
        "| `random_peer_training_features.csv` | Random same-size peer group used as a pooling control. |",
        "| `random_peer_repeat_results.csv` | Thirty random-peer repetitions used to assess whether one random group was lucky. |",
        "| `multi_facility_portfolio.csv` | Small portfolio of facilities selected for broader diagnostic evaluation. |",
        "| `multi_facility_model_results.csv` | Per-facility model metrics for the portfolio benchmark. |",
        "| `multi_facility_model_summary.csv` | Average and median performance across the portfolio benchmark. |",
        "| `multi_facility_q1_local_composite_cluster_groups.csv` | Local Q1 composite-cluster membership details for each facility in the 8-facility benchmark. |",
        "| `daily_predictions.csv` | Daily predictions, 90% intervals, errors, and coverage flags for every model. |",
        "| `model_metrics.csv` | Model-level MSE, RMSE, MAE, coverage, interval width, and MIS. |",
        "",
        "These files make the pilot auditable: the report summarizes the findings, while the CSV outputs preserve the day-level predictions and model inputs needed for follow-up checks.",
        "",
        "## 9. Figures",
        "",
    ]
    figure_captions = {
        "week8_selected_facility_prediction.png": "Figure 1. Selected-facility prediction. Q1 history is used to forecast April-May CNA minutes per resident; the best model tracks the central level but cannot fully capture every daily spike.",
        "week8_model_forecast_comparison.png": "Figure 2. Model comparison over the prediction window. Simple local-history models remain strong, while Q1-only peer, Q1 local composite-cluster, and MC Dropout models show uncertainty-aware extensions.",
        "week8_model_metrics.png": "Figure 3. MSE and MIS comparison. Pooling controls perform strongly, so future work must show that cluster-based pooling beats all-facility and random-peer pooling across multiple facilities.",
        "week8_cluster_context.png": "Figure 4. Retrospective Week 7 cluster context. The selected facility is compared against the Q2-derived Week 7 cluster band; this figure is descriptive context, not a no-leakage forecasting input.",
        "week8_multi_facility_summary.png": "Figure 5. Multi-facility benchmark summary. Facility-only Bayesian ridge has the strongest mean MSE in this small portfolio, while Q1 local composite clustering remains close to Q1 summary peers but is not yet superior overall.",
    }
    for path in figure_paths:
        rel = Path("week8_figures") / path.name
        lines.extend([f"![]({rel.as_posix()})", "", f"*{figure_captions[path.name]}*", ""])

    lines.extend(
        [
            "## 10. Limitations",
            "",
            "The analysis now includes a small multi-facility extension, but it is still not a full generalization study. The portfolio is intentionally diverse, yet the final manuscript should evaluate all eligible facilities or a much larger prespecified sample.",
            "",
            "The MC Dropout neural network is a lightweight self-contained neural uncertainty model, not the final Bayesian deep learning implementation. A stronger version should use PyTorch or Pyro, test MLP and recurrent architectures, and tune dropout/architecture on a validation period.",
            "",
            "The interval results should be interpreted as preliminary. Coverage is not yet well calibrated: several Bayesian ridge pooling models achieve 100% coverage because their intervals are wide, while MC Dropout and the regression tree under-cover. Future models should improve calibration rather than simply maximize coverage, using split-conformal or residual calibration and reporting coverage at 80%, 90%, and 95%.",
            "",
            "The Week 7 cluster-pooled result is retrospective because the Week 7 cluster was built from Q2 trajectories. The no-leakage Q1 local composite-cluster result is the closest current bridge to the Week 7 method, but it is built inside a local candidate pool rather than by recomputing the full statewide Q1 composite distance matrix. A stronger next version should rebuild full composite clusters using only data available before each prediction window.",
            "",
            "## 11. Next Step",
            "",
            "The immediate next step is to keep this benchmark and scale it in priority order: first rebuild full statewide composite clusters using only pre-forecast data, then keep the Q1 composite-cluster model in the multi-facility benchmark, expand from the current 8-facility portfolio to a larger prespecified sample or all eligible facilities, calibrate prediction intervals, and finally strengthen the Bayesian deep learning models. The next model should still report MSE, coverage, and MIS, but it should compare facility-only, pre-forecast same-cluster, all-facility, random-peer, and nearest-neighbor pooling settings.",
            "",
            "The selected facility remains useful as a clean demonstration case, but the next report should focus more on the expanded facility portfolio rather than depending on one example.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    reset_output_dir()
    np.random.seed(RANDOM_SEED)

    q1 = load_quarter(Q1_FILE)
    q2 = load_quarter(Q2_FILE)
    selected = select_facility(q1, q2)

    train_series = facility_series(q1, selected["facility_id"]).dropna(subset=["cna_minutes_per_resident"])
    test_series = facility_series(q2, selected["facility_id"]).dropna(subset=["cna_minutes_per_resident"])
    test_series = test_series[
        (test_series[DATE_COL] >= PREDICTION_START) & (test_series[DATE_COL] <= PREDICTION_END)
    ].reset_index(drop=True)
    selected["prediction_days"] = int(len(test_series))
    selected["q1_mean"] = float(train_series["cna_minutes_per_resident"].mean())
    selected["primary_mean"] = float(test_series["cna_minutes_per_resident"].mean())
    selected["mean_change"] = selected["primary_mean"] - selected["q1_mean"]
    train_supervised = build_supervised_frame(train_series)
    retrospective_cluster_supervised = cluster_training_frame(q1, selected["cluster"], selected["facility_id"])
    selected_peer_group_size = selected["cluster_size"] if selected["cluster_size"] > 1 else DEFAULT_PEER_GROUP_SIZE
    q1_peer_members, q1_peer_table = q1_historical_peer_group(q1, selected["facility_id"], selected_peer_group_size)
    q1_peer_supervised = training_frame_for_members(q1, q1_peer_members, selected["facility_id"])
    q1_composite_members, q1_composite_table = q1_local_composite_cluster_group(
        q1, selected["facility_id"], selected_peer_group_size
    )
    q1_composite_supervised = training_frame_for_members(q1, q1_composite_members, selected["facility_id"])
    all_members = all_facility_members(q1)
    all_facility_supervised = training_frame_for_members(q1, all_members, selected["facility_id"])
    random_members = random_peer_group(q1, selected["facility_id"], len(q1_peer_members))
    random_peer_supervised = training_frame_for_members(q1, random_members, selected["facility_id"])

    selected["facility_training_rows"] = int(len(train_supervised))
    selected["retrospective_cluster_training_rows"] = int(len(retrospective_cluster_supervised))
    selected["retrospective_cluster_training_facilities"] = int(retrospective_cluster_supervised[FACILITY_COL].nunique())
    selected["q1_peer_training_rows"] = int(len(q1_peer_supervised))
    selected["q1_peer_training_facilities"] = int(q1_peer_supervised[FACILITY_COL].nunique())
    selected["q1_peer_group_rule"] = (
        f"{len(q1_peer_members)} nearest eligible facilities in Q1 summary-feature space, "
        "matched to the retrospective Week 7 cluster size for a same-size no-leakage comparison."
    )
    selected["q1_composite_training_rows"] = int(len(q1_composite_supervised))
    selected["q1_composite_training_facilities"] = int(q1_composite_supervised[FACILITY_COL].nunique())
    selected["q1_composite_group_rule"] = (
        f"Local no-leakage Q1 composite clustering inside the {Q1_COMPOSITE_CANDIDATE_SIZE} nearest "
        f"Q1 historical candidates using {Q1_COMPOSITE_WEIGHTS['dtw_z']:.0%} DTW, "
        f"{Q1_COMPOSITE_WEIGHTS['corr_z']:.0%} correlation, and {Q1_COMPOSITE_WEIGHTS['level_diff']:.0%} level difference."
    )
    selected["all_facility_training_rows"] = int(len(all_facility_supervised))
    selected["all_facility_training_facilities"] = int(all_facility_supervised[FACILITY_COL].nunique())
    selected["random_peer_training_rows"] = int(len(random_peer_supervised))
    selected["random_peer_training_facilities"] = int(random_peer_supervised[FACILITY_COL].nunique())

    ridge = fit_ridge(train_supervised)
    tree = fit_tree(train_supervised)
    forest = fit_random_forest(train_supervised)
    bayes = fit_bayesian_ridge(train_supervised)
    retrospective_cluster_bayes = fit_bayesian_ridge(retrospective_cluster_supervised)
    q1_peer_bayes = fit_bayesian_ridge(q1_peer_supervised)
    q1_composite_bayes = fit_bayesian_ridge(q1_composite_supervised)
    all_facility_bayes = fit_bayesian_ridge(all_facility_supervised)
    random_peer_bayes = fit_bayesian_ridge(random_peer_supervised)
    mc_dropout = fit_mc_dropout_mlp(train_supervised)
    random_repeat_results = random_peer_repeat_summary(
        q1, selected["facility_id"], train_series, test_series, size=len(q1_peer_members)
    )
    portfolio, multi_facility_results, multi_facility_summary, multi_facility_composite_groups = multi_facility_benchmark(
        q1, q2, selected["facility_id"], all_facility_bayes
    )

    train_values = train_series["cna_minutes_per_resident"].to_numpy(dtype=float)
    test_dates = list(test_series[DATE_COL])

    prediction_frames = []
    for model_name, model in [
        ("Historical mean", None),
        ("Last value naive", None),
        ("Seasonal naive 7-day", None),
        ("Rolling 7-day mean", None),
        ("Ridge regression", ridge),
        ("Regression tree", tree),
        ("Random forest ensemble", forest),
        ("Bayesian ridge", bayes),
        ("MC Dropout neural net", mc_dropout),
        ("Q1-only peer Bayesian ridge", q1_peer_bayes),
        ("Q1 local composite-cluster Bayesian ridge", q1_composite_bayes),
        ("All-facility pooled Bayesian ridge", all_facility_bayes),
        ("Random-peer pooled Bayesian ridge", random_peer_bayes),
        ("Retrospective Week 7 cluster Bayesian ridge", retrospective_cluster_bayes),
    ]:
        prediction_frames.append(recursive_forecast(model_name, model, train_values, test_dates))

    raw_predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions, metrics = evaluate_predictions(raw_predictions, test_series)

    selected_df = pd.DataFrame([selected])
    selected_df.to_csv(OUT_DIR / "selected_facility_metadata.csv", index=False)
    train_series.to_csv(OUT_DIR / "selected_facility_q1_history.csv", index=False)
    test_series.to_csv(OUT_DIR / "selected_facility_q2_actual.csv", index=False)
    train_supervised.to_csv(OUT_DIR / "selected_facility_training_features.csv", index=False)
    retrospective_cluster_supervised.to_csv(OUT_DIR / "retrospective_week7_cluster_training_features.csv", index=False)
    q1_peer_supervised.to_csv(OUT_DIR / "q1_only_peer_training_features.csv", index=False)
    q1_composite_supervised.to_csv(OUT_DIR / "q1_local_composite_cluster_training_features.csv", index=False)
    all_facility_supervised.to_csv(OUT_DIR / "all_facility_training_features.csv", index=False)
    random_peer_supervised.to_csv(OUT_DIR / "random_peer_training_features.csv", index=False)
    q1_peer_table.to_csv(OUT_DIR / "q1_only_peer_group.csv", index=False)
    q1_composite_table.to_csv(OUT_DIR / "q1_local_composite_cluster_group.csv", index=False)
    random_repeat_results.to_csv(OUT_DIR / "random_peer_repeat_results.csv", index=False)
    portfolio.to_csv(OUT_DIR / "multi_facility_portfolio.csv", index=False)
    multi_facility_results.to_csv(OUT_DIR / "multi_facility_model_results.csv", index=False)
    multi_facility_summary.to_csv(OUT_DIR / "multi_facility_model_summary.csv", index=False)
    multi_facility_composite_groups.to_csv(OUT_DIR / "multi_facility_q1_local_composite_cluster_groups.csv", index=False)
    predictions.to_csv(OUT_DIR / "daily_predictions.csv", index=False)
    metrics.to_csv(OUT_DIR / "model_metrics.csv", index=False)

    figure_paths = make_plots(selected, train_series, test_series, predictions, metrics, q2)
    report_path = write_report(selected, metrics, figure_paths)

    print("Week 8 prediction pilot complete.")
    print(f"Selected facility: {selected['facility_id']} - {selected['facility_name']}")
    print(f"Selected cluster: {selected['cluster']} (n={selected['cluster_size']})")
    print(f"Best model by MSE: {metrics.iloc[0]['model']} | MSE={metrics.iloc[0]['mse']:.3f} | MIS90={metrics.iloc[0]['mis_90']:.3f}")
    print(f"Outputs: {OUT_DIR}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
