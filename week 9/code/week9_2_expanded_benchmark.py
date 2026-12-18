"""Week 9 corrected and expanded version of the Week 8 forecasting benchmark.

Corrections relative to Week 8
------------------------------
1. The evaluation portfolio is selected from preforecast Q1 features only.
2. Peer counts are fixed in advance and do not inherit a Q2 cluster size.
3. Q1 similarity is computed across the complete eligible statewide cohort.
4. Each facility is normalized using its own preforecast history before pooled
   model fitting. This gives pooled models a fair chance to learn shared
   dynamics without forcing one statewide staffing level.
5. Random peers are repeated for every target facility.
6. Old Week 8 outputs are preserved; all new outputs use week9_expanded_*.

This remains a retrospective April-May 2025 experiment because those outcomes
were already inspected in Week 8. It is not the future confirmatory test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import wilcoxon


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
DATA_DIR = ROOT / "dataset"
OUT_DIR = ROOT / 'week 9' / 'visualizations'
MANIFEST_FILE = OUT_DIR / "week9_cohort_manifest.csv"

TRAIN_FILES = [
    "pbj_data_florida_with_rating_q1_2024.csv",
    "pbj_data_florida_with_rating_q2_2024.csv",
    "pbj_data_florida_with_rating_q3_2024.csv",
    "pbj_data_florida_with_rating_q4_2024.csv",
    "pbj_data_florida_with_rating_q1_2025.csv",
]
TEST_FILE = "pbj_data_florida_with_rating_q2_2025.csv"

FACILITY_COL = "PROVNUM"
DATE_COL = "WorkDate"
TRAIN_START = pd.Timestamp("2024-01-01")
TRAIN_END = pd.Timestamp("2025-03-31")
SIMILARITY_START = pd.Timestamp("2025-01-01")
SIMILARITY_END = pd.Timestamp("2025-03-31")
TEST_START = pd.Timestamp("2025-04-01")
TEST_END = pd.Timestamp("2025-05-31")

RANDOM_SEED = 42
PORTFOLIO_SIZE = 64
N_CLUSTERS = 25
NEIGHBOR_K = (5, 10, 20)
RANDOM_PEER_K = 10
RANDOM_REPEATS = 10
DTW_WINDOW = 14
DTW_BATCH_SIZE = 16
COMPOSITE_WEIGHTS = {"dtw_z": 0.25, "corr_z": 0.10, "level_diff": 0.65}
INTERVAL_ALPHA = 0.10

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


@dataclass
class FacilitySeries:
    facility_id: str
    mean: float
    std: float
    train_raw: np.ndarray
    train_z: np.ndarray
    test_raw: np.ndarray
    train_imputed_days: int
    similarity_imputed_days: int


@dataclass
class BayesianRidge:
    x_mean: np.ndarray
    x_std: np.ndarray
    beta: np.ndarray
    beta_cov: np.ndarray
    sigma2: float

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        xs = (x - self.x_mean) / self.x_std
        xb = np.r_[1.0, xs]
        mean = float(xb @ self.beta)
        variance = float(self.sigma2 + xb @ self.beta_cov @ xb)
        return mean, max(variance, 1e-9)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio-size", type=int, default=PORTFOLIO_SIZE)
    parser.add_argument("--random-repeats", type=int, default=RANDOM_REPEATS)
    parser.add_argument("--dtw-batch-size", type=int, default=DTW_BATCH_SIZE)
    return parser.parse_args()


def load_pbj(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={FACILITY_COL: str}, low_memory=False)
    frame[DATE_COL] = pd.to_datetime(frame[DATE_COL].astype(str), format="%Y%m%d")
    census = pd.to_numeric(frame["MDScensus"], errors="coerce")
    cna_hours = pd.to_numeric(frame["Hrs_CNA"], errors="coerce")
    frame["cna_minutes_per_resident"] = np.where(census > 0, 60.0 * cna_hours / census, np.nan)
    return frame


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Missing {MANIFEST_FILE}. Run week9_1_build_cohort_manifest.py first."
        )
    manifest = pd.read_csv(MANIFEST_FILE, dtype={"facility_id": str})
    manifest = manifest.loc[manifest["eligible_primary_cna"] == 1].copy()
    eligible = set(manifest["facility_id"])

    train = pd.concat([load_pbj(DATA_DIR / name) for name in TRAIN_FILES], ignore_index=True)
    test = load_pbj(DATA_DIR / TEST_FILE)
    train = train.loc[
        train[FACILITY_COL].isin(eligible)
        & train[DATE_COL].between(TRAIN_START, TRAIN_END)
    ].copy()
    test = test.loc[
        test[FACILITY_COL].isin(eligible)
        & test[DATE_COL].between(TEST_START, TEST_END)
    ].copy()
    return train, test, manifest


def interpolate_training(values: pd.Series) -> tuple[np.ndarray, int]:
    missing = int(values.isna().sum())
    clean = values.interpolate(method="linear", limit_direction="both")
    if clean.isna().any():
        raise ValueError("Training series still contains missing values after interpolation.")
    return clean.to_numpy(dtype=float), missing


def build_aligned_series(
    train: pd.DataFrame,
    test: pd.DataFrame,
    facilities: list[str],
) -> tuple[dict[str, FacilitySeries], np.ndarray]:
    train_dates = pd.date_range(TRAIN_START, TRAIN_END, freq="D")
    similarity_dates = pd.date_range(SIMILARITY_START, SIMILARITY_END, freq="D")
    test_dates = pd.date_range(TEST_START, TEST_END, freq="D")
    series: dict[str, FacilitySeries] = {}
    similarity_rows = []

    train_groups = {fid: sub.set_index(DATE_COL) for fid, sub in train.groupby(FACILITY_COL)}
    test_groups = {fid: sub.set_index(DATE_COL) for fid, sub in test.groupby(FACILITY_COL)}

    for facility_id in facilities:
        train_values = train_groups[facility_id]["cna_minutes_per_resident"].reindex(train_dates)
        train_raw, train_missing = interpolate_training(train_values)
        mean = float(np.mean(train_raw))
        std = float(np.std(train_raw, ddof=0))
        if std < 1e-8:
            std = 1.0
        train_z = (train_raw - mean) / std

        similarity_values = train_groups[facility_id]["cna_minutes_per_resident"].reindex(similarity_dates)
        similarity_raw, similarity_missing = interpolate_training(similarity_values)
        similarity_rows.append(similarity_raw)

        test_values = test_groups.get(facility_id, pd.DataFrame()).get(
            "cna_minutes_per_resident", pd.Series(dtype=float)
        )
        test_raw = test_values.reindex(test_dates).to_numpy(dtype=float)
        series[facility_id] = FacilitySeries(
            facility_id=facility_id,
            mean=mean,
            std=std,
            train_raw=train_raw,
            train_z=train_z,
            test_raw=test_raw,
            train_imputed_days=train_missing,
            similarity_imputed_days=similarity_missing,
        )
    return series, np.vstack(similarity_rows)


def stable_key(facility_id: str) -> str:
    return hashlib.sha256(f"{RANDOM_SEED}:{facility_id}".encode()).hexdigest()


def select_preforecast_portfolio(
    facilities: list[str],
    similarity_raw: np.ndarray,
    manifest: pd.DataFrame,
    size: int,
) -> pd.DataFrame:
    means = similarity_raw.mean(axis=1)
    stds = similarity_raw.std(axis=1)
    table = pd.DataFrame(
        {
            "facility_id": facilities,
            "q1_mean_cna_minutes_per_resident": means,
            "q1_std_cna_minutes_per_resident": stds,
        }
    ).merge(
        manifest[
            ["facility_id", "facility_name", "city", "county", "overall_rating_pretest"]
        ],
        on="facility_id",
        how="left",
    )
    table["level_quartile"] = pd.qcut(
        table["q1_mean_cna_minutes_per_resident"], 4, labels=False, duplicates="drop"
    ).astype(int) + 1
    table["volatility_quartile"] = pd.qcut(
        table["q1_std_cna_minutes_per_resident"], 4, labels=False, duplicates="drop"
    ).astype(int) + 1
    rating = pd.to_numeric(table["overall_rating_pretest"], errors="coerce")
    table["rating_group"] = rating.fillna(0).round().astype(int)
    table["selection_hash"] = table["facility_id"].map(stable_key)
    table["stratum"] = (
        "R" + table["rating_group"].astype(str)
        + "_L" + table["level_quartile"].astype(str)
        + "_V" + table["volatility_quartile"].astype(str)
    )

    ordered_groups = {
        name: group.sort_values("selection_hash").reset_index(drop=True)
        for name, group in table.groupby("stratum", sort=True)
    }
    selected_ids: list[str] = []
    round_index = 0
    while len(selected_ids) < min(size, len(table)):
        added = False
        # Hash the stratum labels so truncating at the requested portfolio size
        # cannot systematically exclude the lexically last rating group.
        for name in sorted(ordered_groups, key=stable_key):
            group = ordered_groups[name]
            if round_index < len(group):
                selected_ids.append(str(group.iloc[round_index]["facility_id"]))
                added = True
                if len(selected_ids) == min(size, len(table)):
                    break
        if not added:
            break
        round_index += 1
    selected = table.loc[table["facility_id"].isin(selected_ids)].copy()
    rank = {facility_id: index + 1 for index, facility_id in enumerate(selected_ids)}
    selected["portfolio_order"] = selected["facility_id"].map(rank)
    selected["selection_uses_test_outcomes"] = 0
    return selected.sort_values("portfolio_order").reset_index(drop=True)


def zscore_rows(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=1, keepdims=True)
    std = values.std(axis=1, keepdims=True)
    std[std < 1e-8] = 1.0
    return (values - mean) / std


def vectorized_dtw_matrix(values_z: np.ndarray, window: int, batch_size: int) -> np.ndarray:
    """Compute all pairwise windowed DTW distances, vectorized by facility batch."""
    n, length = values_z.shape
    result = np.zeros((n, n), dtype=np.float64)
    inf = np.inf
    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        left = values_z[batch_start:batch_end]
        width = batch_end - batch_start
        inf_matrix = np.full((width, n), inf, dtype=np.float64)
        previous = [inf_matrix] * (length + 1)
        previous[0] = np.zeros((width, n), dtype=np.float64)
        for i in range(1, length + 1):
            current = [inf_matrix] * (length + 1)
            j_start = max(1, i - window)
            j_end = min(length, i + window)
            for j in range(j_start, j_end + 1):
                cost = np.abs(left[:, i - 1, None] - values_z[None, :, j - 1])
                current[j] = cost + np.minimum(
                    np.minimum(previous[j], current[j - 1]), previous[j - 1]
                )
            previous = current
        result[batch_start:batch_end] = previous[length]
        print(f"DTW rows complete: {batch_end}/{n}", flush=True)
    result = (result + result.T) / 2.0
    np.fill_diagonal(result, 0.0)
    return result


def normalize_distance(matrix: np.ndarray) -> np.ndarray:
    values = matrix[np.triu_indices_from(matrix, k=1)]
    low = float(np.min(values))
    high = float(np.max(values))
    if math.isclose(low, high):
        return np.zeros_like(matrix)
    result = (matrix - low) / (high - low)
    np.fill_diagonal(result, 0.0)
    return result


def build_similarity(
    facilities: list[str], similarity_raw: np.ndarray, batch_size: int
) -> tuple[np.ndarray, pd.DataFrame]:
    matrix_dir = OUT_DIR / "week9_similarity_matrices"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    order_path = matrix_dir / "facility_order.csv"
    composite_path = matrix_dir / "cna_q1_2025_composite.npy"
    cached_order = []
    if order_path.exists():
        cached_order = pd.read_csv(order_path, dtype={"facility_id": str})["facility_id"].tolist()
    if composite_path.exists() and cached_order == facilities:
        composite = np.load(composite_path)
        print("Using cached statewide Q1 similarity matrices.", flush=True)
    else:
        values_z = zscore_rows(similarity_raw)
        dtw = vectorized_dtw_matrix(values_z, DTW_WINDOW, batch_size)
        corr = 1.0 - np.corrcoef(values_z)
        corr = np.nan_to_num(corr, nan=1.0, posinf=1.0, neginf=1.0)
        corr = np.clip(corr, 0.0, 2.0)
        np.fill_diagonal(corr, 0.0)
        means = similarity_raw.mean(axis=1)
        level = np.abs(means[:, None] - means[None, :])

        composite = (
            COMPOSITE_WEIGHTS["dtw_z"] * normalize_distance(dtw)
            + COMPOSITE_WEIGHTS["corr_z"] * normalize_distance(corr)
            + COMPOSITE_WEIGHTS["level_diff"] * normalize_distance(level)
        )
        composite = (composite + composite.T) / 2.0
        np.fill_diagonal(composite, 0.0)
        np.save(matrix_dir / "cna_q1_2025_dtw_z.npy", dtw)
        np.save(matrix_dir / "cna_q1_2025_corr_z.npy", corr)
        np.save(matrix_dir / "cna_q1_2025_level_diff.npy", level)
        np.save(composite_path, composite)
        pd.DataFrame({"matrix_index": range(len(facilities)), "facility_id": facilities}).to_csv(
            order_path, index=False
        )

    hierarchy = linkage(squareform(composite, checks=False), method="complete")
    labels = fcluster(hierarchy, t=N_CLUSTERS, criterion="maxclust")
    assignments = pd.DataFrame({"facility_id": facilities, "cluster": labels})
    sizes = assignments.groupby("cluster").size().rename("cluster_size")
    assignments = assignments.merge(sizes, on="cluster", how="left")
    return composite, assignments


def make_features(history: list[float], day: pd.Timestamp, step: int) -> np.ndarray:
    arr = np.asarray(history, dtype=float)
    dow = int(day.dayofweek)
    return np.array(
        [
            arr[-1],
            arr[-2],
            arr[-7],
            arr[-14],
            float(np.mean(arr[-7:])),
            float(np.mean(arr[-14:])),
            float(np.std(arr[-7:], ddof=0)),
            float(dow >= 5),
            math.sin(2 * math.pi * dow / 7),
            math.cos(2 * math.pi * dow / 7),
            float(step),
        ],
        dtype=float,
    )


def supervised_arrays(values_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dates = pd.date_range(TRAIN_START, TRAIN_END, freq="D")
    rows = []
    targets = []
    for index in range(14, len(values_z)):
        rows.append(make_features(list(values_z[:index]), dates[index], index))
        targets.append(values_z[index])
    return np.vstack(rows), np.asarray(targets, dtype=float)


def fit_bayesian_ridge(
    members: list[str], arrays: dict[str, tuple[np.ndarray, np.ndarray]], ridge_lambda: float = 4.0
) -> BayesianRidge:
    x = np.vstack([arrays[member][0] for member in members])
    y = np.concatenate([arrays[member][1] for member in members])
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    xs = (x - x_mean) / x_std
    design = np.c_[np.ones(len(xs)), xs]
    penalty = np.eye(design.shape[1]) * ridge_lambda
    penalty[0, 0] = 0.0
    precision = design.T @ design + penalty
    beta = np.linalg.solve(precision, design.T @ y)
    residual = y - design @ beta
    dof = max(len(y) - design.shape[1], 1)
    sigma2 = float(residual @ residual / dof)
    beta_cov = sigma2 * np.linalg.pinv(precision)
    return BayesianRidge(x_mean, x_std, beta, beta_cov, max(sigma2, 1e-9))


def interval_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    score = upper - lower
    score += (2.0 / INTERVAL_ALPHA) * (lower - actual) * (actual < lower)
    score += (2.0 / INTERVAL_ALPHA) * (actual - upper) * (actual > upper)
    return float(np.mean(score))


def score_predictions(actual: np.ndarray, prediction: np.ndarray, variance: np.ndarray) -> dict:
    valid = np.isfinite(actual) & np.isfinite(prediction) & np.isfinite(variance)
    actual = actual[valid]
    prediction = prediction[valid]
    variance = variance[valid]
    z_value = 1.6448536269514722
    half_width = z_value * np.sqrt(np.maximum(variance, 1e-9))
    lower = np.maximum(0.0, prediction - half_width)
    upper = prediction + half_width
    error = actual - prediction
    return {
        "evaluation_days": len(actual),
        "mse": float(np.mean(error**2)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias_actual_minus_prediction": float(np.mean(error)),
        "coverage_90": float(np.mean((actual >= lower) & (actual <= upper))),
        "mean_interval_width_90": float(np.mean(upper - lower)),
        "mis_90": interval_score(actual, lower, upper),
    }


def forecast_bayesian_ridge(
    model: BayesianRidge, target: FacilitySeries
) -> tuple[np.ndarray, np.ndarray]:
    history = list(target.train_z)
    dates = pd.date_range(TEST_START, TEST_END, freq="D")
    predictions = []
    variances = []
    for offset, day in enumerate(dates):
        feature = make_features(history, day, len(target.train_z) + offset)
        pred_z, var_z = model.predict(feature)
        history.append(pred_z)
        predictions.append(max(0.0, pred_z * target.std + target.mean))
        variances.append(var_z * target.std**2)
    return np.asarray(predictions), np.asarray(variances)


def forecast_rolling_mean(target: FacilitySeries) -> tuple[np.ndarray, np.ndarray]:
    history = list(target.train_raw)
    one_step_residuals = []
    for index in range(7, len(target.train_raw)):
        one_step_residuals.append(target.train_raw[index] - np.mean(target.train_raw[index - 7:index]))
    variance = max(float(np.var(one_step_residuals, ddof=1)), 1e-9)
    predictions = []
    for _ in pd.date_range(TEST_START, TEST_END, freq="D"):
        prediction = max(0.0, float(np.mean(history[-7:])))
        predictions.append(prediction)
        history.append(prediction)
    return np.asarray(predictions), np.full(len(predictions), variance)


def evaluate_method(
    facility_id: str,
    method: str,
    model: BayesianRidge | None,
    target: FacilitySeries,
    repeat: int | None = None,
) -> tuple[dict, list[dict]]:
    if model is None:
        predictions, variances = forecast_rolling_mean(target)
    else:
        predictions, variances = forecast_bayesian_ridge(model, target)
    metrics = {
        "facility_id": facility_id,
        "method": method,
        "repeat": "" if repeat is None else repeat,
        **score_predictions(target.test_raw, predictions, variances),
    }
    daily = []
    for day, actual, prediction, variance in zip(
        pd.date_range(TEST_START, TEST_END, freq="D"),
        target.test_raw,
        predictions,
        variances,
    ):
        daily.append(
            {
                "facility_id": facility_id,
                "method": method,
                "repeat": "" if repeat is None else repeat,
                "date": day.strftime("%Y-%m-%d"),
                "actual": actual,
                "prediction": prediction,
                "prediction_variance": variance,
            }
        )
    return metrics, daily


def summarize_results(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    random_mask = metrics["method"] == f"Random peers k={RANDOM_PEER_K}"
    random_mean = (
        metrics.loc[random_mask]
        .groupby(["facility_id", "method"], as_index=False)
        .agg(
            evaluation_days=("evaluation_days", "max"),
            mse=("mse", "mean"),
            rmse=("rmse", "mean"),
            mae=("mae", "mean"),
            bias_actual_minus_prediction=("bias_actual_minus_prediction", "mean"),
            coverage_90=("coverage_90", "mean"),
            mean_interval_width_90=("mean_interval_width_90", "mean"),
            mis_90=("mis_90", "mean"),
        )
    )
    comparison = pd.concat(
        [metrics.loc[~random_mask].drop(columns="repeat"), random_mean], ignore_index=True
    )
    local = comparison.loc[comparison["method"] == "Facility-only Bayesian ridge", ["facility_id", "rmse", "mae", "mis_90"]].rename(
        columns={"rmse": "local_rmse", "mae": "local_mae", "mis_90": "local_mis_90"}
    )
    comparison = comparison.merge(local, on="facility_id", how="left")
    comparison["rmse_difference_vs_local"] = comparison["rmse"] - comparison["local_rmse"]
    comparison["mae_difference_vs_local"] = comparison["mae"] - comparison["local_mae"]
    comparison["mis_difference_vs_local"] = comparison["mis_90"] - comparison["local_mis_90"]

    rmse_winners = comparison.loc[comparison.groupby("facility_id")["rmse"].idxmin(), "method"].value_counts()
    mis_winners = comparison.loc[comparison.groupby("facility_id")["mis_90"].idxmin(), "method"].value_counts()
    summary = (
        comparison.groupby("method")
        .agg(
            facilities=("facility_id", "nunique"),
            mean_rmse=("rmse", "mean"),
            median_rmse=("rmse", "median"),
            mean_mae=("mae", "mean"),
            median_mae=("mae", "median"),
            mean_coverage_90=("coverage_90", "mean"),
            mean_interval_width_90=("mean_interval_width_90", "mean"),
            mean_mis_90=("mis_90", "mean"),
            median_mis_90=("mis_90", "median"),
            mean_rmse_difference_vs_local=("rmse_difference_vs_local", "mean"),
            median_rmse_difference_vs_local=("rmse_difference_vs_local", "median"),
            percent_facilities_beating_local_rmse=("rmse_difference_vs_local", lambda x: 100.0 * float(np.mean(x < 0))),
        )
        .reset_index()
    )
    summary["rmse_win_count"] = summary["method"].map(rmse_winners).fillna(0).astype(int)
    summary["mis_win_count"] = summary["method"].map(mis_winners).fillna(0).astype(int)
    summary = summary.sort_values(["mean_rmse", "mean_mis_90"]).reset_index(drop=True)
    return comparison, summary, random_mean


def paired_comparisons(comparison: pd.DataFrame) -> pd.DataFrame:
    pivot = comparison.pivot(index="facility_id", columns="method", values="rmse")
    local_name = "Facility-only Bayesian ridge"
    random_name = f"Random peers k={RANDOM_PEER_K}"
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    pairs = [(method, local_name) for method in sorted(name for name in pivot.columns if name != local_name)]
    pairs.extend(
        (method, random_name)
        for method in [
            "Same-cluster normalized Bayesian ridge",
            "Nearest neighbors k=5",
            "Nearest neighbors k=10",
            "Nearest neighbors k=20",
            "All-facility normalized Bayesian ridge",
        ]
    )
    for method, reference in pairs:
        paired = pivot[[reference, method]].dropna()
        difference = paired[method].to_numpy() - paired[reference].to_numpy()
        if len(difference) == 0:
            continue
        if np.allclose(difference, 0.0):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = wilcoxon(difference, zero_method="wilcox", alternative="two-sided")
        bootstrap = np.empty(2000, dtype=float)
        for index in range(len(bootstrap)):
            sample = rng.choice(difference, size=len(difference), replace=True)
            bootstrap[index] = np.mean(sample)
        rows.append(
            {
                "comparison": f"{method} minus {reference}",
                "method": method,
                "reference": reference,
                "facilities": len(difference),
                "mean_rmse_difference": float(np.mean(difference)),
                "median_rmse_difference": float(np.median(difference)),
                "bootstrap_95pct_low": float(np.quantile(bootstrap, 0.025)),
                "bootstrap_95pct_high": float(np.quantile(bootstrap, 0.975)),
                "wilcoxon_statistic": float(statistic),
                "wilcoxon_p_value_unadjusted": float(p_value),
                "percent_facilities_improved": 100.0 * float(np.mean(difference < 0)),
            }
        )
    result = pd.DataFrame(rows).sort_values("wilcoxon_p_value_unadjusted").reset_index(drop=True)
    if not result.empty:
        order = np.arange(1, len(result) + 1)
        adjusted_sorted = np.minimum(1.0, result["wilcoxon_p_value_unadjusted"].to_numpy() * (len(result) - order + 1))
        adjusted_sorted = np.maximum.accumulate(adjusted_sorted)
        result["wilcoxon_p_value_holm"] = adjusted_sorted
    return result


def main() -> None:
    args = parse_args()
    np.random.seed(RANDOM_SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train, test, manifest = load_data()
    facilities = sorted(manifest["facility_id"].astype(str).tolist())
    series, similarity_raw = build_aligned_series(train, test, facilities)
    portfolio = select_preforecast_portfolio(
        facilities, similarity_raw, manifest, args.portfolio_size
    )
    target_ids = portfolio["facility_id"].astype(str).tolist()

    composite, assignments = build_similarity(facilities, similarity_raw, args.dtw_batch_size)
    assignments = assignments.merge(
        pd.DataFrame(
            {
                "facility_id": facilities,
                "q1_mean_cna_minutes_per_resident": similarity_raw.mean(axis=1),
                "q1_std_cna_minutes_per_resident": similarity_raw.std(axis=1),
            }
        ),
        on="facility_id",
        how="left",
    )
    assignments.to_csv(OUT_DIR / "week9_expanded_q1_cluster_assignments.csv", index=False)

    index = {facility_id: idx for idx, facility_id in enumerate(facilities)}
    arrays = {facility_id: supervised_arrays(series[facility_id].train_z) for facility_id in facilities}
    all_model = fit_bayesian_ridge(facilities, arrays)
    cluster_members = assignments.groupby("cluster")["facility_id"].apply(list).to_dict()
    cluster_lookup = assignments.set_index("facility_id")["cluster"].to_dict()

    metrics_rows = []
    daily_rows = []
    peer_rows = []
    for target_number, facility_id in enumerate(target_ids, start=1):
        target = series[facility_id]
        target_index = index[facility_id]

        local_model = fit_bayesian_ridge([facility_id], arrays)
        methods: list[tuple[str, BayesianRidge | None, list[str], int | None]] = [
            ("Rolling 7-day mean", None, [], None),
            ("Facility-only Bayesian ridge", local_model, [], None),
            ("All-facility normalized Bayesian ridge", all_model, [f for f in facilities if f != facility_id], None),
        ]

        same_cluster = [
            member for member in cluster_members[cluster_lookup[facility_id]] if member != facility_id
        ]
        methods.append(
            (
                "Same-cluster normalized Bayesian ridge",
                fit_bayesian_ridge([facility_id] + same_cluster, arrays),
                same_cluster,
                None,
            )
        )

        distance_order = np.argsort(composite[target_index])
        nearest = [facilities[idx] for idx in distance_order if facilities[idx] != facility_id]
        for k in NEIGHBOR_K:
            peers = nearest[:k]
            methods.append(
                (
                    f"Nearest neighbors k={k}",
                    fit_bayesian_ridge([facility_id] + peers, arrays),
                    peers,
                    None,
                )
            )

        for method, model, peers, repeat in methods:
            metric, daily = evaluate_method(facility_id, method, model, target, repeat)
            metrics_rows.append(metric)
            daily_rows.extend(daily)
            for rank, peer in enumerate(peers, start=1):
                peer_rows.append(
                    {
                        "target_facility_id": facility_id,
                        "method": method,
                        "repeat": "",
                        "peer_rank": rank,
                        "peer_facility_id": peer,
                        "q1_composite_distance": composite[target_index, index[peer]],
                    }
                )

        candidates = [candidate for candidate in facilities if candidate != facility_id]
        for repeat in range(args.random_repeats):
            rng = np.random.default_rng(RANDOM_SEED + 1000 * target_number + repeat)
            peers = rng.choice(candidates, size=RANDOM_PEER_K, replace=False).astype(str).tolist()
            model = fit_bayesian_ridge([facility_id] + peers, arrays)
            method = f"Random peers k={RANDOM_PEER_K}"
            metric, daily = evaluate_method(facility_id, method, model, target, repeat)
            metrics_rows.append(metric)
            daily_rows.extend(daily)
            for rank, peer in enumerate(peers, start=1):
                peer_rows.append(
                    {
                        "target_facility_id": facility_id,
                        "method": method,
                        "repeat": repeat,
                        "peer_rank": rank,
                        "peer_facility_id": peer,
                        "q1_composite_distance": composite[target_index, index[peer]],
                    }
                )
        print(f"Forecast targets complete: {target_number}/{len(target_ids)}", flush=True)

    metrics = pd.DataFrame(metrics_rows)
    daily = pd.DataFrame(daily_rows)
    peers = pd.DataFrame(peer_rows)
    comparison, summary, random_mean = summarize_results(metrics)
    paired = paired_comparisons(comparison)

    quality = pd.DataFrame(
        [
            {
                "facility_id": facility_id,
                "train_imputed_days": series[facility_id].train_imputed_days,
                "similarity_imputed_days": series[facility_id].similarity_imputed_days,
                "test_observed_days": int(np.isfinite(series[facility_id].test_raw).sum()),
            }
            for facility_id in facilities
        ]
    )
    portfolio = portfolio.merge(quality, on="facility_id", how="left")

    portfolio.to_csv(OUT_DIR / "week9_expanded_portfolio.csv", index=False)
    metrics.to_csv(OUT_DIR / "week9_expanded_facility_metrics_with_random_repeats.csv", index=False)
    comparison.to_csv(OUT_DIR / "week9_expanded_facility_method_comparison.csv", index=False)
    summary.to_csv(OUT_DIR / "week9_expanded_model_summary.csv", index=False)
    paired.to_csv(OUT_DIR / "week9_expanded_paired_comparisons.csv", index=False)
    random_mean.to_csv(OUT_DIR / "week9_expanded_random_peer_facility_means.csv", index=False)
    peers.to_csv(OUT_DIR / "week9_expanded_peer_memberships.csv", index=False)
    daily.to_csv(OUT_DIR / "week9_expanded_daily_predictions.csv", index=False)

    run_config = {
        "status": "retrospective_not_confirmatory",
        "outcome": "CNA minutes per resident-day",
        "train_dates": [str(TRAIN_START.date()), str(TRAIN_END.date())],
        "similarity_dates": [str(SIMILARITY_START.date()), str(SIMILARITY_END.date())],
        "test_dates": [str(TEST_START.date()), str(TEST_END.date())],
        "eligible_facilities": len(facilities),
        "portfolio_size": len(target_ids),
        "portfolio_selection": "deterministic stratification by preforecast rating, Q1 level quartile, and Q1 volatility quartile",
        "n_clusters": N_CLUSTERS,
        "nearest_neighbor_k": list(NEIGHBOR_K),
        "random_peer_k": RANDOM_PEER_K,
        "random_repeats": args.random_repeats,
        "composite_weights": COMPOSITE_WEIGHTS,
        "facility_normalization": "each facility mean/std fitted on 2024-01-01 through 2025-03-31",
        "test_outcomes_used_for_portfolio_or_peer_selection": False,
        "random_seed": RANDOM_SEED,
    }
    with (OUT_DIR / "week9_expanded_run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(run_config, stream, indent=2)
        stream.write("\n")

    print("Week 9 expanded benchmark complete.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
