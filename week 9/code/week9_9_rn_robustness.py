#!/usr/bin/env python3
"""Secondary statewide RN robustness analysis after the CNA pipeline passes."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import wilcoxon


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import week9_2_expanded_benchmark as expanded
from forecasting.features import FEATURE_NAMES, supervised_arrays
from forecasting.models import fit_bayesian_ridge, fit_random_forest
from forecasting.rolling import rolling_model_predictions, rolling_simple_predictions
from forecasting.similarity import (
    cluster_assignments, normalize_distance, vectorized_dtw_matrix, zscore_rows,
)
from week9_7_scale_frozen_cna import add_identity, point_metrics


OUT_DIR = ROOT / 'week 9' / 'visualizations' / "rn_robustness_2025"
MANIFEST = ROOT / 'week 9' / 'visualizations' / "week9_cohort_manifest.csv"
WEIGHTS = {"dtw_z": 0.10, "corr_z": 0.10, "level_diff": 0.80}
VALIDATION_DATES = pd.date_range(expanded.TEST_START, expanded.TEST_END, freq="D")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.splitlines()
        return {"commit": commit, "dirty_worktree": bool(status), "changed_path_count": len(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "dirty_worktree": None, "changed_path_count": None}


def load_pbj(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={expanded.FACILITY_COL: str}, low_memory=False)
    frame[expanded.DATE_COL] = pd.to_datetime(frame[expanded.DATE_COL].astype(str), format="%Y%m%d")
    census = pd.to_numeric(frame["MDScensus"], errors="coerce")
    rn_hours = pd.to_numeric(frame["Hrs_RN"], errors="coerce")
    frame["rn_minutes_per_resident_day"] = np.where(census > 0, 60.0 * rn_hours / census, np.nan)
    return frame


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(MANIFEST, dtype={"facility_id": str})
    manifest = manifest.loc[manifest["eligible_secondary_rn"] == 1].copy()
    eligible = set(manifest["facility_id"])
    train = pd.concat([load_pbj(expanded.DATA_DIR / name) for name in expanded.TRAIN_FILES], ignore_index=True)
    test = load_pbj(expanded.DATA_DIR / expanded.TEST_FILE)
    train = train.loc[
        train[expanded.FACILITY_COL].isin(eligible)
        & train[expanded.DATE_COL].between(expanded.TRAIN_START, expanded.TRAIN_END)
    ].copy()
    test = test.loc[
        test[expanded.FACILITY_COL].isin(eligible)
        & test[expanded.DATE_COL].between(expanded.TEST_START, expanded.TEST_END)
    ].copy()
    return train, test, manifest


def interpolate(values: pd.Series) -> tuple[np.ndarray, int]:
    missing = int(values.isna().sum())
    clean = values.interpolate(method="linear", limit_direction="both")
    if clean.isna().any():
        raise ValueError("RN series remains missing after interpolation.")
    return clean.to_numpy(float), missing


def build_series(
    train: pd.DataFrame, test: pd.DataFrame, facilities: list[str]
) -> tuple[dict[str, SimpleNamespace], np.ndarray]:
    train_dates = pd.date_range(expanded.TRAIN_START, expanded.TRAIN_END, freq="D")
    peer_dates = pd.date_range(expanded.SIMILARITY_START, expanded.SIMILARITY_END, freq="D")
    test_dates = pd.date_range(expanded.TEST_START, expanded.TEST_END, freq="D")
    train_groups = {key: value.set_index(expanded.DATE_COL) for key, value in train.groupby(expanded.FACILITY_COL)}
    test_groups = {key: value.set_index(expanded.DATE_COL) for key, value in test.groupby(expanded.FACILITY_COL)}
    result, similarity = {}, []
    for facility_id in facilities:
        train_raw, train_missing = interpolate(train_groups[facility_id]["rn_minutes_per_resident_day"].reindex(train_dates))
        peer_raw, peer_missing = interpolate(train_groups[facility_id]["rn_minutes_per_resident_day"].reindex(peer_dates))
        test_raw = test_groups[facility_id]["rn_minutes_per_resident_day"].reindex(test_dates).to_numpy(float)
        mean = float(train_raw.mean())
        std = float(train_raw.std(ddof=0))
        if std < 1e-8:
            std = 1.0
        result[facility_id] = SimpleNamespace(
            facility_id=facility_id, mean=mean, std=std,
            train_z=(train_raw - mean) / std,
            prevalidation_z=(train_raw - mean) / std,
            validation_raw=test_raw,
            train_imputed_days=train_missing, peer_imputed_days=peer_missing,
        )
        similarity.append(peer_raw)
    return result, np.vstack(similarity)


def build_similarity(facilities: list[str], peer_raw: np.ndarray) -> np.ndarray:
    matrix_dir = OUT_DIR / "similarity_matrices"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    composite_path = matrix_dir / "rn_q1_2025_composite.npy"
    order_path = matrix_dir / "facility_order.csv"
    cached_order = []
    if order_path.exists():
        cached_order = pd.read_csv(order_path, dtype={"facility_id": str})["facility_id"].tolist()
    if composite_path.exists() and cached_order == facilities:
        return np.load(composite_path)

    values_z = zscore_rows(peer_raw)
    dtw = vectorized_dtw_matrix(values_z, window=14, batch_size=16)
    corr = 1.0 - np.corrcoef(values_z)
    corr = np.nan_to_num(corr, nan=1.0, posinf=1.0, neginf=1.0)
    corr = np.clip(corr, 0.0, 2.0)
    np.fill_diagonal(corr, 0.0)
    means = peer_raw.mean(axis=1)
    level = np.abs(means[:, None] - means[None, :])
    composite = (
        WEIGHTS["dtw_z"] * normalize_distance(dtw)
        + WEIGHTS["corr_z"] * normalize_distance(corr)
        + WEIGHTS["level_diff"] * normalize_distance(level)
    )
    composite = (composite + composite.T) / 2.0
    np.fill_diagonal(composite, 0.0)
    np.save(matrix_dir / "rn_q1_2025_dtw_z.npy", dtw)
    np.save(matrix_dir / "rn_q1_2025_corr_z.npy", corr)
    np.save(matrix_dir / "rn_q1_2025_level_diff.npy", level)
    np.save(composite_path, composite)
    pd.DataFrame({"matrix_index": range(len(facilities)), "facility_id": facilities}).to_csv(order_path, index=False)
    return composite


def fit_pooled(members: list[str], arrays: dict[str, tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]]):
    return fit_bayesian_ridge(
        np.vstack([arrays[member][0] for member in members]),
        np.concatenate([arrays[member][1] for member in members]),
    )


def paired_comparisons(facility: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    overall = facility.loc[facility["horizon_group"] == "overall_h1_h7"]
    pivot = overall.pivot(index="facility_id", columns="method", values="rmse")
    reference = "Facility-only Bayesian Ridge"
    methods = [
        "Nearest-neighbor normalized Bayesian Ridge k=10",
        "Same-cluster normalized Bayesian Ridge c=20",
        "All-facility normalized Bayesian Ridge",
        "Facility-only Random Forest",
    ]
    rng = np.random.default_rng(seed)
    rows = []
    for method in methods:
        paired = pivot[[method, reference]].dropna()
        difference = paired[method].to_numpy() - paired[reference].to_numpy()
        statistic, p_value = wilcoxon(difference)
        bootstrap = np.asarray([
            rng.choice(difference, size=len(difference), replace=True).mean() for _ in range(2000)
        ])
        rows.append(
            {
                "method": method, "reference": reference, "facilities": len(difference),
                "mean_rmse_difference": difference.mean(),
                "median_rmse_difference": np.median(difference),
                "bootstrap_95pct_low": np.quantile(bootstrap, 0.025),
                "bootstrap_95pct_high": np.quantile(bootstrap, 0.975),
                "percent_facilities_improved": 100 * np.mean(difference < 0),
                "wilcoxon_statistic": statistic, "wilcoxon_p_value": p_value,
            }
        )
    result = pd.DataFrame(rows).sort_values("wilcoxon_p_value").reset_index(drop=True)
    adjusted = result["wilcoxon_p_value"].to_numpy() * np.arange(len(result), 0, -1)
    result["wilcoxon_p_value_holm"] = np.minimum(1.0, np.maximum.accumulate(adjusted))
    return result


def main() -> None:
    cna_checks = ROOT / 'week 9' / 'visualizations' / "statewide_2025" / "validation_checks.csv"
    if not cna_checks.exists() or not pd.read_csv(cna_checks)["passed"].eq(1).all():
        raise RuntimeError("RN robustness is gated until every statewide CNA validation check passes.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, test, manifest = load_data()
    facilities = sorted(manifest["facility_id"].astype(str).tolist())
    if len(facilities) != 674:
        raise ValueError(f"Expected 674 eligible RN facilities, found {len(facilities)}")
    series, peer_raw = build_series(train, test, facilities)
    composite = build_similarity(facilities, peer_raw)
    assignments = cluster_assignments(composite, facilities, 20)
    arrays = {
        facility_id: supervised_arrays(series[facility_id].train_z, str(expanded.TRAIN_START.date()))
        for facility_id in facilities
    }
    all_model = fit_pooled(facilities, arrays)
    index = {facility_id: number for number, facility_id in enumerate(facilities)}
    cluster_lookup = assignments.set_index("facility_id")["cluster"]
    daily_rows, peer_rows = [], []
    for target_number, facility_id in enumerate(facilities, start=1):
        target = series[facility_id]
        order = np.argsort(composite[index[facility_id]])
        nearest = [facilities[number] for number in order if facilities[number] != facility_id][:10]
        cluster = int(cluster_lookup.loc[facility_id])
        same_cluster = assignments.loc[
            (assignments["cluster"] == cluster) & (assignments["facility_id"] != facility_id),
            "facility_id",
        ].astype(str).tolist()
        methods = [
            ("Rolling 7-day mean", None, "simple"),
            ("Facility-only Bayesian Ridge", fit_pooled([facility_id], arrays), "model"),
            ("Facility-only Random Forest", fit_random_forest(arrays[facility_id][0], arrays[facility_id][1], 200, 8, 42 + target_number, n_jobs=-1), "model"),
            ("All-facility normalized Bayesian Ridge", all_model, "model"),
            ("Nearest-neighbor normalized Bayesian Ridge k=10", fit_pooled([facility_id] + nearest, arrays), "model"),
            ("Same-cluster normalized Bayesian Ridge c=20", fit_pooled([facility_id] + same_cluster, arrays), "model"),
        ]
        for method, model, kind in methods:
            predictions = rolling_simple_predictions(method, target, VALIDATION_DATES) if kind == "simple" else rolling_model_predictions(model, target, VALIDATION_DATES)
            daily_rows.extend(add_identity(predictions, facility_id, method))
        for method, peers in [
            ("Nearest-neighbor normalized Bayesian Ridge k=10", nearest),
            ("Same-cluster normalized Bayesian Ridge c=20", same_cluster),
        ]:
            for rank, peer in enumerate(peers, start=1):
                peer_rows.append(
                    {
                        "target_facility_id": facility_id, "method": method,
                        "peer_count": len(peers), "peer_rank": rank,
                        "peer_facility_id": peer,
                        "q1_2025_composite_distance": composite[index[facility_id], index[peer]],
                    }
                )
        if target_number % 20 == 0 or target_number == len(facilities):
            print(f"Statewide RN targets complete: {target_number}/{len(facilities)}", flush=True)

    daily = pd.DataFrame(daily_rows)
    facility, aggregate = point_metrics(daily)
    paired = paired_comparisons(facility)
    cohort = manifest.copy()
    cohort["statewide_target"] = 1
    cohort.to_csv(OUT_DIR / "target_cohort.csv", index=False)
    assignments.to_csv(OUT_DIR / "cluster_assignments_c20.csv", index=False)
    pd.DataFrame(peer_rows).to_csv(OUT_DIR / "peer_memberships.csv.gz", index=False, compression="gzip")
    daily.to_csv(OUT_DIR / "daily_predictions.csv.gz", index=False, compression="gzip")
    facility.to_csv(OUT_DIR / "facility_point_metrics.csv", index=False)
    aggregate.to_csv(OUT_DIR / "aggregate_point_metrics.csv", index=False)
    paired.to_csv(OUT_DIR / "paired_comparisons.csv", index=False)

    checks = pd.DataFrame(
        [
            {"check": "cna_pipeline_passed_before_rn", "passed": 1},
            {"check": "all_674_eligible_rn_facilities_evaluated", "passed": int(daily["facility_id"].nunique() == 674)},
            {"check": "q1_similarity_precedes_evaluation", "passed": int(expanded.SIMILARITY_END < expanded.TEST_START)},
            {"check": "all_horizons_1_through_7_present", "passed": int(set(range(1, 8)) == set(daily["horizon"].unique()))},
            {"check": "finite_point_metrics", "passed": int(np.isfinite(facility[["mae", "rmse"]]).all().all())},
        ]
    )
    checks.to_csv(OUT_DIR / "validation_checks.csv", index=False)
    if not checks["passed"].eq(1).all():
        raise AssertionError(checks.loc[checks["passed"] != 1].to_dict("records"))

    config = {
        "status": "secondary_retrospective_robustness_not_confirmation",
        "outcome": "RN minutes per resident-day",
        "target_facilities": len(facilities),
        "training_period": [str(expanded.TRAIN_START.date()), str(expanded.TRAIN_END.date())],
        "peer_period": [str(expanded.SIMILARITY_START.date()), str(expanded.SIMILARITY_END.date())],
        "evaluation_period": [str(expanded.TEST_START.date()), str(expanded.TEST_END.date())],
        "forecast_design": "daily rolling-origin seven-day forecasts",
        "transferred_cna_settings_without_rn_tuning": {"cluster_count": 20, "neighbor_k": 10},
        "rn_similarity_weights_prespecified_in_week9_config": WEIGHTS,
        "model_settings": {
            "bayesian_ridge": "scikit-learn defaults after feature standardization",
            "random_forest": {"estimators": 200, "max_depth": 8, "min_samples_leaf": 3, "parallel_fit_jobs": -1, "prediction_jobs": 1},
        },
        "random_seed": 42,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "git": git_info(),
        "input_sha256": {filename: sha256(expanded.DATA_DIR / filename) for filename in [*expanded.TRAIN_FILES, expanded.TEST_FILE]},
    }
    with (OUT_DIR / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    print("Statewide RN robustness analysis complete.")
    print(aggregate.loc[aggregate["horizon_group"] == "overall_h1_h7"].to_string(index=False))


if __name__ == "__main__":
    main()
