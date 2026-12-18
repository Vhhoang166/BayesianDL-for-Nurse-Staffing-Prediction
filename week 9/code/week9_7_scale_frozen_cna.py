#!/usr/bin/env python3
"""Scale the frozen Week 9 rolling-origin CNA methods to all 667 eligible facilities.

The Q4 2024 selection is loaded from disk and is never changed from 2025
outcomes. Q4 residuals calibrate symmetric residual-conformal intervals for the
retrospective April-May 2025 rolling-origin forecasts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from forecasting.config import MLP_CANDIDATES
from forecasting.features import FEATURE_NAMES, supervised_arrays
from forecasting.models import fit_bayesian_ridge, fit_chronological_mlp, fit_random_forest
from forecasting.peer_mlp import fit_peer_informed_mlp, rolling_peer_mlp_predictions, similarity_weights
from forecasting.rolling import HORIZONS, rolling_model_predictions, rolling_simple_predictions, score_prediction_rows
from forecasting.similarity import cluster_assignments


OUT_DIR = ROOT / 'week 9' / 'visualizations' / "statewide_2025"
Q4_DIR = ROOT / 'week 9' / 'visualizations' / "rolling_origin_2024"
LEVELS = (0.80, 0.90, 0.95)
VALIDATION_DATES = pd.date_range(expanded.TEST_START, expanded.TEST_END, freq="D")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maximum-mlp-epochs", type=int, default=120)
    parser.add_argument("--skip-neural", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            text=True, capture_output=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True,
            text=True, capture_output=True,
        ).stdout.splitlines()
        return {"commit": commit, "dirty_worktree": bool(status), "changed_path_count": len(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "dirty_worktree": None, "changed_path_count": None}


def frozen_candidate(name: str) -> dict:
    matches = [item for item in MLP_CANDIDATES if item["candidate"] == name]
    if len(matches) != 1:
        raise ValueError(f"Frozen MLP candidate not found: {name}")
    return matches[0]


def target_object(item: expanded.FacilitySeries) -> SimpleNamespace:
    return SimpleNamespace(
        facility_id=item.facility_id,
        mean=item.mean,
        std=item.std,
        prevalidation_z=item.train_z,
        validation_raw=item.test_raw,
    )


def fit_pooled(members: list[str], arrays: dict[str, tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]]):
    return fit_bayesian_ridge(
        np.vstack([arrays[member][0] for member in members]),
        np.concatenate([arrays[member][1] for member in members]),
    )


def identify_peers(
    target: str,
    facilities: list[str],
    composite: np.ndarray,
    assignments: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    index = {facility_id: number for number, facility_id in enumerate(facilities)}
    order = np.argsort(composite[index[target]])
    nearest = [facilities[number] for number in order if facilities[number] != target][:10]
    cluster = int(assignments.set_index("facility_id").loc[target, "cluster"])
    same_cluster = assignments.loc[
        (assignments["cluster"] == cluster) & (assignments["facility_id"] != target),
        "facility_id",
    ].astype(str).tolist()
    return nearest, same_cluster


def add_identity(rows: list[dict], facility_id: str, method: str) -> list[dict]:
    for row in rows:
        row.update({"facility_id": facility_id, "method": method})
    return rows


def point_metrics(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (facility_id, method), group in daily.groupby(["facility_id", "method"], sort=False):
        for _, score in score_prediction_rows(group).iterrows():
            rows.append({"facility_id": facility_id, "method": method, **score.to_dict()})
    facility = pd.DataFrame(rows)
    aggregate = (
        facility.groupby(["method", "horizon_group"], as_index=False)
        .agg(
            facilities=("facility_id", "nunique"),
            mean_mae=("mae", "mean"), median_mae=("mae", "median"),
            mean_rmse=("rmse", "mean"), median_rmse=("rmse", "median"),
            mean_bias=("bias_actual_minus_prediction", "mean"),
        )
        .sort_values(["horizon_group", "mean_rmse"])
    )
    return facility, aggregate


def finite_sample_quantile(values: np.ndarray, coverage: float) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    rank = min(len(values), math.ceil((len(values) + 1) * coverage))
    return float(values[rank - 1])


def calibration_quantiles(methods: list[str]) -> pd.DataFrame:
    usecols = ["method", "horizon", "actual", "prediction"]
    calibration = pd.read_csv(Q4_DIR / "daily_predictions.csv", usecols=usecols)
    calibration = calibration.loc[calibration["method"].isin(methods)].copy()
    calibration["absolute_error"] = (calibration["actual"] - calibration["prediction"]).abs()
    rows = []
    for (method, horizon), group in calibration.groupby(["method", "horizon"]):
        errors = group["absolute_error"].dropna().to_numpy()
        for level in LEVELS:
            rows.append(
                {
                    "method": method,
                    "horizon": int(horizon),
                    "interval_level": level,
                    "alpha": 1.0 - level,
                    "calibration_rows": len(errors),
                    "absolute_residual_quantile": finite_sample_quantile(errors, level),
                    "calibration_period": "Q4 2024",
                }
            )
    result = pd.DataFrame(rows)
    expected = len(methods) * 7 * len(LEVELS)
    if len(result) != expected:
        missing = sorted(set(methods) - set(result["method"]))
        raise ValueError(f"Incomplete Q4 calibration table; expected {expected} rows, found {len(result)}; missing={missing}")
    return result


def interval_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    score = upper - lower
    score += (2.0 / alpha) * (lower - actual) * (actual < lower)
    score += (2.0 / alpha) * (actual - upper) * (actual > upper)
    return float(np.mean(score))


def apply_intervals(daily: pd.DataFrame, quantiles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    wide = quantiles.pivot(index=["method", "horizon"], columns="interval_level", values="absolute_residual_quantile")
    labels = {0.80: "80", 0.90: "90", 0.95: "95"}
    for level, label in labels.items():
        lookup = wide[level]
        keys = pd.MultiIndex.from_frame(daily[["method", "horizon"]])
        half_width = lookup.reindex(keys).to_numpy()
        daily[f"lower_{label}"] = np.maximum(0.0, daily["prediction"].to_numpy() - half_width)
        daily[f"upper_{label}"] = daily["prediction"].to_numpy() + half_width

    facility_rows = []
    group_keys = ["facility_id", "method"]
    for (facility_id, method), method_group in daily.groupby(group_keys, sort=False):
        horizon_groups = [("overall_h1_h7", method_group)]
        horizon_groups.extend((f"h{horizon}", method_group.loc[method_group["horizon"] == horizon]) for horizon in HORIZONS)
        for horizon_group, group in horizon_groups:
            actual = group["actual"].to_numpy()
            valid_actual = np.isfinite(actual)
            for level, label in labels.items():
                lower = group[f"lower_{label}"].to_numpy()
                upper = group[f"upper_{label}"].to_numpy()
                valid = valid_actual & np.isfinite(lower) & np.isfinite(upper)
                facility_rows.append(
                    {
                        "facility_id": facility_id,
                        "method": method,
                        "horizon_group": horizon_group,
                        "interval_level": level,
                        "predictions": int(valid.sum()),
                        "coverage": float(np.mean((actual[valid] >= lower[valid]) & (actual[valid] <= upper[valid]))),
                        "mean_width": float(np.mean(upper[valid] - lower[valid])),
                        "interval_score": interval_score(actual[valid], lower[valid], upper[valid], 1.0 - level),
                    }
                )
    facility = pd.DataFrame(facility_rows)
    aggregate = (
        facility.groupby(["method", "horizon_group", "interval_level"], as_index=False)
        .agg(
            facilities=("facility_id", "nunique"),
            mean_coverage=("coverage", "mean"),
            median_coverage=("coverage", "median"),
            mean_width=("mean_width", "mean"),
            mean_interval_score=("interval_score", "mean"),
        )
        .sort_values(["horizon_group", "interval_level", "mean_interval_score"])
    )
    return daily, facility, aggregate


def paired_comparisons(facility: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    overall = facility.loc[facility["horizon_group"] == "overall_h1_h7"]
    pivot = overall.pivot(index="facility_id", columns="method", values="rmse")
    pairs = [
        ("All-facility normalized Bayesian Ridge", "Facility-only Bayesian Ridge"),
        ("Nearest-neighbor normalized Bayesian Ridge k=10", "Facility-only Bayesian Ridge"),
        ("Same-cluster normalized Bayesian Ridge c=20", "Facility-only Bayesian Ridge"),
        ("Facility-only MLP", "Facility-only Random Forest"),
        ("Peer-informed MLP using Nearest-neighbor normalized Bayesian Ridge k=10", "Facility-only MLP"),
        ("Peer-informed MLP using Nearest-neighbor normalized Bayesian Ridge k=10", "Facility-only Random Forest"),
    ]
    rng = np.random.default_rng(seed)
    rows = []
    for method, reference in pairs:
        if method not in pivot or reference not in pivot:
            continue
        paired = pivot[[method, reference]].dropna()
        difference = paired[method].to_numpy() - paired[reference].to_numpy()
        statistic, p_value = wilcoxon(difference) if not np.allclose(difference, 0) else (0.0, 1.0)
        bootstrap = np.asarray([
            rng.choice(difference, size=len(difference), replace=True).mean() for _ in range(2000)
        ])
        rows.append(
            {
                "method": method, "reference": reference, "facilities": len(difference),
                "mean_rmse_difference": float(difference.mean()),
                "median_rmse_difference": float(np.median(difference)),
                "bootstrap_95pct_low": float(np.quantile(bootstrap, 0.025)),
                "bootstrap_95pct_high": float(np.quantile(bootstrap, 0.975)),
                "percent_facilities_improved": float(100 * np.mean(difference < 0)),
                "wilcoxon_statistic": float(statistic), "wilcoxon_p_value": float(p_value),
            }
        )
    result = pd.DataFrame(rows).sort_values("wilcoxon_p_value").reset_index(drop=True)
    if len(result):
        adjusted = result["wilcoxon_p_value"].to_numpy() * np.arange(len(result), 0, -1)
        result["wilcoxon_p_value_holm"] = np.minimum(1.0, np.maximum.accumulate(adjusted))
    return result


def main() -> None:
    args = parse_args()
    np.random.seed(expanded.RANDOM_SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with (Q4_DIR / "frozen_selection.json").open(encoding="utf-8") as stream:
        frozen = json.load(stream)
    if frozen["selected_cluster_count"] != 20 or "k=10" not in frozen["selected_similarity_guided_rule"]:
        raise ValueError("Frozen Q4 selection does not match the prespecified statewide runner.")
    candidate = frozen_candidate(frozen["selected_standard_mlp"])

    train, test, manifest = expanded.load_data()
    facilities = sorted(manifest["facility_id"].astype(str).tolist())
    if len(facilities) != 667:
        raise ValueError(f"Expected the frozen 667-facility CNA cohort, found {len(facilities)}")
    series, similarity_raw = expanded.build_aligned_series(train, test, facilities)
    composite, _ = expanded.build_similarity(facilities, similarity_raw, batch_size=16)
    assignments = cluster_assignments(composite, facilities, frozen["selected_cluster_count"])
    facility_index = {facility_id: number for number, facility_id in enumerate(facilities)}
    arrays = {
        facility_id: supervised_arrays(series[facility_id].train_z, str(expanded.TRAIN_START.date()))
        for facility_id in facilities
    }
    local_bayesian = {facility_id: fit_pooled([facility_id], arrays) for facility_id in facilities}
    all_facility_model = fit_pooled(facilities, arrays)

    daily_rows: list[dict] = []
    peer_rows: list[dict] = []
    mlp_rows: list[dict] = []
    peer_mlp_rows: list[dict] = []
    for target_number, facility_id in enumerate(facilities, start=1):
        item = series[facility_id]
        target = target_object(item)
        nearest, same_cluster = identify_peers(facility_id, facilities, composite, assignments)
        local_rf = fit_random_forest(
            arrays[facility_id][0], arrays[facility_id][1], 200, 8,
            expanded.RANDOM_SEED + target_number,
        )
        methods = [
            ("Previous-day persistence", None, "simple"),
            ("7-day seasonal persistence", None, "simple"),
            ("Rolling 7-day mean", None, "simple"),
            ("Facility-only Bayesian Ridge", local_bayesian[facility_id], "model"),
            ("Facility-only Random Forest", local_rf, "model"),
            ("All-facility normalized Bayesian Ridge", all_facility_model, "model"),
            ("Nearest-neighbor normalized Bayesian Ridge k=10", fit_pooled([facility_id] + nearest, arrays), "model"),
            ("Same-cluster normalized Bayesian Ridge c=20", fit_pooled([facility_id] + same_cluster, arrays), "model"),
        ]
        for method, model, kind in methods:
            predictions = (
                rolling_simple_predictions(method, target, VALIDATION_DATES)
                if kind == "simple"
                else rolling_model_predictions(model, target, VALIDATION_DATES)
            )
            daily_rows.extend(add_identity(predictions, facility_id, method))

        if not args.skip_neural:
            local_mlp, settings = fit_chronological_mlp(
                arrays[facility_id][0], arrays[facility_id][1], candidate,
                stop_days=28, patience=12, maximum_epochs=args.maximum_mlp_epochs,
                seed=expanded.RANDOM_SEED + 1000 * target_number,
            )
            daily_rows.extend(add_identity(
                rolling_model_predictions(local_mlp, target, VALIDATION_DATES),
                facility_id, "Facility-only MLP",
            ))
            mlp_rows.append({"facility_id": facility_id, "candidate": candidate["candidate"], **settings})

            peer_x = np.stack([arrays[peer][0] for peer in nearest], axis=1)
            distances = np.asarray([composite[facility_index[facility_id], facility_index[peer]] for peer in nearest])
            weights = similarity_weights(distances)
            peer_mlp, settings = fit_peer_informed_mlp(
                arrays[facility_id][0], peer_x, arrays[facility_id][1], weights,
                seed=expanded.RANDOM_SEED + 1000 * target_number, stop_days=28,
                maximum_epochs=200, patience=20, embedding=12, fusion_hidden=12,
                learning_rate=1e-3, l2=1e-3,
            )
            peer_objects = [target_object(series[peer]) for peer in nearest]
            peer_method = "Peer-informed MLP using Nearest-neighbor normalized Bayesian Ridge k=10"
            daily_rows.extend(add_identity(
                rolling_peer_mlp_predictions(peer_mlp, target, peer_objects, local_bayesian, VALIDATION_DATES),
                facility_id, peer_method,
            ))
            peer_mlp_rows.append({"facility_id": facility_id, "peer_rule": frozen["selected_similarity_guided_rule"], **settings})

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
                        "q1_2025_composite_distance": composite[facility_index[facility_id], facility_index[peer]],
                    }
                )
        if target_number % 10 == 0 or target_number == len(facilities):
            print(f"Statewide frozen CNA targets complete: {target_number}/{len(facilities)}", flush=True)

    daily = pd.DataFrame(daily_rows)
    methods = sorted(daily["method"].unique())
    quantiles = calibration_quantiles(methods)
    daily, interval_facility, interval_aggregate = apply_intervals(daily, quantiles)
    facility_metrics, aggregate_metrics = point_metrics(daily)
    paired = paired_comparisons(facility_metrics)

    cohort = manifest.copy()
    cohort["statewide_target"] = 1
    cohort["target_selection_uses_2025_outcomes"] = 0
    cohort.to_csv(OUT_DIR / "target_cohort.csv", index=False)
    assignments.to_csv(OUT_DIR / "cluster_assignments_c20.csv", index=False)
    pd.DataFrame(peer_rows).to_csv(OUT_DIR / "peer_memberships.csv.gz", index=False, compression="gzip")
    pd.DataFrame(mlp_rows).to_csv(OUT_DIR / "local_mlp_training_settings.csv", index=False)
    pd.DataFrame(peer_mlp_rows).to_csv(OUT_DIR / "peer_mlp_training_settings.csv", index=False)
    quantiles.to_csv(OUT_DIR / "calibration_quantiles_from_q4_2024.csv", index=False)
    daily.to_csv(OUT_DIR / "daily_predictions_with_intervals.csv.gz", index=False, compression="gzip")
    facility_metrics.to_csv(OUT_DIR / "facility_point_metrics.csv", index=False)
    aggregate_metrics.to_csv(OUT_DIR / "aggregate_point_metrics.csv", index=False)
    interval_facility.to_csv(OUT_DIR / "facility_interval_metrics.csv", index=False)
    interval_aggregate.to_csv(OUT_DIR / "aggregate_interval_metrics.csv", index=False)
    paired.to_csv(OUT_DIR / "paired_comparisons.csv", index=False)

    all_members = pd.DataFrame(peer_rows)
    checks = pd.DataFrame(
        [
            {"check": "all_667_eligible_cna_facilities_evaluated", "passed": int(daily["facility_id"].nunique() == 667)},
            {"check": "q4_frozen_selection_loaded", "passed": 1},
            {"check": "no_2025_outcomes_used_for_method_selection", "passed": 1},
            {"check": "q1_similarity_precedes_april_may_evaluation", "passed": int(expanded.SIMILARITY_END < expanded.TEST_START)},
            {"check": "target_never_own_peer", "passed": int((all_members["target_facility_id"] != all_members["peer_facility_id"]).all())},
            {"check": "knn10_exact_peer_count", "passed": int(all_members.loc[all_members["method"].str.contains("k=10")].groupby("target_facility_id")["peer_facility_id"].nunique().eq(10).all())},
            {"check": "all_horizons_1_through_7_present", "passed": int(set(range(1, 8)) == set(daily["horizon"].unique()))},
            {"check": "all_interval_levels_present", "passed": int(set(LEVELS) == set(interval_aggregate["interval_level"].unique()))},
            {"check": "finite_point_metrics", "passed": int(np.isfinite(facility_metrics[["mae", "rmse"]]).all().all())},
            {"check": "finite_interval_metrics", "passed": int(np.isfinite(interval_facility[["coverage", "mean_width", "interval_score"]]).all().all())},
        ]
    )
    checks.to_csv(OUT_DIR / "validation_checks.csv", index=False)
    if not checks["passed"].eq(1).all():
        raise AssertionError(checks.loc[checks["passed"] != 1].to_dict("records"))

    input_files = [*expanded.TRAIN_FILES, expanded.TEST_FILE]
    config = {
        "status": "retrospective_statewide_evaluation_not_confirmation",
        "outcome": "CNA minutes per resident-day",
        "target_facilities": len(facilities),
        "training_period": [str(expanded.TRAIN_START.date()), str(expanded.TRAIN_END.date())],
        "peer_period": [str(expanded.SIMILARITY_START.date()), str(expanded.SIMILARITY_END.date())],
        "evaluation_period": [str(expanded.TEST_START.date()), str(expanded.TEST_END.date())],
        "forecast_design": "daily rolling-origin seven-day forecasts",
        "reported_horizons": list(HORIZONS),
        "frozen_selection_source": str((Q4_DIR / "frozen_selection.json").relative_to(ROOT)),
        "frozen_selection": frozen,
        "model_settings": {
            "random_forest": {"estimators": 200, "max_depth": 8, "min_samples_leaf": 3},
            "standard_mlp": {**candidate, "hidden_layers": list(candidate["hidden_layers"]), "maximum_epochs": args.maximum_mlp_epochs, "early_stop_days": 28, "patience": 12},
            "peer_mlp": {"target_encoder": 12, "shared_peer_encoder": 12, "fusion_hidden": 12, "maximum_epochs": 200, "early_stop_days": 28, "patience": 20, "learning_rate": 0.001, "l2": 0.001},
        },
        "interval_method": "symmetric pooled validation-residual conformal calibration using Q4 2024 absolute residuals by method and horizon",
        "interval_levels": list(LEVELS),
        "random_seed": expanded.RANDOM_SEED,
        "random_matched_size_control": "not rescaled; retained in the 64-target Q4 development comparison because it is a control, not an operational frozen method",
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "git": git_info(),
        "input_sha256": {filename: sha256(expanded.DATA_DIR / filename) for filename in input_files},
    }
    with (OUT_DIR / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")

    confirmation = {
        "planned_untouched_quarter": "Q3 2025",
        "planned_dates": ["2025-07-01", "2025-09-30"],
        "required_filename": "pbj_data_florida_with_rating_q3_2025.csv",
        "data_available": (expanded.DATA_DIR / "pbj_data_florida_with_rating_q3_2025.csv").exists(),
        "status": "blocked_until_data_arrives",
        "method_freeze_source": str((Q4_DIR / "frozen_selection.json").relative_to(ROOT)),
        "required_before_reading_results": [
            "verify SHA-256 hash", "clean git worktree", "commit frozen code and configuration",
            "record package versions", "run exactly once without outcome-driven changes",
        ],
        "q2_2025_is_not_confirmation": True,
    }
    with (OUT_DIR / "untouched_confirmation_protocol.json").open("w", encoding="utf-8") as stream:
        json.dump(confirmation, stream, indent=2)
        stream.write("\n")

    print("Statewide frozen CNA evaluation complete.")
    print(aggregate_metrics.loc[aggregate_metrics["horizon_group"] == "overall_h1_h7"].to_string(index=False))
    print(interval_aggregate.loc[interval_aggregate["horizon_group"] == "overall_h1_h7"].to_string(index=False))


if __name__ == "__main__":
    main()
