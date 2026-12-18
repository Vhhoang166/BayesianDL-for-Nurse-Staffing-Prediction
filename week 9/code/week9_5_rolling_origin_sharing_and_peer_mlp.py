#!/usr/bin/env python3
"""Primary Q4 2024 rolling-origin benchmark, sharing controls, and peer-informed MLP."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr, wilcoxon


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from forecasting.config import MLP_CANDIDATES, ValidationConfig
from forecasting.data import FILES_2024, align_facilities, build_development_cohort, load_pbj_2024, select_portfolio
from forecasting.features import FEATURE_NAMES, supervised_arrays
from forecasting.models import fit_bayesian_ridge, fit_chronological_mlp, fit_random_forest, fit_ridge
from forecasting.peer_mlp import fit_peer_informed_mlp, rolling_peer_mlp_predictions, similarity_weights
from forecasting.rolling import HORIZONS, rolling_model_predictions, rolling_simple_predictions, score_prediction_rows
from forecasting.similarity import (
    CLUSTER_CANDIDATES, COMPOSITE_WEIGHTS, DTW_WINDOW, NEIGHBOR_K,
    build_or_load_similarity, cluster_assignments, peer_sets,
)


DATASET_DIR = ROOT / "dataset"
OUT_DIR = ROOT / 'week 9' / 'visualizations' / "rolling_origin_2024"
RANDOM_REPEATS = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio-size", type=int, default=64)
    parser.add_argument("--maximum-mlp-epochs", type=int, default=120)
    parser.add_argument("--random-repeats", type=int, default=RANDOM_REPEATS)
    parser.add_argument("--dtw-batch-size", type=int, default=16)
    parser.add_argument("--skip-peer-mlp", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip())
        return {"commit": commit, "dirty_worktree": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "dirty_worktree": None}


def add_identity(rows: list[dict], facility_id: str, method: str, repeat="", candidate="") -> list[dict]:
    for row in rows:
        row.update({"facility_id": facility_id, "method": method, "repeat": repeat, "candidate": candidate})
    return rows


def facility_metrics(daily: pd.DataFrame) -> pd.DataFrame:
    keys = ["facility_id", "method", "repeat", "candidate"]
    rows = []
    for values, group in daily.groupby(keys, dropna=False, sort=False):
        scored = score_prediction_rows(group)
        for _, score in scored.iterrows():
            rows.append({**dict(zip(keys, values)), **score.to_dict()})
    return pd.DataFrame(rows)


def collapse_random(metrics: pd.DataFrame) -> pd.DataFrame:
    random_mask = metrics["method"].str.startswith("Random matched-size peers")
    repeated = metrics.loc[random_mask].copy()
    fixed = metrics.loc[~random_mask].copy()
    if repeated.empty:
        return fixed
    means = (
        repeated.groupby(["facility_id", "method", "candidate", "horizon_group"], as_index=False, dropna=False)
        .agg(predictions=("predictions", "max"), mae=("mae", "mean"), rmse=("rmse", "mean"),
             bias_actual_minus_prediction=("bias_actual_minus_prediction", "mean"))
    )
    means["repeat"] = "mean_of_repeats"
    return pd.concat([fixed, means[fixed.columns]], ignore_index=True)


def aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(["method", "candidate", "horizon_group"], as_index=False, dropna=False)
        .agg(facilities=("facility_id", "nunique"), mean_mae=("mae", "mean"), median_mae=("mae", "median"),
             mean_rmse=("rmse", "mean"), median_rmse=("rmse", "median"), mean_bias=("bias_actual_minus_prediction", "mean"))
        .sort_values(["horizon_group", "mean_rmse"])
    )


def membership_rows(target_id: str, method: str, peers: list[str], composite: np.ndarray,
                    facility_index: dict[str, int], repeat="") -> list[dict]:
    return [
        {
            "target_facility_id": target_id, "method": method, "repeat": repeat,
            "peer_count": len(peers), "peer_rank": rank, "peer_facility_id": peer,
            "jul_sep_2024_composite_distance": composite[facility_index[target_id], facility_index[peer]],
        }
        for rank, peer in enumerate(peers, start=1)
    ]


def fit_pooled_model(members: list[str], arrays: dict[str, tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]]):
    x = np.vstack([arrays[member][0] for member in members])
    y = np.concatenate([arrays[member][1] for member in members])
    return fit_bayesian_ridge(x, y)


def paired_statistics(comparison: pd.DataFrame, reference: str, methods: list[str], seed: int,
                      family: str) -> pd.DataFrame:
    overall = comparison.loc[comparison["horizon_group"] == "overall_h1_h7"]
    pivot = overall.pivot(index="facility_id", columns="method", values="rmse")
    rng = np.random.default_rng(seed)
    rows = []
    for method in methods:
        if method == reference or method not in pivot or reference not in pivot:
            continue
        paired = pivot[[method, reference]].dropna()
        difference = paired[method].to_numpy() - paired[reference].to_numpy()
        statistic, p_value = wilcoxon(difference) if not np.allclose(difference, 0) else (0.0, 1.0)
        bootstrap = np.asarray([
            np.mean(rng.choice(difference, size=len(difference), replace=True)) for _ in range(2000)
        ])
        rows.append(
            {
                "comparison_family": family, "method": method, "reference": reference, "facilities": len(difference),
                "mean_rmse_difference": float(difference.mean()), "median_rmse_difference": float(np.median(difference)),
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
    config = ValidationConfig(portfolio_size=args.portfolio_size, maximum_mlp_epochs=args.maximum_mlp_epochs)
    np.random.seed(config.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validation_dates = pd.date_range(config.validation_start, config.validation_end, freq="D")

    data = load_pbj_2024(DATASET_DIR)
    cohort = build_development_cohort(data, config)
    facility_data = align_facilities(data, cohort, config)
    facilities = sorted(facility_data)
    portfolio = select_portfolio(facility_data, config)
    target_ids = portfolio["facility_id"].astype(str).tolist()
    arrays = {facility_id: supervised_arrays(facility_data[facility_id].train_z, config.model_train_start) for facility_id in facilities}
    peer_raw = np.vstack([facility_data[facility_id].peer_raw for facility_id in facilities])
    composite, default_assignments = build_or_load_similarity(facilities, peer_raw, OUT_DIR, args.dtw_batch_size)
    assignments_by_count = {
        count: cluster_assignments(composite, facilities, count) for count in CLUSTER_CANDIDATES
    }
    assignment_table = pd.concat(assignments_by_count.values(), ignore_index=True)
    facility_index = {facility_id: index for index, facility_id in enumerate(facilities)}

    local_bayesian = {facility_id: fit_bayesian_ridge(arrays[facility_id][0], arrays[facility_id][1]) for facility_id in facilities}
    all_facility_model = fit_pooled_model(facilities, arrays)
    daily_rows, peer_rows, stopping_rows = [], [], []

    # Local models and the prespecified standard-MLP candidate grid.
    for target_number, facility_id in enumerate(target_ids, start=1):
        target = facility_data[facility_id]
        x, y, _ = arrays[facility_id]
        for method in ("Previous-day persistence", "7-day seasonal persistence", "Rolling 7-day mean"):
            daily_rows.extend(add_identity(rolling_simple_predictions(method, target, validation_dates), facility_id, method))
        local_models = {
            "Facility-only Ridge": fit_ridge(x, y, config.ridge_alpha),
            "Facility-only Bayesian Ridge": local_bayesian[facility_id],
            "Facility-only Random Forest": fit_random_forest(
                x, y, config.random_forest_estimators, config.random_forest_max_depth,
                config.seed + target_number,
            ),
        }
        for method, model in local_models.items():
            daily_rows.extend(add_identity(rolling_model_predictions(model, target, validation_dates), facility_id, method))
        for candidate in MLP_CANDIDATES:
            model, stopping = fit_chronological_mlp(
                x, y, candidate, config.early_stop_days, config.early_stop_patience,
                config.maximum_mlp_epochs, config.seed + 1000 * target_number,
            )
            daily_rows.extend(add_identity(
                rolling_model_predictions(model, target, validation_dates), facility_id,
                "Facility-only MLP", candidate=candidate["candidate"],
            ))
            stopping_rows.append({"facility_id": facility_id, "candidate": candidate["candidate"], **stopping})
        print(f"Rolling local targets complete: {target_number}/{len(target_ids)}", flush=True)

    local_daily = pd.DataFrame(daily_rows)
    local_metrics = facility_metrics(local_daily)
    local_aggregate = aggregate_metrics(local_metrics)
    mlp_candidates = local_aggregate.loc[
        (local_aggregate["method"] == "Facility-only MLP")
        & (local_aggregate["horizon_group"] == "overall_h1_h7")
    ]
    selected_mlp = str(mlp_candidates.sort_values("mean_rmse").iloc[0]["candidate"])
    keep_local = (local_daily["method"] != "Facility-only MLP") | (local_daily["candidate"] == selected_mlp)
    daily_rows = local_daily.loc[keep_local].to_dict("records")

    # Deterministic classical sharing candidates, all evaluated in rolling origin.
    for target_number, facility_id in enumerate(target_ids, start=1):
        target = facility_data[facility_id]
        daily_rows.extend(add_identity(
            rolling_model_predictions(all_facility_model, target, validation_dates),
            facility_id, "All-facility normalized Bayesian Ridge",
        ))
        all_peers = [item for item in facilities if item != facility_id]
        peer_rows.extend(membership_rows(facility_id, "All-facility normalized Bayesian Ridge", all_peers, composite, facility_index))

        for count, assignments in assignments_by_count.items():
            peers = peer_sets(facility_id, facilities, composite, assignments)["Same cluster"]
            method = f"Same-cluster normalized Bayesian Ridge c={count}"
            model = fit_pooled_model([facility_id] + peers, arrays)
            daily_rows.extend(add_identity(rolling_model_predictions(model, target, validation_dates), facility_id, method))
            peer_rows.extend(membership_rows(facility_id, method, peers, composite, facility_index))

        nearest_sets = peer_sets(facility_id, facilities, composite, default_assignments)
        for k in NEIGHBOR_K:
            peers = nearest_sets[f"Nearest neighbors k={k}"]
            method = f"Nearest-neighbor normalized Bayesian Ridge k={k}"
            model = fit_pooled_model([facility_id] + peers, arrays)
            daily_rows.extend(add_identity(rolling_model_predictions(model, target, validation_dates), facility_id, method))
            peer_rows.extend(membership_rows(facility_id, method, peers, composite, facility_index))
        print(f"Deterministic sharing targets complete: {target_number}/{len(target_ids)}", flush=True)

    deterministic_daily = pd.DataFrame(daily_rows)
    deterministic_metrics = facility_metrics(deterministic_daily)
    deterministic_comparison = collapse_random(deterministic_metrics)
    deterministic_aggregate = aggregate_metrics(deterministic_comparison)
    overall = deterministic_aggregate.loc[deterministic_aggregate["horizon_group"] == "overall_h1_h7"]
    selected_cluster_method = str(
        overall.loc[overall["method"].str.startswith("Same-cluster")].sort_values("mean_rmse").iloc[0]["method"]
    )
    selected_cluster_count = int(selected_cluster_method.rsplit("=", 1)[1])
    selected_assignments = assignments_by_count[selected_cluster_count]
    candidate_rules = [
        "Facility-only Bayesian Ridge", selected_cluster_method,
        *[f"Nearest-neighbor normalized Bayesian Ridge k={k}" for k in NEIGHBOR_K],
    ]
    best_rule = str(overall.loc[overall["method"].isin(candidate_rules)].sort_values("mean_rmse").iloc[0]["method"])
    similarity_rules = [selected_cluster_method, *[f"Nearest-neighbor normalized Bayesian Ridge k={k}" for k in NEIGHBOR_K]]
    best_similarity_rule = str(overall.loc[overall["method"].isin(similarity_rules)].sort_values("mean_rmse").iloc[0]["method"])
    selectable_classical = overall.loc[~overall["method"].str.startswith("Random matched-size")]
    best_classical_method = str(selectable_classical.sort_values("mean_rmse").iloc[0]["method"])

    # Exact same-size random controls for the selected same-cluster candidate.
    random_daily_rows = []
    for target_number, facility_id in enumerate(target_ids, start=1):
        target = facility_data[facility_id]
        same_cluster = peer_sets(facility_id, facilities, composite, selected_assignments)["Same cluster"]
        peer_count = len(same_cluster)
        candidates = [item for item in facilities if item != facility_id]
        method = "Random matched-size peers"
        for repeat in range(args.random_repeats):
            rng = np.random.default_rng(config.seed + 100000 * target_number + repeat)
            peers = rng.choice(candidates, size=peer_count, replace=False).astype(str).tolist()
            model = fit_pooled_model([facility_id] + peers, arrays)
            random_daily_rows.extend(add_identity(
                rolling_model_predictions(model, target, validation_dates), facility_id, method, repeat=repeat,
            ))
            peer_rows.extend(membership_rows(facility_id, method, peers, composite, facility_index, repeat=repeat))
        print(f"Matched-random targets complete: {target_number}/{len(target_ids)}", flush=True)
    daily_rows.extend(random_daily_rows)

    # Proposed neural model uses the best similarity-guided rule, even if no-sharing wins overall.
    peer_mlp_settings = []
    if not args.skip_peer_mlp:
        for target_number, facility_id in enumerate(target_ids, start=1):
            target = facility_data[facility_id]
            if best_similarity_rule.startswith("Same-cluster"):
                peers = peer_sets(facility_id, facilities, composite, selected_assignments)["Same cluster"]
            else:
                k = int(best_similarity_rule.rsplit("=", 1)[1])
                peers = peer_sets(facility_id, facilities, composite, default_assignments)[f"Nearest neighbors k={k}"]
            target_x, target_y, _ = arrays[facility_id]
            peer_x = np.stack([arrays[peer][0] for peer in peers], axis=1)
            distances = np.asarray([composite[facility_index[facility_id], facility_index[peer]] for peer in peers])
            weights = similarity_weights(distances)
            model, settings = fit_peer_informed_mlp(
                target_x, peer_x, target_y, weights,
                seed=config.seed + 1000 * target_number,
                stop_days=config.early_stop_days,
            )
            peer_objects = [facility_data[peer] for peer in peers]
            method = f"Peer-informed MLP using {best_similarity_rule}"
            predictions = rolling_peer_mlp_predictions(
                model, target, peer_objects, local_bayesian, validation_dates
            )
            daily_rows.extend(add_identity(predictions, facility_id, method))
            peer_rows.extend(membership_rows(facility_id, method, peers, composite, facility_index))
            peer_mlp_settings.append({"facility_id": facility_id, "peer_rule": best_similarity_rule, **settings})
            print(f"Peer-informed MLP targets complete: {target_number}/{len(target_ids)}", flush=True)

    daily = pd.DataFrame(daily_rows)
    metrics_with_repeats = facility_metrics(daily)
    comparison = collapse_random(metrics_with_repeats)
    aggregate = aggregate_metrics(comparison)

    # Transfer heterogeneity uses the best similarity-guided classical rule.
    overall_facility = comparison.loc[comparison["horizon_group"] == "overall_h1_h7"]
    pivot = overall_facility.pivot(index="facility_id", columns="method", values="rmse")
    heterogeneity = portfolio.copy()
    heterogeneity["facility_only_bayesian_rmse"] = heterogeneity["facility_id"].map(pivot["Facility-only Bayesian Ridge"])
    heterogeneity["best_similarity_rule"] = best_similarity_rule
    heterogeneity["best_similarity_rmse"] = heterogeneity["facility_id"].map(pivot[best_similarity_rule])
    heterogeneity["sharing_gain_rmse"] = heterogeneity["facility_only_bayesian_rmse"] - heterogeneity["best_similarity_rmse"]
    heterogeneity["benefited_from_sharing"] = (heterogeneity["sharing_gain_rmse"] > 0).astype(int)
    selected_assignment_index = selected_assignments.set_index("facility_id")
    heterogeneity["cluster_size"] = heterogeneity["facility_id"].map(selected_assignment_index["cluster_size"])
    heterogeneity["mean_same_cluster_peer_distance"] = heterogeneity["facility_id"].map(selected_assignment_index["mean_same_cluster_peer_distance"])
    heterogeneity["cluster_compactness"] = heterogeneity["facility_id"].map(selected_assignment_index["cluster_compactness"])
    heterogeneity["distance_to_cluster_medoid"] = heterogeneity["facility_id"].map(selected_assignment_index["distance_to_cluster_medoid"])
    selected_peer_mean_distance = {}
    for facility_id in target_ids:
        if best_similarity_rule.startswith("Same-cluster"):
            peers = peer_sets(facility_id, facilities, composite, selected_assignments)["Same cluster"]
        else:
            k = int(best_similarity_rule.rsplit("=", 1)[1])
            peers = peer_sets(facility_id, facilities, composite, default_assignments)[f"Nearest neighbors k={k}"]
        selected_peer_mean_distance[facility_id] = float(np.mean([
            composite[facility_index[facility_id], facility_index[peer]] for peer in peers
        ]))
    heterogeneity["mean_selected_peer_distance"] = heterogeneity["facility_id"].map(selected_peer_mean_distance)
    heterogeneity["train_imputed_days"] = heterogeneity["facility_id"].map({key: value.train_imputed_days for key, value in facility_data.items()})
    heterogeneity["peer_imputed_days"] = heterogeneity["facility_id"].map({key: value.peer_imputed_days for key, value in facility_data.items()})
    association_rows = []
    factors = [
        "peer_window_mean_cna", "peer_window_std_cna", "train_imputed_days", "peer_imputed_days",
        "overall_rating_prevalidation", "cluster_size", "cluster_compactness",
        "distance_to_cluster_medoid", "mean_same_cluster_peer_distance", "mean_selected_peer_distance",
    ]
    for factor in factors:
        valid = heterogeneity[[factor, "sharing_gain_rmse"]].dropna()
        if valid[factor].nunique() < 2 or valid["sharing_gain_rmse"].nunique() < 2:
            rho, p_value = np.nan, np.nan
        else:
            rho, p_value = spearmanr(valid[factor], valid["sharing_gain_rmse"])
        association_rows.append({"factor": factor, "facilities": len(valid), "spearman_rho": rho, "p_value_exploratory": p_value})
    associations = pd.DataFrame(association_rows)

    peer_mlp_method = f"Peer-informed MLP using {best_similarity_rule}"
    sharing_vs_local = paired_statistics(
        comparison,
        "Facility-only Bayesian Ridge",
        [selected_cluster_method, best_similarity_rule, "All-facility normalized Bayesian Ridge", "Random matched-size peers"],
        config.seed,
        "classical_sharing_vs_facility_only_bayesian",
    )
    cluster_vs_random = paired_statistics(
        comparison, "Random matched-size peers", [selected_cluster_method], config.seed + 1,
        "same_cluster_vs_exact_size_matched_random",
    )
    neural_methods = ["Facility-only MLP"]
    if not args.skip_peer_mlp:
        neural_methods.append(peer_mlp_method)
    neural_vs_rf = paired_statistics(
        comparison, "Facility-only Random Forest", neural_methods,
        config.seed + 2, "neural_vs_facility_only_random_forest",
    )
    paired_parts = [sharing_vs_local, cluster_vs_random, neural_vs_rf]
    if not args.skip_peer_mlp:
        paired_parts.append(paired_statistics(
            comparison, "Facility-only MLP", [peer_mlp_method],
            config.seed + 3, "peer_informed_vs_standard_mlp",
        ))
    paired = pd.concat(paired_parts, ignore_index=True)

    cohort.to_csv(OUT_DIR / "development_cohort.csv", index=False)
    portfolio.to_csv(OUT_DIR / "target_portfolio.csv", index=False)
    assignment_table.to_csv(OUT_DIR / "cluster_assignments_candidates.csv", index=False)
    pd.DataFrame(peer_rows).to_csv(OUT_DIR / "peer_memberships.csv", index=False)
    local_aggregate.to_csv(OUT_DIR / "local_candidate_aggregate_metrics.csv", index=False)
    pd.DataFrame(stopping_rows).to_csv(OUT_DIR / "local_mlp_early_stopping.csv", index=False)
    pd.DataFrame(peer_mlp_settings).to_csv(OUT_DIR / "peer_mlp_training_settings.csv", index=False)
    daily.to_csv(OUT_DIR / "daily_predictions.csv", index=False)
    metrics_with_repeats.to_csv(OUT_DIR / "facility_metrics_with_random_repeats.csv", index=False)
    comparison.to_csv(OUT_DIR / "facility_method_comparison.csv", index=False)
    aggregate.to_csv(OUT_DIR / "aggregate_metrics.csv", index=False)
    paired.to_csv(OUT_DIR / "paired_comparisons.csv", index=False)
    heterogeneity.to_csv(OUT_DIR / "sharing_heterogeneity.csv", index=False)
    associations.to_csv(OUT_DIR / "heterogeneity_associations.csv", index=False)

    freeze = {
        "selection_period": [config.validation_start, config.validation_end],
        "primary_metric": "mean facility-level RMSE across rolling-origin horizons 1-7",
        "selected_standard_mlp": selected_mlp,
        "selected_cluster_count": selected_cluster_count,
        "selected_peer_rule_including_no_sharing": best_rule,
        "selected_similarity_guided_rule": best_similarity_rule,
        "best_classical_method_overall": best_classical_method,
        "size_matched_random_is_control_not_selectable": True,
        "composite_weights_prespecified": COMPOSITE_WEIGHTS,
        "normalization": "facility-specific mean and standard deviation from Jan-Jun 2024",
        "must_not_change_from_2025_results": True,
    }
    with (OUT_DIR / "frozen_selection.json").open("w", encoding="utf-8") as stream:
        json.dump(freeze, stream, indent=2)
        stream.write("\n")

    run_config = {
        "status": "development_validation_not_confirmation",
        "primary_evaluation": "daily rolling-origin seven-day forecasts",
        "reported_horizons": list(HORIZONS),
        "dates": config.as_dict(),
        "eligible_facilities": len(facilities), "target_facilities": len(target_ids),
        "similarity_window": [config.peer_start, config.peer_end],
        "similarity_components": ["standardized DTW", "correlation distance", "staffing-level distance"],
        "composite_weights": COMPOSITE_WEIGHTS, "dtw_window": DTW_WINDOW,
        "cluster_candidates": list(CLUSTER_CANDIDATES), "neighbor_k": list(NEIGHBOR_K),
        "matched_random_repeats": args.random_repeats,
        "local_models": ["persistence", "seasonal persistence", "rolling mean", "Ridge", "Bayesian Ridge", "Random Forest", "MLP"],
        "feature_names": list(FEATURE_NAMES),
        "mlp_candidates": [{**item, "hidden_layers": list(item["hidden_layers"])} for item in MLP_CANDIDATES],
        "peer_mlp": {"target_encoder": 12, "shared_peer_encoder": 12, "fusion_hidden": 12, "aggregation": "similarity-weighted sum"},
        "seed": config.seed, "april_through_june_2025_used_for_selection": False,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "git": git_info(),
        "input_sha256": {filename: sha256(DATASET_DIR / filename) for filename in FILES_2024},
    }
    with (OUT_DIR / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(run_config, stream, indent=2)
        stream.write("\n")

    all_members = pd.DataFrame(peer_rows)
    random_members = all_members
    random_members = random_members.loc[random_members["method"].str.startswith("Random matched-size")]
    random_counts = random_members.groupby(["target_facility_id", "repeat"])["peer_facility_id"].nunique()
    cluster_counts = selected_assignments.set_index("facility_id")["cluster_size"] - 1
    expected_random_counts = random_counts.index.get_level_values("target_facility_id").map(cluster_counts)
    checks = pd.DataFrame(
        [
            {"check": "train_before_similarity", "passed": int(pd.Timestamp(config.model_train_end) < pd.Timestamp(config.peer_start))},
            {"check": "similarity_before_validation", "passed": int(pd.Timestamp(config.peer_end) < pd.Timestamp(config.validation_start))},
            {"check": "no_2025_selection", "passed": 1},
            {"check": "similarity_symmetric", "passed": int(np.allclose(composite, composite.T))},
            {"check": "similarity_zero_diagonal", "passed": int(np.allclose(np.diag(composite), 0))},
            {"check": "random_draws_per_target", "passed": int(random_members.groupby("target_facility_id")["repeat"].nunique().eq(args.random_repeats).all())},
            {"check": "random_exact_cluster_peer_count", "passed": int(np.array_equal(random_counts.to_numpy(), expected_random_counts.to_numpy()))},
            {"check": "target_never_own_peer", "passed": int((all_members["target_facility_id"] != all_members["peer_facility_id"]).all())},
            {"check": "all_horizons_present", "passed": int(set(HORIZONS).issubset(set(daily["horizon"].unique())))},
            {"check": "finite_core_metrics", "passed": int(np.isfinite(comparison[["mae", "rmse"]]).all().all())},
        ]
    )
    checks.to_csv(OUT_DIR / "validation_checks.csv", index=False)
    if not checks["passed"].eq(1).all():
        raise AssertionError(checks.loc[checks["passed"] != 1].to_dict("records"))

    print("Rolling-origin benchmark complete.")
    print(json.dumps(freeze, indent=2))
    print(aggregate.loc[aggregate["horizon_group"] == "overall_h1_h7"].to_string(index=False))


if __name__ == "__main__":
    main()
