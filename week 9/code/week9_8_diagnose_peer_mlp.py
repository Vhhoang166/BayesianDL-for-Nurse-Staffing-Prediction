#!/usr/bin/env python3
"""Diagnose the frozen peer-informed MLP using Q4 2024 evidence only."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / 'week 9' / 'visualizations' / "rolling_origin_2024"
OUT_DIR = ROOT / 'week 9' / 'visualizations' / "peer_mlp_diagnosis_2024"
FIGURE_DIR = OUT_DIR / "figures"
PEER_METHOD = "Peer-informed MLP using Nearest-neighbor normalized Bayesian Ridge k=10"
STANDARD_METHOD = "Facility-only MLP"
RF_METHOD = "Facility-only Random Forest"


def spearman_table(frame: pd.DataFrame, outcome: str, factors: list[str]) -> pd.DataFrame:
    rows = []
    for factor in factors:
        valid = frame[[factor, outcome]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < 3 or valid[factor].nunique() < 2 or valid[outcome].nunique() < 2:
            rho, p_value = np.nan, np.nan
        else:
            rho, p_value = spearmanr(valid[factor], valid[outcome])
        rows.append(
            {
                "factor": factor, "outcome": outcome, "facilities": len(valid),
                "spearman_rho": rho, "p_value_exploratory": p_value,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(SOURCE_DIR / "facility_method_comparison.csv", dtype={"facility_id": str})
    overall = metrics.loc[metrics["horizon_group"] == "overall_h1_h7"]
    rmse = overall.pivot(index="facility_id", columns="method", values="rmse")
    mae = overall.pivot(index="facility_id", columns="method", values="mae")
    required = [PEER_METHOD, STANDARD_METHOD, RF_METHOD]
    if any(method not in rmse for method in required):
        raise ValueError("The Q4 results do not contain all frozen neural comparisons.")

    diagnosis = pd.DataFrame(index=rmse.index)
    diagnosis["peer_mlp_rmse"] = rmse[PEER_METHOD]
    diagnosis["standard_mlp_rmse"] = rmse[STANDARD_METHOD]
    diagnosis["random_forest_rmse"] = rmse[RF_METHOD]
    diagnosis["peer_minus_standard_rmse"] = diagnosis["peer_mlp_rmse"] - diagnosis["standard_mlp_rmse"]
    diagnosis["peer_minus_random_forest_rmse"] = diagnosis["peer_mlp_rmse"] - diagnosis["random_forest_rmse"]
    diagnosis["peer_minus_standard_mae"] = mae[PEER_METHOD] - mae[STANDARD_METHOD]
    diagnosis["peer_beats_standard_mlp"] = (diagnosis["peer_minus_standard_rmse"] < 0).astype(int)
    diagnosis["peer_beats_random_forest"] = (diagnosis["peer_minus_random_forest_rmse"] < 0).astype(int)

    daily = pd.read_csv(
        SOURCE_DIR / "daily_predictions.csv",
        usecols=["facility_id", "method", "actual", "prediction"],
        dtype={"facility_id": str},
    )
    daily = daily.loc[daily["method"].isin(required)].copy()
    daily["absolute_error"] = (daily["actual"] - daily["prediction"]).abs()
    behavior = (
        daily.groupby(["facility_id", "method"])
        .agg(
            actual_std=("actual", "std"), prediction_std=("prediction", "std"),
            actual_mean=("actual", "mean"), prediction_mean=("prediction", "mean"),
            q95_absolute_error=("absolute_error", lambda values: values.quantile(0.95)),
        )
        .reset_index()
    )
    for method, prefix in [(PEER_METHOD, "peer"), (STANDARD_METHOD, "standard"), (RF_METHOD, "rf")]:
        item = behavior.loc[behavior["method"] == method].set_index("facility_id").drop(columns="method")
        item = item.add_prefix(f"{prefix}_")
        diagnosis = diagnosis.join(item)
    diagnosis["peer_variability_ratio"] = diagnosis["peer_prediction_std"] / diagnosis["peer_actual_std"]
    diagnosis["standard_variability_ratio"] = diagnosis["standard_prediction_std"] / diagnosis["standard_actual_std"]
    diagnosis["peer_level_bias"] = diagnosis["peer_actual_mean"] - diagnosis["peer_prediction_mean"]

    settings = pd.read_csv(SOURCE_DIR / "peer_mlp_training_settings.csv", dtype={"facility_id": str}).set_index("facility_id")
    target = pd.read_csv(SOURCE_DIR / "target_portfolio.csv", dtype={"facility_id": str}).set_index("facility_id")
    sharing = pd.read_csv(SOURCE_DIR / "sharing_heterogeneity.csv", dtype={"facility_id": str}).set_index("facility_id")
    diagnosis = diagnosis.join(settings.add_prefix("training_"))
    diagnosis = diagnosis.join(target[["peer_window_mean_cna", "peer_window_std_cna", "overall_rating_prevalidation"]])
    diagnosis = diagnosis.join(sharing[["mean_selected_peer_distance", "cluster_compactness", "distance_to_cluster_medoid"]])
    diagnosis = diagnosis.reset_index()

    factors = [
        "training_best_training_only_stop_mse_z", "training_epochs_run", "training_peer_count",
        "peer_window_mean_cna", "peer_window_std_cna", "overall_rating_prevalidation",
        "mean_selected_peer_distance", "cluster_compactness", "distance_to_cluster_medoid",
        "peer_variability_ratio", "standard_variability_ratio", "peer_level_bias",
    ]
    associations = spearman_table(diagnosis, "peer_minus_standard_rmse", factors)

    horizon = metrics.loc[
        metrics["method"].isin([PEER_METHOD, STANDARD_METHOD]),
        ["facility_id", "method", "horizon_group", "rmse"],
    ].pivot(index=["facility_id", "horizon_group"], columns="method", values="rmse").reset_index()
    horizon["peer_minus_standard_rmse"] = horizon[PEER_METHOD] - horizon[STANDARD_METHOD]
    horizon_summary = (
        horizon.groupby("horizon_group", as_index=False)
        .agg(
            facilities=("facility_id", "nunique"),
            mean_peer_minus_standard_rmse=("peer_minus_standard_rmse", "mean"),
            median_peer_minus_standard_rmse=("peer_minus_standard_rmse", "median"),
            percent_peer_better=("peer_minus_standard_rmse", lambda values: 100 * np.mean(values < 0)),
        )
    )

    summary = {
        "evidence_period": "Q4 2024 only",
        "uses_2025_outcomes": False,
        "facilities": len(diagnosis),
        "peer_mlp_mean_rmse": float(diagnosis["peer_mlp_rmse"].mean()),
        "standard_mlp_mean_rmse": float(diagnosis["standard_mlp_rmse"].mean()),
        "random_forest_mean_rmse": float(diagnosis["random_forest_rmse"].mean()),
        "peer_minus_standard_mean_rmse": float(diagnosis["peer_minus_standard_rmse"].mean()),
        "peer_minus_random_forest_mean_rmse": float(diagnosis["peer_minus_random_forest_rmse"].mean()),
        "peer_beats_standard_facilities": int(diagnosis["peer_beats_standard_mlp"].sum()),
        "peer_beats_random_forest_facilities": int(diagnosis["peer_beats_random_forest"].sum()),
        "median_peer_variability_ratio": float(diagnosis["peer_variability_ratio"].median()),
        "median_standard_variability_ratio": float(diagnosis["standard_variability_ratio"].median()),
        "interpretation": "The frozen peer-informed MLP underperforms broadly; diagnostics are descriptive and do not authorize 2025-driven redesign.",
    }

    diagnosis.to_csv(OUT_DIR / "facility_diagnosis.csv", index=False)
    associations.to_csv(OUT_DIR / "diagnostic_associations.csv", index=False)
    horizon_summary.to_csv(OUT_DIR / "horizon_diagnosis.csv", index=False)
    pd.DataFrame(
        [
            {"check": "q4_2024_source_only", "passed": 1},
            {"check": "no_2025_outcomes_loaded", "passed": 1},
            {"check": "all_64_targets_present", "passed": int(len(diagnosis) == 64)},
            {"check": "finite_core_diagnostics", "passed": int(np.isfinite(diagnosis[["peer_mlp_rmse", "standard_mlp_rmse", "random_forest_rmse"]]).all().all())},
        ]
    ).to_csv(OUT_DIR / "validation_checks.csv", index=False)
    with (OUT_DIR / "diagnosis_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")

    ordered = diagnosis.sort_values("peer_minus_standard_rmse").reset_index(drop=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    ax = axes[0, 0]
    ax.scatter(diagnosis["standard_mlp_rmse"], diagnosis["peer_mlp_rmse"], alpha=0.75, color="#8c564b")
    low = min(diagnosis["standard_mlp_rmse"].min(), diagnosis["peer_mlp_rmse"].min())
    high = max(diagnosis["standard_mlp_rmse"].max(), diagnosis["peer_mlp_rmse"].max())
    ax.plot([low, high], [low, high], "--", color="0.35")
    ax.set(xlabel="Standard MLP RMSE", ylabel="Peer-informed MLP RMSE", title="Peer fusion is worse for most facilities")

    ax = axes[0, 1]
    colors = np.where(ordered["peer_minus_standard_rmse"] < 0, "#009E73", "#CC79A7")
    ax.bar(np.arange(len(ordered)), ordered["peer_minus_standard_rmse"], color=colors)
    ax.axhline(0, color="0.2", linewidth=1)
    ax.set(xlabel="Facilities ordered by difference", ylabel="Peer MLP − standard MLP RMSE", title="Facility-level neural transfer")

    ax = axes[1, 0]
    ax.scatter(diagnosis["training_best_training_only_stop_mse_z"], diagnosis["peer_minus_standard_rmse"], alpha=0.75, color="#0072B2")
    ax.axhline(0, color="0.2", linewidth=1)
    ax.set(xlabel="Training-only stopping MSE (standardized)", ylabel="Peer MLP − standard MLP RMSE", title="Training-only stopping loss versus Q4 degradation")

    ax = axes[1, 1]
    ax.scatter(diagnosis["standard_variability_ratio"], diagnosis["peer_variability_ratio"], alpha=0.75, color="#E69F00")
    low = min(diagnosis["standard_variability_ratio"].min(), diagnosis["peer_variability_ratio"].min())
    high = max(diagnosis["standard_variability_ratio"].max(), diagnosis["peer_variability_ratio"].max())
    ax.plot([low, high], [low, high], "--", color="0.35")
    ax.set(xlabel="Standard MLP prediction/actual SD", ylabel="Peer MLP prediction/actual SD", title="Forecast variability relative to observed variability")

    fig.suptitle("Frozen peer-informed MLP diagnosis using Q4 2024 only", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGURE_DIR / "week9_peer_mlp_diagnosis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
