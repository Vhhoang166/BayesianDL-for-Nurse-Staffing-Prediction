#!/usr/bin/env python3
"""Analyze statewide CNA positive and negative transfer after frozen scaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'week 9' / 'visualizations' / "statewide_2025"
BASE = "Facility-only Bayesian Ridge"
METHODS = {
    "knn10": "Nearest-neighbor normalized Bayesian Ridge k=10",
    "all_facility": "All-facility normalized Bayesian Ridge",
    "same_cluster": "Same-cluster normalized Bayesian Ridge c=20",
}


def holm(values: pd.Series) -> pd.Series:
    order = np.argsort(values.to_numpy())
    raw = values.to_numpy()[order]
    adjusted = np.minimum(1.0, np.maximum.accumulate(raw * np.arange(len(raw), 0, -1)))
    result = np.empty(len(values))
    result[order] = adjusted
    return pd.Series(result, index=values.index)


def main() -> None:
    metrics = pd.read_csv(OUT_DIR / "facility_point_metrics.csv", dtype={"facility_id": str})
    metrics = metrics.loc[metrics["horizon_group"] == "overall_h1_h7"]
    pivot = metrics.pivot(index="facility_id", columns="method", values="rmse")
    frame = pd.DataFrame(index=pivot.index)
    frame["facility_only_bayesian_rmse"] = pivot[BASE]
    for label, method in METHODS.items():
        frame[f"{label}_rmse"] = pivot[method]
        frame[f"{label}_gain_rmse"] = pivot[BASE] - pivot[method]
        frame[f"{label}_benefited"] = (frame[f"{label}_gain_rmse"] > 0).astype(int)

    cohort = pd.read_csv(OUT_DIR / "target_cohort.csv", dtype={"facility_id": str}).set_index("facility_id")
    q1 = pd.read_csv(
        ROOT / 'week 9' / 'visualizations' / "week9_expanded_q1_cluster_assignments.csv",
        dtype={"facility_id": str},
    ).set_index("facility_id")
    clusters = pd.read_csv(OUT_DIR / "cluster_assignments_c20.csv", dtype={"facility_id": str}).set_index("facility_id")
    peers = pd.read_csv(OUT_DIR / "peer_memberships.csv.gz", dtype={"target_facility_id": str, "peer_facility_id": str})
    knn_distance = (
        peers.loc[peers["method"] == METHODS["knn10"]]
        .groupby("target_facility_id")["q1_2025_composite_distance"].mean()
        .rename("mean_knn10_peer_distance")
    )
    frame = frame.join(cohort[["overall_rating_pretest"]])
    frame = frame.join(q1[["q1_mean_cna_minutes_per_resident", "q1_std_cna_minutes_per_resident"]])
    frame = frame.join(clusters[[
        "cluster_size", "mean_same_cluster_peer_distance", "cluster_compactness",
        "distance_to_cluster_medoid",
    ]])
    frame = frame.join(knn_distance)
    frame = frame.reset_index()

    factors = [
        "q1_mean_cna_minutes_per_resident", "q1_std_cna_minutes_per_resident",
        "overall_rating_pretest", "cluster_size", "cluster_compactness",
        "distance_to_cluster_medoid", "mean_same_cluster_peer_distance",
        "mean_knn10_peer_distance",
    ]
    rows = []
    for label in METHODS:
        outcome = f"{label}_gain_rmse"
        for factor in factors:
            valid = frame[[factor, outcome]].dropna()
            rho, p_value = spearmanr(valid[factor], valid[outcome])
            rows.append(
                {
                    "sharing_rule": label, "outcome": outcome, "factor": factor,
                    "facilities": len(valid), "spearman_rho": rho,
                    "p_value_exploratory": p_value,
                }
            )
    associations = pd.DataFrame(rows)
    associations["p_value_holm_within_rule"] = associations.groupby("sharing_rule", group_keys=False)["p_value_exploratory"].apply(holm)
    summary_rows = []
    for label, method in METHODS.items():
        gain = frame[f"{label}_gain_rmse"]
        summary_rows.append(
            {
                "sharing_rule": label, "method": method, "facilities": len(gain),
                "mean_gain_rmse": gain.mean(), "median_gain_rmse": gain.median(),
                "facilities_benefited": int((gain > 0).sum()),
                "percent_benefited": float(100 * np.mean(gain > 0)),
                "p10_gain_rmse": gain.quantile(0.10), "p90_gain_rmse": gain.quantile(0.90),
            }
        )

    frame.to_csv(OUT_DIR / "sharing_heterogeneity.csv", index=False)
    associations.to_csv(OUT_DIR / "heterogeneity_associations.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "heterogeneity_summary.csv", index=False)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(associations.sort_values("p_value_exploratory").head(12).to_string(index=False))


if __name__ == "__main__":
    main()
