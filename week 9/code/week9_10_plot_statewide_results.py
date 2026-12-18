#!/usr/bin/env python3
"""Plot the statewide frozen CNA and secondary RN robustness results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CNA_DIR = ROOT / 'week 9' / 'visualizations' / "statewide_2025"
RN_DIR = ROOT / 'week 9' / 'visualizations' / "rn_robustness_2025"
FIGURE_DIR = CNA_DIR / "figures"

SHORT = {
    "All-facility normalized Bayesian Ridge": "All-facility BR",
    "Nearest-neighbor normalized Bayesian Ridge k=10": "kNN-10 BR",
    "Same-cluster normalized Bayesian Ridge c=20": "Same-cluster BR",
    "Facility-only Bayesian Ridge": "Facility-only BR",
    "Facility-only Random Forest": "Facility-only RF",
    "Facility-only MLP": "Facility-only MLP",
    "Peer-informed MLP using Nearest-neighbor normalized Bayesian Ridge k=10": "Peer-informed MLP",
    "Rolling 7-day mean": "Rolling 7-day mean",
    "Previous-day persistence": "Persistence",
    "7-day seasonal persistence": "Seasonal persistence",
}


def cna_dashboard() -> None:
    point = pd.read_csv(CNA_DIR / "aggregate_point_metrics.csv")
    facility = pd.read_csv(CNA_DIR / "facility_point_metrics.csv", dtype={"facility_id": str})
    intervals = pd.read_csv(CNA_DIR / "aggregate_interval_metrics.csv")
    overall = point.loc[point["horizon_group"] == "overall_h1_h7"].sort_values("mean_rmse")

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    ax = axes[0, 0]
    labels = [SHORT.get(item, item) for item in overall["method"]]
    ax.barh(labels[::-1], overall["mean_rmse"].to_numpy()[::-1], color="#8d8d8d")
    ax.set(xlabel="Mean facility-level RMSE", title="Frozen methods across all 667 CNA facilities")
    ax.grid(axis="x", alpha=0.2)

    ax = axes[0, 1]
    selected = [
        "All-facility normalized Bayesian Ridge",
        "Nearest-neighbor normalized Bayesian Ridge k=10",
        "Same-cluster normalized Bayesian Ridge c=20",
        "Facility-only Random Forest",
        "Facility-only MLP",
        "Peer-informed MLP using Nearest-neighbor normalized Bayesian Ridge k=10",
    ]
    for method in selected:
        rows = point.loc[(point["method"] == method) & point["horizon_group"].isin(["h1", "h3", "h7"])].copy()
        rows["h"] = rows["horizon_group"].str[1:].astype(int)
        rows = rows.sort_values("h")
        if len(rows):
            ax.plot(rows["h"], rows["mean_rmse"], marker="o", label=SHORT[method])
    ax.set(xticks=[1, 3, 7], xlabel="Forecast horizon (days)", ylabel="Mean facility-level RMSE", title="Error by horizon")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    selected_interval = [
        "All-facility normalized Bayesian Ridge",
        "Nearest-neighbor normalized Bayesian Ridge k=10",
        "Facility-only Random Forest",
        "Facility-only MLP",
    ]
    rows = intervals.loc[
        (intervals["horizon_group"] == "overall_h1_h7")
        & intervals["method"].isin(selected_interval)
    ]
    for method in selected_interval:
        item = rows.loc[rows["method"] == method].sort_values("interval_level")
        if len(item):
            ax.plot(item["interval_level"] * 100, item["mean_coverage"] * 100, marker="o", label=SHORT[method])
    ax.plot([80, 95], [80, 95], "--", color="0.3", label="Nominal")
    ax.set(xticks=[80, 90, 95], xlabel="Nominal interval (%)", ylabel="Observed facility-mean coverage (%)", title="Q4-calibrated interval coverage")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    overall_facility = facility.loc[facility["horizon_group"] == "overall_h1_h7"]
    pivot = overall_facility.pivot(index="facility_id", columns="method", values="rmse")
    gain = (pivot["Facility-only Bayesian Ridge"] - pivot["Nearest-neighbor normalized Bayesian Ridge k=10"]).sort_values()
    ax.bar(np.arange(len(gain)), gain, color=np.where(gain > 0, "#009E73", "#CC79A7"), width=1.0)
    ax.axhline(0, color="0.2", linewidth=1)
    ax.set(xlabel="Facilities ordered by gain", ylabel="Facility-only BR − kNN-10 BR RMSE", title=f"CNA kNN-10 sharing helps {(gain > 0).sum()} of {len(gain)} facilities")

    fig.suptitle("Statewide retrospective rolling-origin CNA results", fontsize=20, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "week9_statewide_cna_dashboard.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def rn_dashboard() -> None:
    if not (RN_DIR / "aggregate_point_metrics.csv").exists():
        return
    point = pd.read_csv(RN_DIR / "aggregate_point_metrics.csv")
    facility = pd.read_csv(RN_DIR / "facility_point_metrics.csv", dtype={"facility_id": str})
    overall = point.loc[point["horizon_group"] == "overall_h1_h7"].sort_values("mean_rmse")
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    axes[0].barh([SHORT.get(item, item) for item in overall["method"]][::-1], overall["mean_rmse"].to_numpy()[::-1], color="#6a9fb5")
    axes[0].set(xlabel="Mean facility-level RMSE", title="RN method ranking across 674 facilities")
    axes[0].grid(axis="x", alpha=0.2)
    rows = facility.loc[facility["horizon_group"] == "overall_h1_h7"]
    pivot = rows.pivot(index="facility_id", columns="method", values="rmse")
    gain = (pivot["Facility-only Bayesian Ridge"] - pivot["Nearest-neighbor normalized Bayesian Ridge k=10"]).sort_values()
    axes[1].bar(np.arange(len(gain)), gain, color=np.where(gain > 0, "#009E73", "#CC79A7"), width=1.0)
    axes[1].axhline(0, color="0.2", linewidth=1)
    axes[1].set(xlabel="Facilities ordered by gain", ylabel="Facility-only BR − kNN-10 BR RMSE", title=f"RN kNN-10 sharing helps {(gain > 0).sum()} of {len(gain)} facilities")
    fig.suptitle("Secondary statewide RN robustness analysis", fontsize=19, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    figure_dir = RN_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / "week9_statewide_rn_dashboard.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cna_dashboard()
    rn_dashboard()
    print("Statewide Week 9 figures written.")


if __name__ == "__main__":
    main()
