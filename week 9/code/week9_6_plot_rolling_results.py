#!/usr/bin/env python3
"""Plot the primary Q4 2024 rolling-origin benchmark."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'week 9' / 'visualizations' / "rolling_origin_2024"
FIGURE_DIR = DATA_DIR / "figures"

LOCAL_BR = "Facility-only Bayesian Ridge"
RF = "Facility-only Random Forest"
LOCAL_MLP = "Facility-only MLP"
GLOBAL = "All-facility normalized Bayesian Ridge"
RANDOM = "Random matched-size peers"
CLUSTER = "Same-cluster normalized Bayesian Ridge c=20"
KNN = "Nearest-neighbor normalized Bayesian Ridge k=10"
PEER_MLP = f"Peer-informed MLP using {KNN}"

LABELS = {
    GLOBAL: "All-facility Bayesian Ridge",
    RANDOM: "Size-matched random peers",
    KNN: "Nearest neighbors k=10",
    CLUSTER: "Same cluster (20 clusters)",
    "Rolling 7-day mean": "Rolling 7-day mean",
    RF: "Facility-only Random Forest",
    LOCAL_BR: "Facility-only Bayesian Ridge",
    LOCAL_MLP: "Facility-only MLP",
    PEER_MLP: "Peer-informed MLP",
}


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    aggregate = pd.read_csv(DATA_DIR / "aggregate_metrics.csv")
    comparison = pd.read_csv(DATA_DIR / "facility_method_comparison.csv")
    methods = list(LABELS)
    colors = {
        GLOBAL: "#0072B2", RANDOM: "#999999", KNN: "#009E73", CLUSTER: "#56B4E9",
        "Rolling 7-day mean": "#E69F00", RF: "#D55E00", LOCAL_BR: "#CC79A7",
        LOCAL_MLP: "#F0E442", PEER_MLP: "#8C564B",
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlepad": 18})
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))

    overall = aggregate.loc[
        (aggregate["horizon_group"] == "overall_h1_h7") & aggregate["method"].isin(methods)
    ].sort_values("mean_rmse", ascending=False)
    bars = axes[0, 0].barh(
        overall["method"].map(LABELS), overall["mean_rmse"],
        color=[colors[item] for item in overall["method"]],
    )
    axes[0, 0].bar_label(bars, fmt="%.2f", padding=3)
    axes[0, 0].set_xlabel("Mean facility-level RMSE, horizons 1–7")
    axes[0, 0].set_title("Classical pooling leads the rolling-origin benchmark", loc="left", weight="bold")
    axes[0, 0].grid(axis="x", alpha=0.2)

    horizon_order = ["h1", "h3", "h7"]
    horizon_labels = ["1 day", "3 days", "7 days"]
    for method in [GLOBAL, RANDOM, KNN, CLUSTER, "Rolling 7-day mean", RF, LOCAL_MLP, PEER_MLP]:
        rows = aggregate.loc[
            (aggregate["method"] == method) & aggregate["horizon_group"].isin(horizon_order)
        ].set_index("horizon_group").reindex(horizon_order)
        axes[0, 1].plot(horizon_labels, rows["mean_rmse"], marker="o", label=LABELS[method], color=colors[method])
    axes[0, 1].set_ylabel("Mean facility-level RMSE")
    axes[0, 1].set_title("Errors rise with forecast horizon", loc="left", weight="bold")
    axes[0, 1].grid(alpha=0.2)
    axes[0, 1].legend(frameon=False, fontsize=8, ncol=2)

    overall_facility = comparison.loc[comparison["horizon_group"] == "overall_h1_h7"]
    pivot = overall_facility.pivot(index="facility_id", columns="method", values="rmse")
    gains = (pivot[LOCAL_BR] - pivot[KNN]).sort_values()
    axes[1, 0].bar(
        np.arange(1, len(gains) + 1), gains,
        color=np.where(gains > 0, "#009E73", "#CC79A7"), width=0.9,
    )
    axes[1, 0].axhline(0, color="#333333", linewidth=1)
    axes[1, 0].set_xlabel("Facilities, ordered by sharing gain")
    axes[1, 0].set_ylabel("Facility-only RMSE − kNN-10 RMSE")
    axes[1, 0].set_title("kNN sharing helps 48 of 64 facilities", loc="left", weight="bold")
    axes[1, 0].grid(axis="y", alpha=0.2)

    x, y = pivot[RANDOM], pivot[CLUSTER]
    better = y < x
    low, high = min(x.min(), y.min()) - 0.5, max(x.max(), y.max()) + 0.5
    axes[1, 1].scatter(x[better], y[better], color="#009E73", alpha=0.75, label="Same cluster better")
    axes[1, 1].scatter(x[~better], y[~better], color="#CC79A7", alpha=0.75, label="Matched random better")
    axes[1, 1].plot([low, high], [low, high], linestyle="--", color="#555555")
    axes[1, 1].set_xlim(low, high)
    axes[1, 1].set_ylim(low, high)
    axes[1, 1].set_xlabel("Exact size-matched random-peer RMSE")
    axes[1, 1].set_ylabel("Same-cluster RMSE")
    axes[1, 1].set_title("Matched random peers outperform same-cluster peers", loc="left", weight="bold")
    axes[1, 1].text(
        0.04, 0.96, "Mean difference: +0.291 RMSE\nBootstrap 95% CI: [0.076, 0.567]\np = 0.026",
        transform=axes[1, 1].transAxes, va="top",
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.9},
    )
    axes[1, 1].legend(frameon=False, loc="lower right")
    axes[1, 1].grid(alpha=0.2)

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Primary Q4 2024 rolling-origin CNA forecasting results", fontsize=18, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = FIGURE_DIR / "week9_rolling_origin_results_dashboard.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
