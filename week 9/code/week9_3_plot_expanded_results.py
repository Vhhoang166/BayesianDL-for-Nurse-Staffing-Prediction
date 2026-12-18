#!/usr/bin/env python3
"""Create presentation-ready plots for the corrected Week 9 benchmark."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'week 9' / 'visualizations'
FIGURE_DIR = DATA_DIR / "figures"

LOCAL = "Facility-only Bayesian ridge"
CLUSTER = "Same-cluster normalized Bayesian ridge"
RANDOM = "Random peers k=10"

COLORS = {
    "cluster": "#0072B2",
    "local": "#D55E00",
    "random": "#999999",
    "actual": "#111111",
    "positive": "#009E73",
    "negative": "#CC79A7",
}


def save_figure(fig: plt.Figure, filename: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def short_method(name: str) -> str:
    labels = {
        "Same-cluster normalized Bayesian ridge": "Same cluster",
        "Nearest neighbors k=20": "Nearest neighbors (k=20)",
        "All-facility normalized Bayesian ridge": "All facilities",
        "Random peers k=10": "Random peers (k=10)",
        "Nearest neighbors k=10": "Nearest neighbors (k=10)",
        "Nearest neighbors k=5": "Nearest neighbors (k=5)",
        "Facility-only Bayesian ridge": "Facility only",
        "Rolling 7-day mean": "Rolling 7-day mean",
    }
    return labels.get(name, name)


def plot_model_ranking(summary: pd.DataFrame) -> None:
    ranked = summary.sort_values("mean_rmse", ascending=False).copy()
    colors = [
        COLORS["cluster"] if method == CLUSTER else
        COLORS["local"] if method == LOCAL else
        COLORS["random"]
        for method in ranked["method"]
    ]

    fig, ax = plt.subplots(figsize=(10, 5.7))
    bars = ax.barh(ranked["method"].map(short_method), ranked["mean_rmse"], color=colors)
    ax.axvline(
        float(summary.loc[summary["method"] == LOCAL, "mean_rmse"].iloc[0]),
        color=COLORS["local"], linestyle="--", linewidth=1.3, alpha=0.8,
    )
    ax.bar_label(bars, labels=[f"{value:.2f}" for value in ranked["mean_rmse"]], padding=4)
    ax.set_xlim(0, ranked["mean_rmse"].max() * 1.09)
    ax.set_xlabel("Mean RMSE across 64 facilities (lower is better)")
    ax.set_title("Same-cluster pooling has the lowest average forecast error", loc="left", weight="bold")
    ax.text(
        0, 1.01, "April–May 2025 retrospective fixed-origin forecast",
        transform=ax.transAxes, color="#555555", fontsize=10,
    )
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "week9_model_rmse_ranking.png")


def plot_facility_improvements(facility_metrics: pd.DataFrame) -> None:
    wide = facility_metrics.pivot(index="facility_id", columns="method", values="rmse")
    gains = (wide[LOCAL] - wide[CLUSTER]).sort_values().reset_index(drop=True)
    colors = np.where(gains >= 0, COLORS["positive"], COLORS["negative"])

    fig, ax = plt.subplots(figsize=(10, 5.7))
    ax.bar(np.arange(1, len(gains) + 1), gains, color=colors, width=0.9)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.axhline(gains.mean(), color=COLORS["cluster"], linestyle="--", linewidth=1.4)
    ax.text(
        0.99, 0.97, f"Mean improvement: {gains.mean():.2f} RMSE\n"
        f"Improved: {(gains > 0).mean() * 100:.1f}% (40/64)",
        transform=ax.transAxes, ha="right", va="top",
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.9},
    )
    ax.set_xlabel("Facilities, ordered from worse to better")
    ax.set_ylabel("Facility-only RMSE − same-cluster RMSE")
    ax.set_title("Pooling helps most facilities, but the effect is heterogeneous", loc="left", weight="bold")
    ax.text(
        0, 1.01, "Positive values favor same-cluster pooling; negative values favor facility-only",
        transform=ax.transAxes, color="#555555", fontsize=10,
    )
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "week9_facility_level_rmse_improvement.png")


def plot_cluster_vs_random(facility_metrics: pd.DataFrame, comparisons: pd.DataFrame) -> None:
    wide = facility_metrics.pivot(index="facility_id", columns="method", values="rmse")
    x = wide[RANDOM]
    y = wide[CLUSTER]
    limit_low = min(x.min(), y.min()) - 0.5
    limit_high = max(x.max(), y.max()) + 0.5
    row = comparisons.loc[
        comparisons["comparison"] == f"{CLUSTER} minus {RANDOM}"
    ].iloc[0]

    fig, ax = plt.subplots(figsize=(7.2, 6.3))
    better = y < x
    ax.scatter(x[better], y[better], color=COLORS["positive"], alpha=0.78, label="Same cluster better")
    ax.scatter(x[~better], y[~better], color=COLORS["negative"], alpha=0.78, label="Random peers better")
    ax.plot([limit_low, limit_high], [limit_low, limit_high], color="#555555", linestyle="--", linewidth=1)
    ax.set_xlim(limit_low, limit_high)
    ax.set_ylim(limit_low, limit_high)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Random peers RMSE")
    ax.set_ylabel("Same-cluster RMSE")
    ax.set_title("Same-cluster peers usually beat random peers", loc="left", weight="bold")
    ax.text(
        0.03, 0.97,
        f"Improved: {row['percent_facilities_improved']:.1f}%\n"
        f"Mean difference: {row['mean_rmse_difference']:.3f}\n"
        f"Bootstrap 95% CI: [{row['bootstrap_95pct_low']:.3f}, {row['bootstrap_95pct_high']:.3f}]\n"
        f"Holm-adjusted p = {row['wilcoxon_p_value_holm']:.3f}",
        transform=ax.transAxes, va="top",
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.92},
    )
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "week9_same_cluster_vs_random_peers.png")


def plot_interval_calibration(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.3, 5.9))
    for _, row in summary.iterrows():
        method = row["method"]
        color = (
            COLORS["cluster"] if method == CLUSTER else
            COLORS["local"] if method == LOCAL else
            COLORS["random"]
        )
        ax.scatter(row["mean_interval_width_90"], row["mean_coverage_90"] * 100,
                   s=90, color=color, zorder=3)
        ax.annotate(short_method(method),
                    (row["mean_interval_width_90"], row["mean_coverage_90"] * 100),
                    xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.axhline(90, color="#333333", linestyle="--", linewidth=1.2, label="Nominal 90% coverage")
    ax.set_xlabel("Mean 90% prediction-interval width")
    ax.set_ylabel("Observed coverage (%)")
    ax.set_title("All methods under-cover their nominal 90% intervals", loc="left", weight="bold")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "week9_interval_calibration.png")


def plot_typical_forecast(daily: pd.DataFrame, facility_metrics: pd.DataFrame,
                          portfolio: pd.DataFrame) -> None:
    wide = facility_metrics.pivot(index="facility_id", columns="method", values="rmse")
    gains = (wide[LOCAL] - wide[CLUSTER]).sort_values()
    improving = gains[gains > 0]
    facility_id = int(improving.index[len(improving) // 2])
    name = portfolio.set_index("facility_id").loc[facility_id, "facility_name"]

    subset = daily.loc[
        (daily["facility_id"] == facility_id)
        & (daily["method"].isin([LOCAL, CLUSTER]))
    ].copy()
    subset["date"] = pd.to_datetime(subset["date"])
    actual = subset.drop_duplicates("date").sort_values("date")
    cluster = subset.loc[subset["method"] == CLUSTER].sort_values("date")
    local = subset.loc[subset["method"] == LOCAL].sort_values("date")
    z90 = 1.6448536269514722
    cluster_sd = np.sqrt(cluster["prediction_variance"].clip(lower=0))

    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.plot(actual["date"], actual["actual"], color=COLORS["actual"], linewidth=1.6, label="Actual")
    ax.plot(local["date"], local["prediction"], color=COLORS["local"], linewidth=1.4,
            linestyle="--", label="Facility only")
    ax.plot(cluster["date"], cluster["prediction"], color=COLORS["cluster"], linewidth=1.8,
            label="Same cluster")
    ax.fill_between(
        cluster["date"],
        cluster["prediction"] - z90 * cluster_sd,
        cluster["prediction"] + z90 * cluster_sd,
        color=COLORS["cluster"], alpha=0.14, label="Same-cluster 90% interval",
    )
    ax.set_ylabel("CNA minutes per resident-day")
    ax.set_title(f"A typical improving facility: {name} ({facility_id})", loc="left", weight="bold")
    ax.text(
        0, 1.01, f"Same-cluster RMSE improves by {gains.loc[facility_id]:.2f}; selected as the median positive improvement",
        transform=ax.transAxes, color="#555555", fontsize=10,
    )
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(alpha=0.18)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate(rotation=0)
    fig.tight_layout()
    save_figure(fig, "week9_typical_facility_forecast.png")


def create_dashboard() -> None:
    image_paths = [
        FIGURE_DIR / "week9_model_rmse_ranking.png",
        FIGURE_DIR / "week9_facility_level_rmse_improvement.png",
        FIGURE_DIR / "week9_same_cluster_vs_random_peers.png",
        FIGURE_DIR / "week9_interval_calibration.png",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    for ax, path, label in zip(axes.flat, image_paths, ["A", "B", "C", "D"]):
        ax.imshow(plt.imread(path))
        ax.axis("off")
        ax.text(0.01, 0.98, label, transform=ax.transAxes, va="top", fontsize=16, weight="bold")
    fig.suptitle("Week 9 expanded benchmark: what the results say", fontsize=18, weight="bold", y=0.995)
    fig.tight_layout()
    save_figure(fig, "week9_results_dashboard.png")


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlepad": 22,
        "figure.dpi": 120,
    })
    summary = pd.read_csv(DATA_DIR / "week9_expanded_model_summary.csv")
    comparisons = pd.read_csv(DATA_DIR / "week9_expanded_paired_comparisons.csv")
    facility_metrics = pd.read_csv(DATA_DIR / "week9_expanded_facility_method_comparison.csv")
    portfolio = pd.read_csv(DATA_DIR / "week9_expanded_portfolio.csv")
    daily = pd.read_csv(DATA_DIR / "week9_expanded_daily_predictions.csv")

    plot_model_ranking(summary)
    plot_facility_improvements(facility_metrics)
    plot_cluster_vs_random(facility_metrics, comparisons)
    plot_interval_calibration(summary)
    plot_typical_forecast(daily, facility_metrics, portfolio)
    create_dashboard()
    print(f"Saved Week 9 figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
