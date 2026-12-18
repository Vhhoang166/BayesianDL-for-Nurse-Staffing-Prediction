#!/usr/bin/env python3
"""Create the Week 9.5 prevalence, calibration, and early-warning figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
OUT_DIR = ROOT / 'week 9.5' / 'visualizations'
FIGURE_DIR = OUT_DIR / "figures"

COLORS = {
    "Pooled logistic event classifier": "#0B6E4F",
    "All-facility Bayesian Ridge": "#1565C0",
    "Pooled RF event classifier": "#7B1FA2",
    "kNN-10 Bayesian Ridge": "#EF6C00",
    "Bayesian last-layer MLP": "#C62828",
    "Facility-only Bayesian Ridge": "#607D8B",
    "Full variational Bayesian MLP": "#00838F",
    "Current-state transition baseline": "#795548",
    "Direct 7-day logistic onset classifier": "#2E7D32",
    "Direct 7-day RF onset classifier": "#6A1B9A",
    "Safe-origin onset prevalence baseline": "#8D6E63",
    "Full BNN posterior trajectory simulation": "#006064",
}


def short_name(method: str) -> str:
    return {
        "Pooled logistic event classifier": "Logistic classifier",
        "All-facility Bayesian Ridge": "All-facility Bayesian Ridge",
        "Pooled RF event classifier": "RF classifier",
        "kNN-10 Bayesian Ridge": "kNN-10 Bayesian Ridge",
        "Bayesian last-layer MLP": "Bayesian last-layer MLP",
        "Facility-only Bayesian Ridge": "Facility-only Bayesian Ridge",
        "Full variational Bayesian MLP": "Full variational BNN",
        "Current-state transition baseline": "Current-state transition baseline",
        "Direct 7-day logistic onset classifier": "Direct 7-day logistic",
        "Direct 7-day RF onset classifier": "Direct 7-day RF",
        "Safe-origin onset prevalence baseline": "Safe-origin prevalence",
        "Full BNN posterior trajectory simulation": "BNN trajectory simulation",
    }[method]


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "figure.dpi": 130,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_prevalence() -> None:
    table = pd.read_csv(OUT_DIR / "event_prevalence.csv")
    table = table.loc[
        table["sensitivity_analysis"].eq(1)
        & table["outcome_definition"].str.startswith("CNA-only")
    ].copy()
    periods = ["Q4 2024", "Apr-May 2025"]
    thresholds = sorted(table["threshold_minutes_per_resident_day"].unique())
    x = np.arange(len(thresholds))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for number, period in enumerate(periods):
        values = table.loc[table["period"] == period].set_index("threshold_minutes_per_resident_day")
        ax.bar(
            x + (number - 0.5) * width,
            values.loc[thresholds, "event_prevalence"] * 100,
            width,
            label=period,
            color=["#1565C0", "#EF6C00"][number],
            alpha=0.88,
        )
    ax.set_xticks(x, [f"{value:.0f}" for value in thresholds])
    ax.set_xlabel("CNA staffing benchmark (minutes per resident-day)")
    ax.set_ylabel("Facility-days below benchmark (%)")
    ax.set_title("Deficiency-event prevalence is highly threshold-sensitive")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "week9_5_event_prevalence_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_metrics() -> None:
    metrics = pd.read_csv(OUT_DIR / "probabilistic_model_metrics.csv")
    metrics = metrics.loc[
        (metrics["period"] == "Apr-May 2025 frozen retrospective")
        & (metrics["probability_version"] == "q4_platt_calibrated")
        & (metrics["horizon_group"] == "overall_h1_h7")
    ].sort_values("brier_score")
    y = np.arange(len(metrics))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    colors = [COLORS[item] for item in metrics["method"]]
    labels = [short_name(item) for item in metrics["method"]]
    axes[0].barh(y, metrics["brier_score"], color=colors)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Brier score (lower is better)")
    axes[0].set_title("Probability accuracy")
    axes[0].grid(axis="x", alpha=0.2)
    axes[1].barh(y, metrics["auprc"], color=colors)
    axes[1].set_xlabel("Area under precision-recall curve")
    axes[1].set_title("Event ranking")
    axes[1].grid(axis="x", alpha=0.2)
    fig.suptitle("Frozen April-May 2025 staffing-deficiency risk results", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "week9_5_probabilistic_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_calibration() -> None:
    bins = pd.read_csv(OUT_DIR / "calibration_metrics.csv")
    bins = bins.loc[
        (bins["period"] == "Apr-May 2025 frozen retrospective")
        & (bins["probability_version"] == "q4_platt_calibrated")
        & (bins["horizon_group"] == "overall_h1_h7")
        & (bins["observations"] > 0)
    ]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#333333", linewidth=1.2, label="Perfect calibration")
    for method, group in bins.groupby("method"):
        ax.plot(
            group["mean_predicted_risk"],
            group["observed_event_rate"],
            marker="o",
            linewidth=1.5,
            markersize=4,
            color=COLORS[method],
            label=short_name(method),
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title("Q4-calibrated probabilities on frozen 2025 retrospective data")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "week9_5_probability_calibration.png", bbox_inches="tight")
    plt.close(fig)


def plot_facility_timeline() -> str:
    primary = pd.read_csv(
        OUT_DIR / "origin_early_warning_predictions.csv.gz",
        parse_dates=["forecast_origin"],
    )
    risk_rows = primary.loc[
        (primary["period"] == "Apr-May 2025 frozen retrospective")
        & (primary["method"] == "Direct 7-day logistic onset classifier")
    ].copy()
    rates = risk_rows.groupby("facility_id")["new_onset_within_7_days"].mean()
    mixed = rates.loc[(rates > 0.20) & (rates < 0.80)]
    facility_id = str((mixed - 0.50).abs().sort_values().index[0])
    risk_plot = risk_rows.loc[
        risk_rows["facility_id"].astype(str) == facility_id
    ].sort_values("forecast_origin")

    daily = pd.read_csv(
        OUT_DIR / "daily_risk_predictions.csv.gz",
        parse_dates=["forecast_origin", "forecast_date"],
    )
    staffing_plot = daily.loc[
        (daily["period"] == "Apr-May 2025 frozen retrospective")
        & (daily["method"] == "All-facility Bayesian Ridge")
        & daily["facility_id"].astype(str).eq(facility_id)
    ][
        ["forecast_date", "actual_staffing", "actual_below_threshold", "threshold_minutes_per_resident_day"]
    ].drop_duplicates("forecast_date").sort_values("forecast_date")
    threshold = float(staffing_plot["threshold_minutes_per_resident_day"].iloc[0])
    deficient = staffing_plot.loc[staffing_plot["actual_below_threshold"].eq(1)]

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=False, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(
        staffing_plot["forecast_date"], staffing_plot["actual_staffing"],
        color="#222222", linewidth=1.7, label="Observed CNA staffing",
    )
    axes[0].scatter(
        deficient["forecast_date"], deficient["actual_staffing"],
        color="#C62828", s=20, zorder=3, label="Below benchmark",
    )
    axes[0].axhline(
        threshold,
        color="#C62828",
        linestyle="--",
        linewidth=1.6,
        label=f"{threshold:.0f}-minute research benchmark",
    )
    axes[0].set_ylabel("CNA minutes per resident-day")
    axes[0].set_title(f"Direct seven-day new-onset risk example: facility {facility_id}")
    axes[0].legend(frameon=False, ncol=2, fontsize=9)
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].plot(
        risk_plot["forecast_origin"], risk_plot["probability_calibrated"] * 100,
        color="#2E7D32", linewidth=2, label="Direct logistic onset probability",
    )
    axes[1].fill_between(
        risk_plot["forecast_origin"], 0, risk_plot["probability_calibrated"] * 100,
        color="#A5D6A7", alpha=0.40,
    )
    cutoff = float(risk_plot["alert_probability_cutoff"].iloc[0]) * 100
    axes[1].axhline(cutoff, color="#C62828", linestyle="--", linewidth=1.5, label=f"Q4 alert cutoff ({cutoff:.1f}%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("New-onset risk within 7 days (%)")
    axes[1].set_xlabel("Forecast origin")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "week9_5_facility_early_warning_example.png", bbox_inches="tight")
    plt.close(fig)
    return facility_id


def plot_dashboard() -> None:
    metrics = pd.read_csv(OUT_DIR / "probabilistic_model_metrics.csv")
    metrics = metrics.loc[
        (metrics["period"] == "Apr-May 2025 frozen retrospective")
        & (metrics["probability_version"] == "q4_platt_calibrated")
        & metrics["horizon_group"].isin(["h1", "h3", "h7"])
    ]
    alerts = pd.read_csv(OUT_DIR / "alert_metrics.csv")
    alerts = alerts.loc[
        (alerts["period"] == "Apr-May 2025 frozen retrospective")
        & alerts["horizon_group"].isin(["h1", "h3", "h7"])
    ]
    methods = metrics.loc[metrics["horizon_group"] == "h7"].sort_values("brier_score")["method"].tolist()
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for method in methods:
        group = metrics.loc[metrics["method"] == method].set_index("horizon_group").loc[["h1", "h3", "h7"]]
        axes[0].plot(x, group["brier_score"], marker="o", color=COLORS[method], label=short_name(method))
        alert = alerts.loc[alerts["method"] == method].set_index("horizon_group").loc[["h1", "h3", "h7"]]
        axes[1].plot(x, alert["sensitivity"], marker="o", color=COLORS[method], label=short_name(method))
    for ax in axes:
        ax.set_xticks(x, ["H1", "H3", "H7"])
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Brier score")
    axes[0].set_title("Probability accuracy by horizon")
    axes[1].set_ylabel("Sensitivity at Q4-selected cutoff")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Alert sensitivity by horizon")
    axes[1].legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Week 9.5 early-warning horizon diagnostics", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "week9_5_early_warning_dashboard.png", bbox_inches="tight")
    plt.close(fig)


def plot_lead_time() -> None:
    alerts = pd.read_csv(OUT_DIR / "alert_metrics.csv")
    alerts = alerts.loc[
        (alerts["period"] == "Apr-May 2025 frozen retrospective")
        & (alerts["horizon_group"] == "new_onset_next_7_days")
        & ~alerts["method"].isin(
            ["Current-state transition baseline", "Safe-origin onset prevalence baseline"]
        )
    ]

    def draw(detection_column: str, lead_column: str, title: str, filename: str) -> None:
        plot = alerts.sort_values(detection_column, ascending=False)
        y = np.arange(len(plot))
        lead_time_labels = {
            "Pooled RF event classifier": "Pooled RF horizon union",
            "Pooled logistic event classifier": "Pooled logistic horizon union",
        }
        labels = [lead_time_labels.get(item, short_name(item)) for item in plot["method"]]
        colors = [COLORS[item] for item in plot["method"]]
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True)
        axes[0].barh(y, plot[detection_column] * 100, color=colors)
        axes[0].set_yticks(y, labels)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Episode-specific onsets detected (%)")
        axes[0].set_title("Clean episode detection")
        axes[0].grid(axis="x", alpha=0.2)
        axes[1].barh(y, plot[lead_column], color=colors)
        axes[1].set_xlabel("Episode-specific mean lead time (days)")
        axes[1].set_title("Cleanly attributed warning lead time")
        axes[1].grid(axis="x", alpha=0.2)
        fig.suptitle(title, y=1.02, fontsize=14)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / filename, bbox_inches="tight")
        plt.close(fig)

    draw(
        "episode_specific_onset_detection_fraction",
        "episode_specific_mean_lead_time_days",
        "All observed 2025 onsets (conservative boundary-censored analysis)",
        "week9_5_event_onset_lead_time.png",
    )
    draw(
        "full_warning_window_episode_specific_onset_detection_fraction",
        "full_warning_window_episode_specific_mean_lead_time_days",
        "2025 onsets with a complete seven-day warning opportunity",
        "week9_5_event_onset_lead_time_full_window.png",
    )


def plot_interval_calibration() -> None:
    metrics = pd.read_csv(OUT_DIR / "predictive_interval_metrics.csv")
    metrics = metrics.loc[
        (metrics["period"] == "Apr-May 2025 frozen retrospective")
        & (metrics["interval_version"] == "q4_standardized_residual_conformal")
        & metrics["horizon"].isin([1, 3, 7])
    ]
    summary = (
        metrics.groupby(["method", "interval_level"], as_index=False)
        .agg(coverage=("coverage", "mean"), mean_width=("mean_width", "mean"))
    )
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot([0.78, 0.97], [0.78, 0.97], linestyle="--", color="#333333", label="Nominal coverage")
    for method, group in summary.groupby("method"):
        ax.plot(
            group["interval_level"],
            group["coverage"],
            marker="o",
            linewidth=1.8,
            color=COLORS[method],
            label=short_name(method),
        )
    ax.set_xlim(0.78, 0.97)
    ax.set_ylim(0.58, 1.0)
    ax.set_xticks([0.80, 0.90, 0.95], ["80%", "90%", "95%"])
    ax.set_xlabel("Nominal interval level")
    ax.set_ylabel("Observed coverage")
    ax.set_title("Q4-scaled predictive intervals on frozen 2025 data")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "week9_5_predictive_interval_calibration.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_prevalence()
    plot_model_metrics()
    plot_calibration()
    facility_id = plot_facility_timeline()
    plot_dashboard()
    plot_lead_time()
    plot_interval_calibration()
    (OUT_DIR / "figure_metadata.txt").write_text(
        f"Representative facility selected deterministically for mixed direct-onset prevalence: {facility_id}\n"
        "Lower panel uses the primary direct seven-day logistic onset probability and its Q4-selected cutoff.\n",
        encoding="utf-8",
    )
    print(f"Week 9.5 figures complete. Representative facility: {facility_id}")


if __name__ == "__main__":
    main()
