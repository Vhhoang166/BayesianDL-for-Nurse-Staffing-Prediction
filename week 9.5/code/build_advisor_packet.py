#!/usr/bin/env python3
"""Build the advisor-facing Week 9.5 early-warning packet."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE_PATH = ROOT / 'week 9' / 'code' / "build_advisor_packet.py"
spec = importlib.util.spec_from_file_location("advisor_packet_base", BASE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load shared advisor-packet layout from {BASE_PATH}")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


OUT_DIR = ROOT / 'week 9.5' / 'documents' / "advisor_packet"
FIG_DIR = OUT_DIR / "02_Key_Figures"
DATA_DIR = ROOT / 'week 9.5' / 'visualizations'


def setup() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 140,
            "savefig.dpi": 220,
        }
    )


def save_figure(fig: plt.Figure, filename: str) -> Path:
    path = FIG_DIR / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def build_figures() -> list[Path]:
    paths: list[Path] = []

    prevalence = pd.read_csv(DATA_DIR / "event_prevalence.csv")
    prevalence = prevalence.loc[
        prevalence["period"].eq("Apr-May 2025")
        & prevalence["scope"].eq("threshold sensitivity")
        & prevalence["outcome_definition"].str.startswith("CNA-only")
    ].sort_values("threshold_minutes_per_resident_day")
    fig, ax = plt.subplots(figsize=(9.4, 5.3))
    bars = ax.bar(
        prevalence["threshold_minutes_per_resident_day"].astype(int).astype(str),
        prevalence["event_prevalence"] * 100,
        color=["#91A5B5", "#6D8FA8", "#2F6B9A", "#D27A2C", "#B84A3A"],
    )
    ax.set_ylabel("Facility-days below benchmark (%)")
    ax.set_xlabel("CNA benchmark (minutes per resident-day)")
    ax.set_title(
        "The 120-minute endpoint creates a meaningful minority-event warning problem.",
        loc="left",
        pad=14,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.18)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}%", ha="center")
    fig.text(
        0.01,
        0.01,
        "April-May 2025, 667 Florida facilities. The 120-minute CNA-only measure is a research benchmark proxy, not a legal-compliance determination.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    paths.append(save_figure(fig, "01_120_minute_endpoint_creates_minority_event_problem.png"))

    daily = pd.read_csv(DATA_DIR / "probabilistic_model_metrics.csv")
    daily = daily.loc[
        daily["period"].eq("Apr-May 2025 frozen retrospective")
        & daily["probability_version"].eq("q4_platt_calibrated")
        & daily["horizon_group"].eq("overall_h1_h7")
    ].copy()
    daily_names = {
        "All-facility Bayesian Ridge": "All-facility BR",
        "Full variational Bayesian MLP": "Full BNN",
        "Pooled logistic event classifier": "Pooled logistic",
        "kNN-10 Bayesian Ridge": "kNN-10 BR",
        "Pooled RF event classifier": "Pooled RF",
        "Bayesian last-layer MLP": "Last-layer MLP",
        "Current-state transition baseline": "Transition baseline",
        "Facility-only Bayesian Ridge": "Facility-only BR",
    }
    daily = daily.loc[daily["method"].isin(daily_names)].copy()
    daily["label"] = daily["method"].map(daily_names)
    daily = daily.sort_values("brier_score")
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    palette = ["#2F6B9A" if x == "All-facility BR" else "#2A7F7F" if x == "Full BNN" else "#91A5B5" for x in daily["label"]]
    bars = ax.barh(daily["label"], daily["brier_score"], color=palette)
    ax.invert_yaxis()
    ax.set_xlim(0.068, 0.100)
    ax.set_xlabel("Brier score for daily deficiency risk (lower is better)")
    ax.set_title(
        "Pooled Bayesian Ridge gives the most accurate daily risk probabilities.",
        loc="left",
        pad=14,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.18)
    for bar, value in zip(bars, daily["brier_score"]):
        ax.text(value + 0.00035, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center", fontsize=9)
    fig.text(
        0.01,
        0.01,
        "Q4-calibrated April-May 2025 retrospective evaluation across H1-H7. The full BNN ranks events well but does not improve mean Brier score.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    paths.append(save_figure(fig, "02_pooled_bayesian_ridge_leads_daily_probability_accuracy.png"))

    onset = pd.read_csv(DATA_DIR / "origin_early_warning_metrics.csv")
    onset = onset.loc[
        onset["period"].eq("Apr-May 2025 frozen retrospective")
        & onset["probability_version"].eq("q4_platt_calibrated")
    ].copy()
    onset_names = {
        "Direct 7-day logistic onset classifier": "Direct logistic",
        "All-facility Bayesian Ridge": "All-facility BR union",
        "Full BNN posterior trajectory simulation": "BNN trajectories",
        "Full variational Bayesian MLP": "Full BNN union",
        "Direct 7-day RF onset classifier": "Direct RF",
    }
    onset = onset.loc[onset["method"].isin(onset_names)].copy()
    onset["label"] = onset["method"].map(onset_names)
    onset = onset.sort_values("brier_score")
    x = np.arange(len(onset))
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 5.2))
    colors_list = ["#2F6B9A" if label == "Direct logistic" else "#91A5B5" for label in onset["label"]]
    axes[0].bar(x, onset["brier_score"], color=colors_list)
    axes[0].set_xticks(x, onset["label"], rotation=18, ha="right")
    axes[0].set_ylabel("Brier score")
    axes[0].set_title("Best probability accuracy", fontweight="bold")
    axes[0].set_ylim(0.12, 0.138)
    axes[1].bar(x, onset["expected_calibration_error_10bin"], color=colors_list)
    axes[1].set_xticks(x, onset["label"], rotation=18, ha="right")
    axes[1].set_ylabel("Expected calibration error")
    axes[1].set_title("Best calibration", fontweight="bold")
    axes[1].set_ylim(0, 0.10)
    for ax, values in [(axes[0], onset["brier_score"]), (axes[1], onset["expected_calibration_error_10bin"])]:
        ax.grid(axis="y", alpha=0.18)
        for i, value in enumerate(values):
            ax.text(i, value + (0.0005 if ax is axes[0] else 0.002), f"{value:.4f}", ha="center", fontsize=8.5)
    fig.suptitle(
        "Direct logistic is best calibrated for the primary seven-day onset endpoint.",
        x=0.02,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.01,
        "32,290 safe origins with 8,546 positive labels. Direct logistic has the best observed Brier and ECE; its Brier advantage over pooled Bayesian Ridge is small and statistically uncertain.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    paths.append(save_figure(fig, "03_direct_logistic_leads_primary_onset_endpoint.png"))

    intervals = pd.read_csv(DATA_DIR / "predictive_interval_metrics.csv")
    intervals = intervals.loc[
        intervals["period"].eq("Apr-May 2025 frozen retrospective")
        & intervals["interval_version"].eq("q4_standardized_residual_conformal")
        & intervals["horizon"].isin([1, 3, 7])
        & intervals["method"].isin(
            ["All-facility Bayesian Ridge", "Full variational Bayesian MLP", "kNN-10 Bayesian Ridge"]
        )
    ]
    summary = intervals.groupby(["method", "interval_level"], as_index=False)["coverage"].mean()
    interval_names = {
        "All-facility Bayesian Ridge": "All-facility BR",
        "Full variational Bayesian MLP": "Full BNN",
        "kNN-10 Bayesian Ridge": "kNN-10 BR",
    }
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    ax.plot([0.79, 0.96], [0.79, 0.96], linestyle="--", color="#333333", label="Nominal")
    for method, color in zip(interval_names, ["#2F6B9A", "#2A7F7F", "#D27A2C"]):
        group = summary.loc[summary["method"].eq(method)].sort_values("interval_level")
        ax.plot(group["interval_level"], group["coverage"], marker="o", linewidth=2, color=color, label=interval_names[method])
    ax.set_xticks([0.80, 0.90, 0.95], ["80%", "90%", "95%"])
    ax.set_xlabel("Nominal interval level")
    ax.set_ylabel("Observed coverage")
    ax.set_xlim(0.79, 0.96)
    ax.set_ylim(0.78, 0.99)
    ax.set_title(
        "Q4 residual calibration brings leading 2025 intervals close to nominal coverage.",
        loc="left",
        pad=14,
        fontweight="bold",
    )
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    fig.text(
        0.01,
        0.01,
        "Coverage averaged across H1, H3, and H7. These are Q4-calibrated retrospective intervals, not an unconditional future guarantee.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    paths.append(save_figure(fig, "04_residual_calibration_restores_interval_coverage.png"))

    alerts = pd.read_csv(DATA_DIR / "alert_metrics.csv")
    alerts = alerts.loc[
        alerts["period"].eq("Apr-May 2025 frozen retrospective")
        & alerts["horizon_group"].eq("new_onset_next_7_days")
    ].copy()
    alert_names = {
        "Direct 7-day logistic onset classifier": "Direct logistic",
        "All-facility Bayesian Ridge": "All-facility BR union",
        "Full BNN posterior trajectory simulation": "BNN trajectories",
        "Full variational Bayesian MLP": "Full BNN union",
    }
    alerts = alerts.loc[alerts["method"].isin(alert_names)].copy()
    alerts["label"] = alerts["method"].map(alert_names)
    order = ["Direct logistic", "All-facility BR union", "BNN trajectories", "Full BNN union"]
    alerts = alerts.set_index("label").loc[order].reset_index()
    x = np.arange(len(alerts))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.4))
    all_values = alerts["episode_specific_onset_detection_fraction"] * 100
    full_values = alerts["full_warning_window_episode_specific_onset_detection_fraction"] * 100
    first = ax.bar(x - width / 2, all_values, width, color="#91A5B5", label="All observed onsets")
    second = ax.bar(x + width / 2, full_values, width, color="#2A7F7F", label="Complete warning window")
    ax.set_ylim(75, 100)
    ax.set_xticks(x, alerts["label"])
    ax.set_ylabel("Episode-specific onsets detected (%)")
    ax.set_title(
        "A complete warning window raises episode detection to 90-96%.",
        loc="left",
        pad=14,
        fontweight="bold",
    )
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.18)
    for bars in [first, second]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.1f}%", ha="center", fontsize=9)
    fig.text(
        0.01,
        0.01,
        "All onsets: 2,466. Complete-window sensitivity: 2,003 after excluding 246 left-boundary and 217 right-boundary cases. Mean clean lead is about 3.6 days.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    paths.append(save_figure(fig, "05_complete_window_raises_episode_detection.png"))

    return paths


def finding_table(style: dict) -> object:
    findings = [
        ("1", "The endpoint is now a true early-warning question.", "Among currently safe facilities, 26.47% of complete origins have a new deficiency within seven days."),
        ("2", "Pooled Bayesian Ridge gives the best daily probability accuracy.", "Its Brier score is 0.07384 versus 0.07433 for the full BNN and 0.09520 for facility-only Bayesian Ridge."),
        ("3", "Direct logistic is the cleanest primary onset model.", "It has the best observed onset Brier score, 0.12475, and ECE, 0.0127; its advantage over pooled Bayesian Ridge is small and uncertain."),
        ("4", "The full BNN is useful, but not the accuracy winner.", "It has the best pooled ranking metrics and competitive calibrated intervals, but does not improve mean Brier score."),
        ("5", "Complete-window episode detection is high.", "Detection ranges from 89.8% to 95.9%, with mean clean lead time around 3.6 days."),
    ]
    rows = []
    for number, title, detail in findings:
        badge = base.Table([[base.Paragraph(number, style["center_white"])]], colWidths=[0.35 * base.inch], rowHeights=[0.35 * base.inch])
        badge.setStyle(base.TableStyle([("BACKGROUND", (0, 0), (-1, -1), base.NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        rows.append([badge, [base.Paragraph(title, style["card_title"]), base.Paragraph(detail, style["card_body"])]] )
    table = base.Table(rows, colWidths=[0.48 * base.inch, 6.55 * base.inch], rowHeights=[0.63 * base.inch] * len(rows))
    table.setStyle(base.TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -2), 0.4, base.LINE), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return table


def build_read_me(style: dict) -> Path:
    path = OUT_DIR / "00_READ_ME_FIRST.pdf"
    doc = base.document(path, "Read Me First - Week 9.5 Early Warning")
    story = [
        base.Paragraph("Week 9.5: Seven-Day Early Warning for CNA Staffing Deficiency", style["title"]),
        base.Paragraph("Advisor briefing: the revised endpoint, the model result, and the decisions needed before confirmation", style["subtitle"]),
        base.AccentLine(7.25 * base.inch, base.TEAL),
        base.Spacer(1, 10),
        base.Paragraph("Research question", style["h1"]),
        base.Paragraph(
            "Among nursing homes currently at or above the 120-minute CNA benchmark, what is the probability of a new staffing-deficiency onset during the next seven days?",
            style["quote"],
        ),
        base.Spacer(1, 8),
        base.Paragraph("What changed from Week 9", style["h1"]),
    ]
    changes = base.Table(
        [[
            base.card("Endpoint", "Changed from continuous staffing forecast RMSE to the probability of a new deficiency onset among currently safe facilities.", style, base.PALE_BLUE, 2.24 * base.inch),
            base.card("Bayesian deep learning", "Added a full variational BNN with posterior distributions on all weights and biases, aleatoric uncertainty, Monte Carlo checks, and 200 posterior trajectories.", style, base.PALE_GREEN, 2.24 * base.inch),
            base.card("Decision outputs", "Added calibrated risk, expected shortfall, 80/90/95% intervals, frozen alert cutoffs, episode-specific lead time, and facility-level inference.", style, base.PALE_ORANGE, 2.24 * base.inch),
        ]],
        colWidths=[2.32 * base.inch] * 3,
    )
    changes.setStyle(base.TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 7)]))
    story.extend([changes, base.Spacer(1, 10), base.Paragraph("Five results to remember", style["h1"]), finding_table(style), base.PageBreak()])
    story.extend([
        base.Paragraph("Current conclusion", style["h1"]),
        base.Table(
            [[base.Paragraph(
                "Within Bayesian Ridge, pooled and kNN fitting clearly improve daily risk probabilities relative to facility-only fitting. A simple all-facility Bayesian Ridge gives the best mean probability accuracy. The full BNN is a valid Bayesian deep-learning contribution with strong ranking and uncertainty results, but it is not the Brier-score winner. For the primary seven-day onset endpoint, direct logistic is the cleanest observed model, while the warning system remains retrospective rather than deployment-ready.",
                style["quote"],
            )]],
            colWidths=[7.05 * base.inch],
            style=base.TableStyle([("BACKGROUND", (0, 0), (-1, -1), base.PALE_GREEN), ("BOX", (0, 0), (-1, -1), 0.8, base.GREEN), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]),
        ),
        base.Spacer(1, 12),
        base.Paragraph("Three questions for advisor feedback", style["h1"]),
        base.Paragraph("These are framing and confirmation decisions, not requests for another architecture search.", style["subtitle"]),
    ])
    questions = [
        ("1", "Should the new-onset endpoint be the paper's primary outcome?", "Should daily H1-H7 deficiency risk remain a supporting analysis while the safe-origin seven-day onset probability becomes the main operational endpoint?"),
        ("2", "How should the BNN result be framed?", "Is it appropriate to present the full BNN as a rigorous Bayesian deep-learning test with stronger pooled ranking and useful intervals, while stating plainly that simpler models win probability accuracy?"),
        ("3", "Is Week 9.5 ready to freeze for untouched confirmation?", "After a clean commit and data hash, should the later quarter be evaluated exactly once with no changes to the threshold, model set, calibration, cutoffs, seeds, or inference plan?"),
    ]
    for number, title, detail in questions:
        block = base.Table(
            [[base.Paragraph(number, style["center"]), [base.Paragraph(title, style["question"]), base.Spacer(1, 4), base.Paragraph(detail, style["body"])]]],
            colWidths=[0.55 * base.inch, 6.45 * base.inch],
        )
        block.setStyle(base.TableStyle([("BACKGROUND", (0, 0), (-1, -1), [base.PALE_BLUE, base.PALE_GREEN, base.PALE_ORANGE][int(number)-1]), ("BOX", (0, 0), (-1, -1), 0.7, base.LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12)]))
        story.extend([block, base.Spacer(1, 13)])
    doc.build(story)
    return path


def build_report(style: dict, figures: list[Path]) -> Path:
    path = OUT_DIR / "01_Advisor_Report.pdf"
    doc = base.document(path, "Advisor Report - Week 9.5 Early Warning")
    story = [
        base.Paragraph("Week 9.5 Advisor Report", style["title"]),
        base.Paragraph("A retrospective seven-day early-warning framework for CNA staffing deficiency", style["subtitle"]),
        base.AccentLine(7.25 * base.inch, base.TEAL),
        base.Spacer(1, 14),
        base.Table(
            [[base.Paragraph("Population", style["card_title"]), base.Paragraph("667 eligible Florida nursing homes", style["card_body"])],
             [base.Paragraph("Primary benchmark", style["card_title"]), base.Paragraph("CNA staffing below 120 minutes per resident-day; PBJ CNA-only research proxy", style["card_body"])],
             [base.Paragraph("Primary endpoint", style["card_title"]), base.Paragraph("New deficiency onset within seven days among currently safe facilities", style["card_body"])],
             [base.Paragraph("Evaluation", style["card_title"]), base.Paragraph("Q4 2024 development and calibration; frozen April-May 2025 retrospective assessment", style["card_body"])],
             [base.Paragraph("Status", style["card_title"]), base.Paragraph("Model development complete; untouched confirmation not yet run", style["card_body"])]],
            colWidths=[1.5 * base.inch, 5.5 * base.inch],
            style=base.TableStyle([("BACKGROUND", (0, 0), (0, -1), base.PALE_BLUE), ("GRID", (0, 0), (-1, -1), 0.5, base.LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]),
        ),
        base.Spacer(1, 14),
        base.Paragraph("Executive interpretation", style["h1"]),
        base.Paragraph(
            "Week 9.5 turns the Week 9 forecasting framework into a clearer decision problem: warning of a new staffing-deficiency onset within seven days. The endpoint, prior-state handling, calibration, lead-time attribution, and boundary sensitivity are now explicit. Statewide pooled Bayesian Ridge is strongest for daily probability accuracy, while direct logistic is strongest for the primary onset probability. The full variational BNN is competitive and provides a genuine Bayesian deep-learning analysis, but it does not outperform the simpler models on mean Brier score. The system identifies most onsets several days in advance retrospectively, but it is not yet an untouched or real-time deployment result.",
            style["body"],
        ),
        base.Spacer(1, 10),
        base.Paragraph("How to read this report", style["h1"]),
        base.Paragraph("Each section uses the same sequence: What we asked, What we did, What we found, and What it means. Statistical inventories and file listings are intentionally omitted.", style["body"]),
        base.PageBreak(),
    ]

    sections = [
        (
            "1", "Why the endpoint changed",
            "What event should an early-warning system predict?",
            "The primary threshold was set to 120 CNA minutes per resident-day, a PBJ CNA-only proxy for the Florida benchmark. Origins are eligible only when the facility is currently at or above the benchmark, and the outcome is a new crossing below it during days 1-7.",
            "At 120 minutes, 12.02% of April-May 2025 facility-days are deficient, and 26.47% of safe origins experience a new onset within seven days. At 147 minutes, 76.01% of days are deficient, making the event too common for the intended warning question.",
            "The 120-minute definition creates a minority-event prediction task and separates incident warning from persistence. It remains a research proxy, not a legal-compliance classification.",
            figures[0],
        ),
        (
            "2", "Which model gives the best daily risk probabilities?",
            "Across H1-H7, does information sharing or Bayesian deep learning improve the probability of daily staffing deficiency?",
            "Eight models were compared using Q4-only Platt calibration and frozen April-May 2025 evaluation. Inference aggregated errors to the facility before bootstrapping or paired testing.",
            "All-facility Bayesian Ridge has the lowest Brier score, 0.07384, followed by the full BNN at 0.07433 and pooled logistic at 0.07536. Facility-only Bayesian Ridge is worse at 0.09520. Pooled and kNN Bayesian Ridge both improve strongly over facility-only fitting.",
            "Within Bayesian Ridge, sharing information clearly helps daily probability prediction. The full BNN is competitive and ranks events well, but it does not improve mean probability accuracy over the pooled linear model.",
            figures[1],
        ),
        (
            "3", "Which model should anchor the primary onset result?",
            "For a currently safe facility, which model best estimates a new deficiency onset within seven days?",
            "Direct logistic and Random Forest classifiers were compared with horizon-union probabilities from the daily models and a 200-trajectory BNN first-passage experiment. All probabilities and alert cutoffs were selected using Q4 only.",
            "Direct logistic has the best observed Brier score, 0.12475, and ECE, 0.0127. The all-facility Bayesian Ridge union has Brier 0.12672. Their mean facility Brier difference is only -0.00063 with a bootstrap interval crossing zero.",
            "Direct logistic is the cleanest primary specification, but its small observed advantage over pooled Bayesian Ridge should not be called definitive. The horizon union remains a useful secondary construction.",
            figures[2],
        ),
        (
            "4", "What did the full BNN contribute?",
            "Does fully Bayesian deep learning add information beyond the classical models?",
            "The network places mean-field variational posteriors on every weight and bias, predicts aleatoric uncertainty, uses 100 posterior draws for daily prediction, checks 50/100/200-draw stability, and simulates 200 recursive posterior trajectories per safe origin.",
            "The full BNN has the highest pooled daily AUROC and AUPRC and strong conformalized interval performance. Its daily Brier score is close to the pooled Bayesian Ridge, but its calibration is weaker. The trajectory experiment improves the BNN's onset construction slightly but does not beat direct logistic.",
            "The BNN is a substantive completed experiment, not a placeholder. Its contribution is ranking, uncertainty decomposition, and posterior trajectory analysis rather than superiority on probability accuracy. No additional architecture search is justified after viewing 2025 results.",
            None,
        ),
        (
            "5", "Are the prediction intervals usable?",
            "Do 80%, 90%, and 95% intervals achieve their intended retrospective coverage?",
            "After point-model settings were frozen, standardized residual quantiles from Q4 were applied separately by method and horizon. Coverage, width, and interval score were evaluated in 2025.",
            "The leading models are close to or slightly above nominal coverage. Averaged over H1/H3/H7, 90% coverage is 92.5% for all-facility Bayesian Ridge, 91.0% for the full BNN, and 90.6% for kNN-10. Raw BNN uncertainty under-covers at longer horizons, so conformal calibration is essential.",
            "The calibrated intervals are useful retrospective uncertainty summaries. They should be attributed to the Bayesian-plus-residual-calibration procedure, not to Bayesian posterior uncertainty alone.",
            figures[3],
        ),
        (
            "6", "How much warning is available?",
            "For each true onset, was an alert issued during the clean eligible period before the event, and how early?",
            "Alert credit begins after the previous deficient episode and ends the day before the new onset. The conservative analysis keeps all 2,466 onsets. The full-warning-window sensitivity retains 2,003 onsets with all seven preceding origins observable.",
            "All-onset detection ranges from 84.2% to 90.0%. Full-window detection ranges from 89.8% to 95.9%. Mean clean lead time changes only slightly and remains about 3.6 days.",
            "Boundary censoring mainly lowers the chance of recording any warning; it has little effect on warning length among detected episodes. Both denominators should remain visible in the paper.",
            figures[4],
        ),
    ]
    for index, section in enumerate(sections):
        story.extend(base.four_part_section(*section[:-1], style, section[-1]))
        story.append(base.PageBreak())

    story.extend([
        base.Paragraph("7. Current interpretation and advisor decisions", style["h1"]),
        base.Paragraph("What the evidence supports", style["h2"]),
        base.Table(
            [[base.Paragraph("Supported", style["card_title_white"]), base.Paragraph("Not supported", style["card_title_white"])],
             [base.Paragraph("Pooled and kNN Bayesian Ridge improve daily probability prediction relative to facility-only fitting.<br/><br/>Direct logistic is the cleanest observed primary onset model.<br/><br/>The full BNN is a completed Bayesian deep-learning analysis with strong ranking and calibrated interval results.<br/><br/>Most complete-window onsets receive an alert about 3.6 days in advance on average.", style["card_body"]),
              base.Paragraph("The full BNN does not improve mean Brier score over pooled Bayesian Ridge.<br/><br/>The trajectory BNN does not beat direct logistic for onset probability.<br/><br/>April-May 2025 is not untouched confirmation.<br/><br/>Retrospective PBJ analysis is not evidence that daily observations are available quickly enough for real-time deployment.", style["card_body"])]],
            colWidths=[3.45 * base.inch, 3.45 * base.inch],
            style=base.TableStyle([("BACKGROUND", (0, 0), (0, 0), base.GREEN), ("BACKGROUND", (1, 0), (1, 0), base.RED), ("BACKGROUND", (0, 1), (0, 1), base.PALE_GREEN), ("BACKGROUND", (1, 1), (1, 1), base.PALE_RED), ("GRID", (0, 0), (-1, -1), 0.6, base.LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 11), ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]),
        ),
        base.Spacer(1, 12),
        base.Paragraph("Recommended paper-level conclusion", style["h2"]),
        base.Table([[base.Paragraph(
            "A statewide retrospective seven-day warning system for new CNA staffing-deficiency onsets is feasible under the assumption that current daily staffing is available at the forecast origin. Information sharing improves Bayesian Ridge probability prediction, but simple pooled Bayesian Ridge and direct logistic models remain at least as accurate as the full Bayesian neural network. The BNN contributes strong ranking and uncertainty analysis without establishing a general accuracy advantage.",
            style["quote"],
        )]], colWidths=[6.95 * base.inch], style=base.TableStyle([("BACKGROUND", (0, 0), (-1, -1), base.PALE_BLUE), ("BOX", (0, 0), (-1, -1), 0.8, base.BLUE), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)])),
        base.Spacer(1, 12),
        base.Paragraph("Three questions for advisor feedback", style["h2"]),
        base.Spacer(1, 4),
        base.Paragraph("1. Should the safe-origin seven-day onset endpoint be the paper's primary outcome, with daily risk as supporting evidence?", style["body"]),
        base.Spacer(1, 2),
        base.Paragraph("2. Should the full BNN be framed as a rigorous secondary Bayesian deep-learning result rather than the proposed winning model?", style["body"]),
        base.Spacer(1, 2),
        base.Paragraph("3. Is the frozen methodology ready for a single untouched later-quarter confirmation after a clean commit and data hash?", style["body"]),
        base.Spacer(1, 8),
        base.Paragraph("Boundaries to preserve", style["h2"]),
        base.Paragraph("The 120-minute measure is a research proxy, not legal compliance. Operational deployment requires timely staffing data. The conservative all-onset and full-window sensitivity results should both be retained. No additional architecture should be selected using the 2025 outcomes.", style["body"]),
    ])
    doc.build(story)
    return path


def main() -> None:
    setup()
    figures = build_figures()
    style = base.styles()
    read_me = build_read_me(style)
    report = build_report(style, figures)
    print(f"Created {read_me}")
    print(f"Created {report}")
    for path in figures:
        print(f"Created {path}")


if __name__ == "__main__":
    main()
