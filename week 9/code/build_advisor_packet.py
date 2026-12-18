#!/usr/bin/env python3
"""Build a concise advisor-facing PDF packet for the Week 8-10 project arc."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ReportLab is supplied by the bundled Codex document runtime, while the local
# scientific Python installation supplies pandas and matplotlib.
sys.path.append(
    "/Users/tam1611/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/lib/python3.12/site-packages"
)
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'week 9' / 'documents' / "advisor_packet"
FIG_DIR = OUT_DIR / "02_Key_Figures"
W9 = ROOT / 'week 9' / 'visualizations'
W9_5 = ROOT / 'week 9.5' / 'visualizations'

NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#2F6B9A")
TEAL = colors.HexColor("#2A7F7F")
GREEN = colors.HexColor("#3D7A57")
ORANGE = colors.HexColor("#D27A2C")
RED = colors.HexColor("#B84A3A")
INK = colors.HexColor("#23313D")
MUTED = colors.HexColor("#5E6B75")
PALE_BLUE = colors.HexColor("#EAF2F8")
PALE_GREEN = colors.HexColor("#EDF6F1")
PALE_ORANGE = colors.HexColor("#FBF1E7")
PALE_RED = colors.HexColor("#F9ECE9")
LIGHT = colors.HexColor("#F5F7F9")
LINE = colors.HexColor("#D5DCE2")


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


def overall_rows(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    return data.loc[data["horizon_group"].eq("overall_h1_h7")].copy()


def save_figure(fig: plt.Figure, filename: str) -> Path:
    path = FIG_DIR / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def build_figures() -> list[Path]:
    figure_paths: list[Path] = []

    q4 = overall_rows(W9 / "rolling_origin_2024" / "aggregate_metrics.csv")
    q4_names = {
        "All-facility normalized Bayesian Ridge": "All-facility pooling",
        "Random matched-size peers": "Matched random peers",
        "Nearest-neighbor normalized Bayesian Ridge k=10": "kNN-10 peers",
        "Same-cluster normalized Bayesian Ridge c=20": "Same cluster",
        "Facility-only Bayesian Ridge": "Facility only",
    }
    q4 = q4.loc[q4["method"].isin(q4_names)].copy()
    q4["label"] = q4["method"].map(q4_names)
    q4 = q4.sort_values("mean_rmse")
    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    palette = ["#2F6B9A" if label in {"All-facility pooling", "Matched random peers"} else "#91A5B5" for label in q4["label"]]
    bars = ax.barh(q4["label"], q4["mean_rmse"], color=palette)
    ax.invert_yaxis()
    ax.set_xlim(11.5, 14.3)
    ax.set_xlabel("Mean facility RMSE in Q4 2024 (lower is better)")
    ax.set_title(
        "Pooling improves Q4 forecasts, but similarity-based peer selection adds little beyond extra data.",
        loc="left",
        pad=14,
        fontweight="bold",
    )
    for bar, value in zip(bars, q4["mean_rmse"]):
        ax.text(value + 0.035, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=10)
    ax.grid(axis="x", alpha=0.18)
    fig.text(
        0.01,
        0.01,
        "64 prespecified facilities; leakage-safe rolling origins; H1-H7 combined. Matched random peers used the exact same peer count as same-cluster sharing.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    figure_paths.append(save_figure(fig, "01_pooling_helps_but_similarity_adds_little.png"))

    statewide = pd.read_csv(W9 / "statewide_2025" / "paired_comparisons.csv")
    names = {
        "Nearest-neighbor normalized Bayesian Ridge k=10": "kNN-10",
        "Same-cluster normalized Bayesian Ridge c=20": "Same cluster",
        "All-facility normalized Bayesian Ridge": "All-facility",
    }
    statewide = statewide.loc[
        statewide["method"].isin(names)
        & statewide["reference"].eq("Facility-only Bayesian Ridge")
    ].copy()
    statewide["label"] = statewide["method"].map(names)
    statewide = statewide.sort_values("mean_rmse_difference")
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 5.3))
    x = np.arange(len(statewide))
    axes[0].bar(x, statewide["mean_rmse_difference"], color=["#2A7F7F", "#6D8FA8", "#91A5B5"])
    axes[0].axhline(0, color="#333333", linewidth=1)
    axes[0].set_xticks(x, statewide["label"], rotation=15, ha="right")
    axes[0].set_ylabel("Mean RMSE difference vs facility only")
    axes[0].set_title("Average effect is near zero", fontweight="bold")
    for i, value in enumerate(statewide["mean_rmse_difference"]):
        axes[0].text(i, value - 0.012 if value < 0 else value + 0.005, f"{value:+.3f}", ha="center", va="top" if value < 0 else "bottom")
    axes[1].bar(x, statewide["percent_facilities_improved"], color=["#2A7F7F", "#6D8FA8", "#91A5B5"])
    axes[1].axhline(50, color="#333333", linestyle="--", linewidth=1)
    axes[1].set_xticks(x, statewide["label"], rotation=15, ha="right")
    axes[1].set_ylabel("Facilities improved (%)")
    axes[1].set_ylim(0, 60)
    axes[1].set_title("Benefits are not widespread", fontweight="bold")
    for i, value in enumerate(statewide["percent_facilities_improved"]):
        axes[1].text(i, value + 1.2, f"{value:.1f}%", ha="center")
    fig.suptitle(
        "The large development gain does not generalize as a broad statewide CNA advantage.",
        x=0.02,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.01,
        "Frozen April-May 2025 retrospective evaluation across 667 facilities. Negative RMSE differences favor sharing; intervals include zero for all three rules.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    figure_paths.append(save_figure(fig, "02_statewide_cna_gain_is_small_and_heterogeneous.png"))

    q4_methods = overall_rows(W9 / "rolling_origin_2024" / "aggregate_metrics.csv")
    state_methods = overall_rows(W9 / "statewide_2025" / "aggregate_point_metrics.csv")
    model_names = {
        "Facility-only Random Forest": "Random Forest",
        "Facility-only MLP": "Standard MLP",
        "Peer-informed MLP using Nearest-neighbor normalized Bayesian Ridge k=10": "Peer-informed MLP",
    }
    q4_methods = q4_methods.loc[q4_methods["method"].isin(model_names)].copy()
    state_methods = state_methods.loc[state_methods["method"].isin(model_names)].copy()
    q4_values = q4_methods.set_index(q4_methods["method"].map(model_names))["mean_rmse"]
    state_values = state_methods.set_index(state_methods["method"].map(model_names))["mean_rmse"]
    order = ["Random Forest", "Standard MLP", "Peer-informed MLP"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.2))
    colors_neural = ["#6D8FA8", "#2F6B9A", "#B84A3A"]
    for ax, values, title in [
        (axes[0], q4_values, "Q4 2024 development"),
        (axes[1], state_values, "April-May 2025 statewide"),
    ]:
        bars = ax.bar(order, [values[name] for name in order], color=colors_neural)
        ax.set_ylabel("Mean facility RMSE")
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.18)
        for bar, name in zip(bars, order):
            value = values[name]
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.25, f"{value:.3f}", ha="center", fontsize=9)
    fig.suptitle(
        "The peer-informed MLP adds complexity without improving forecast accuracy.",
        x=0.02,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.01,
        "The peer model is worse than the standard MLP and Random Forest in both the 64-facility development portfolio and 667-facility retrospective run.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    figure_paths.append(save_figure(fig, "03_peer_mlp_complexity_does_not_improve_accuracy.png"))

    risk = pd.read_csv(W9_5 / "probabilistic_model_metrics.csv")
    risk = risk.loc[
        risk["period"].eq("Apr-May 2025 frozen retrospective")
        & risk["probability_version"].eq("q4_platt_calibrated")
        & risk["horizon_group"].eq("overall_h1_h7")
    ].copy()
    risk_names = {
        "All-facility Bayesian Ridge": "All-facility BR",
        "Full variational Bayesian MLP": "Full BNN",
        "Pooled logistic event classifier": "Pooled logistic",
        "kNN-10 Bayesian Ridge": "kNN-10 BR",
        "Facility-only Bayesian Ridge": "Facility-only BR",
    }
    risk = risk.loc[risk["method"].isin(risk_names)].copy()
    risk["label"] = risk["method"].map(risk_names)
    risk = risk.sort_values("brier_score")
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    bar_colors = ["#2F6B9A" if label == "All-facility BR" else "#2A7F7F" if label == "Full BNN" else "#91A5B5" for label in risk["label"]]
    bars = ax.barh(risk["label"], risk["brier_score"], color=bar_colors)
    ax.invert_yaxis()
    ax.set_xlim(0.065, 0.102)
    ax.set_xlabel("Brier score for daily staffing-deficiency probability (lower is better)")
    ax.set_title(
        "A simple pooled Bayesian Ridge matches or beats the neural models on probability accuracy.",
        loc="left",
        pad=14,
        fontweight="bold",
    )
    for bar, value in zip(bars, risk["brier_score"]):
        ax.text(value + 0.0005, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center")
    ax.grid(axis="x", alpha=0.18)
    fig.text(
        0.01,
        0.01,
        "Week 9.5 Q4-calibrated retrospective evaluation, 667 facilities. The full BNN ranks events well, but does not improve mean Brier score over pooled Bayesian Ridge.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    figure_paths.append(save_figure(fig, "04_simple_pooled_model_leads_probability_accuracy.png"))

    alerts = pd.read_csv(W9_5 / "alert_metrics.csv")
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
    bars1 = ax.bar(x - width / 2, all_values, width, color="#91A5B5", label="All observed onsets")
    bars2 = ax.bar(x + width / 2, full_values, width, color="#2A7F7F", label="Complete warning window")
    ax.set_ylim(75, 100)
    ax.set_xticks(x, alerts["label"])
    ax.set_ylabel("Episode-specific onsets detected (%)")
    ax.set_title(
        "Most new staffing-deficiency episodes are flagged when a full seven-day warning window is observable.",
        loc="left",
        pad=14,
        fontweight="bold",
    )
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.18)
    for bars in [bars1, bars2]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.1f}%", ha="center", fontsize=9)
    fig.text(
        0.01,
        0.01,
        "Conservative denominator: 2,466 onsets. Complete-window sensitivity: 2,003 onsets after excluding 246 left-boundary and 217 right-boundary cases. Mean warning lead is about 3.6 days.",
        fontsize=8.5,
        color="#5E6B75",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    figure_paths.append(save_figure(fig, "05_full_window_supports_high_early_warning_detection.png"))

    return figure_paths


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=29,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=10,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11.5,
            leading=16,
            textColor=MUTED,
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            textColor=NAVY,
            spaceBefore=5,
            spaceAfter=9,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=BLUE,
            spaceBefore=5,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.6,
            leading=13.4,
            textColor=INK,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10.5,
            textColor=MUTED,
        ),
        "card_title": ParagraphStyle(
            "CardTitle",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10.2,
            leading=12.5,
            textColor=NAVY,
            spaceAfter=3,
        ),
        "card_body": ParagraphStyle(
            "CardBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=11.5,
            textColor=INK,
        ),
        "quote": ParagraphStyle(
            "Quote",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=15.5,
            textColor=NAVY,
            leftIndent=8,
            rightIndent=8,
        ),
        "question": ParagraphStyle(
            "Question",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=NAVY,
        ),
        "center": ParagraphStyle(
            "Center",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "center_white": ParagraphStyle(
            "CenterWhite",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "card_title_white": ParagraphStyle(
            "CardTitleWhite",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10.2,
            leading=12.5,
            textColor=colors.white,
        ),
    }


class AccentLine(Flowable):
    def __init__(self, width: float, color: colors.Color = TEAL, height: float = 4):
        super().__init__()
        self.width = width
        self.height = height
        self.color = color

    def draw(self) -> None:
        self.canv.setFillColor(self.color)
        self.canv.roundRect(0, 0, self.width, self.height, 2, fill=1, stroke=0)


def card(
    title: str,
    body: str,
    style: dict[str, ParagraphStyle],
    background=LIGHT,
    width: float = 3.35 * inch,
) -> Table:
    content = [Paragraph(title, style["card_title"]), Paragraph(body, style["card_body"])]
    table = Table([[content]], colWidths=[width])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), background),
                ("BOX", (0, 0), (-1, -1), 0.7, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 11),
                ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return table


def four_part_section(
    number: str,
    title: str,
    asked: str,
    did: str,
    found: str,
    means: str,
    style: dict[str, ParagraphStyle],
    figure: Path | None = None,
) -> list:
    flow: list = [Paragraph(f"{number}. {title}", style["h1"])]
    rows = [
        [card("What we asked", asked, style, PALE_BLUE), card("What we did", did, style, LIGHT)],
        [card("What we found", found, style, PALE_GREEN), card("What it means", means, style, PALE_ORANGE)],
    ]
    table = Table(rows, colWidths=[3.45 * inch, 3.45 * inch], hAlign="LEFT")
    table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    flow.extend([table, Spacer(1, 8)])
    if figure is not None:
        img = Image(str(figure), width=6.9 * inch, height=3.95 * inch)
        flow.extend([img, Spacer(1, 4)])
    return flow


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.line(0.6 * inch, 0.48 * inch, 7.9 * inch, 0.48 * inch)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.6 * inch, 0.30 * inch, "Undergraduate research advisor packet | Retrospective evidence, not untouched confirmation")
    canvas.drawRightString(7.9 * inch, 0.30 * inch, f"Page {doc.page}")
    canvas.restoreState()


def document(path: Path, title: str) -> BaseDocTemplate:
    doc = BaseDocTemplate(
        str(path),
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.62 * inch,
        title=title,
        author="Undergraduate research project",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=frame, onPage=footer)])
    return doc


def build_read_me(style: dict[str, ParagraphStyle]) -> Path:
    path = OUT_DIR / "00_READ_ME_FIRST.pdf"
    doc = document(path, "Read Me First - Bayesian Forecasting for Nursing-Home Staffing")
    story: list = [
        Paragraph("Bayesian Forecasting for Nursing-Home Staffing", style["title"]),
        Paragraph("Advisor briefing: what changed from Week 8 to Week 9.5, what the evidence now supports, and where guidance is needed", style["subtitle"]),
        AccentLine(7.25 * inch, TEAL),
        Spacer(1, 10),
        Paragraph("Research question", style["h1"]),
        Paragraph(
            "Can information from other nursing homes improve facility-level CNA staffing forecasts, and can those forecasts support a credible warning of a new staffing-deficiency episode during the next seven days?",
            style["quote"],
        ),
        Spacer(1, 8),
        Paragraph("How the project changed", style["h1"]),
    ]
    timeline = Table(
        [[
            card("Week 8 - Build the forecasting scaffold", "Started with one facility, then eight. Added local, pooled, peer, tree, Bayesian Ridge, and preliminary neural comparisons. Main lesson: the pipeline worked, but cluster-specific value was not established.", style, PALE_BLUE, 2.24 * inch),
            card("Week 9 - Test information sharing fairly", "Moved to leakage-safe rolling-origin H1/H3/H7 forecasts, 64 prespecified development targets, matched random controls, and 667-facility statewide evaluation. Added the peer-informed MLP.", style, PALE_GREEN, 2.24 * inch),
            card("Week 9.5 - Define a true early-warning target", "Reframed the outcome as a new drop below the 120-minute CNA benchmark within seven days among currently safe facilities. Added calibrated probabilities, lead time, intervals, and a full variational BNN.", style, PALE_ORANGE, 2.24 * inch),
        ]],
        colWidths=[2.32 * inch, 2.32 * inch, 2.32 * inch],
    )
    timeline.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 7)]))
    story.extend([timeline, Spacer(1, 10), Paragraph("Five results to remember", style["h1"])])
    findings = [
        ("1", "Q4 pooling helped, but the similarity rule did not explain the gain.", "All-facility Bayesian Ridge RMSE was 11.919 versus 13.901 facility-only. Matched random peers were essentially tied at 11.931 and beat same-cluster sharing."),
        ("2", "The statewide CNA advantage was small and heterogeneous.", "kNN-10 ranked first at RMSE 8.822 versus 8.918 facility-only, but the interval crossed zero and only 332 of 667 facilities improved."),
        ("3", "The peer-informed MLP did not add value.", "Statewide RMSE was 11.111, worse than the standard MLP at 9.643 and Random Forest at 9.730."),
        ("4", "Simple pooled probability models remained strongest in Week 9.5.", "All-facility Bayesian Ridge had the best daily-risk Brier score, 0.07384. The full BNN was close at 0.07433 and ranked events well, but did not improve probability accuracy."),
        ("5", "The early-warning signal is operationally meaningful but retrospective.", "For onsets with a complete warning opportunity, detection ranged from 89.8% to 95.9%, with mean lead time about 3.6 days."),
    ]
    rows = []
    for num, headline, detail in findings:
        badge = Table([[Paragraph(num, style["center_white"])]], colWidths=[0.35 * inch], rowHeights=[0.35 * inch])
        badge.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("TEXTCOLOR", (0, 0), (-1, -1), colors.white), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        text = [Paragraph(headline, style["card_title"]), Paragraph(detail, style["card_body"])]
        rows.append([badge, text])
    findings_table = Table(rows, colWidths=[0.48 * inch, 6.55 * inch], rowHeights=[0.63 * inch] * len(rows))
    findings_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -2), 0.4, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    story.extend([findings_table, PageBreak(), Paragraph("Current conclusion", style["h1"])])
    conclusion = Table(
        [[Paragraph(
            "The strongest contribution is a controlled study of information sharing and negative transfer. Pooling can improve a weak facility-only fit, but the current similarity rules and peer-informed neural architecture do not consistently add value beyond normalized pooled data. For early warning, simple pooled Bayesian Ridge and direct logistic models remain highly competitive with the full Bayesian neural network.",
            style["quote"],
        )]],
        colWidths=[7.05 * inch],
    )
    conclusion.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PALE_GREEN), ("BOX", (0, 0), (-1, -1), 0.8, GREEN), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    story.extend([conclusion, Spacer(1, 12), Paragraph("Three questions for advisor feedback", style["h1"]), Paragraph("These are decisions about framing and confirmation, not requests for another model search.", style["subtitle"])])
    questions = [
        ("1", "What should be the paper's primary framing?", "Should the paper lead with information sharing and negative transfer, with early warning as the application, or lead with the seven-day early-warning system and use Week 9 as the model-development evidence?"),
        ("2", "What comparison should anchor the main claim?", "Is the cleanest primary comparison pooled Bayesian Ridge versus facility-only Bayesian Ridge, while the full BNN is presented as an important but non-winning Bayesian deep-learning test?"),
        ("3", "Is the project ready to freeze for untouched confirmation?", "After a clean scoped commit and data hash, should the predefined later quarter be evaluated once with no changes to thresholds, models, calibration, seeds, or peer rules?"),
    ]
    for num, question, detail in questions:
        block = Table(
            [[Paragraph(num, style["center"]), [Paragraph(question, style["question"]), Spacer(1, 4), Paragraph(detail, style["body"])]]],
            colWidths=[0.55 * inch, 6.45 * inch],
        )
        block.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), [PALE_BLUE, PALE_GREEN, PALE_ORANGE][int(num)-1]), ("BOX", (0, 0), (-1, -1), 0.7, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12)]))
        story.extend([block, Spacer(1, 13)])
    doc.build(story)
    return path


def build_advisor_report(style: dict[str, ParagraphStyle], figures: list[Path]) -> Path:
    path = OUT_DIR / "01_Advisor_Report.pdf"
    doc = document(path, "Advisor Report - Bayesian Forecasting for Nursing-Home Staffing")
    story: list = [
        Paragraph("Advisor Report", style["title"]),
        Paragraph("Bayesian forecasting and seven-day early warning for nursing-home CNA staffing", style["subtitle"]),
        AccentLine(7.25 * inch, TEAL),
        Spacer(1, 14),
        Table(
            [[Paragraph("Project status", style["card_title"]), Paragraph("Week 9.5 model development complete; retrospective evidence ready for advisor review", style["card_body"])],
             [Paragraph("Primary population", style["card_title"]), Paragraph("667 eligible Florida nursing homes in the statewide CNA evaluation", style["card_body"])],
             [Paragraph("Primary current endpoint", style["card_title"]), Paragraph("New CNA staffing-deficiency onset within seven days among facilities currently at or above 120 minutes per resident-day", style["card_body"])],
             [Paragraph("Confirmation status", style["card_title"]), Paragraph("Not yet run; requires clean commit, frozen configuration, hashed later-quarter data, and one-time evaluation", style["card_body"])]],
            colWidths=[1.5 * inch, 5.5 * inch],
            style=TableStyle([("BACKGROUND", (0, 0), (0, -1), PALE_BLUE), ("GRID", (0, 0), (-1, -1), 0.5, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]),
        ),
        Spacer(1, 14),
        Paragraph("Executive interpretation", style["h1"]),
        Paragraph(
            "The project began as a clustering-to-forecasting pilot and is now a controlled statewide retrospective study. Week 9 shows that normalized information sharing can improve a weak facility-only Bayesian Ridge fit, but current similarity-guided peer selection adds little beyond the amount of pooled data and does not generalize as a broad CNA advantage. The peer-informed MLP consistently underperforms. Week 9.5 then reframes the application as a seven-day warning of a new staffing-deficiency onset. Simple pooled Bayesian Ridge and direct logistic models remain the strongest probability models; the full BNN contributes ranking and uncertainty analysis but is not the accuracy winner.",
            style["body"],
        ),
        Spacer(1, 10),
        Paragraph("How to read this report", style["h1"]),
        Paragraph("Every section follows the same sequence: What we asked, What we did, What we found, and What it means. Technical inventories and configuration listings are intentionally omitted.", style["body"]),
        PageBreak(),
    ]

    story.extend(
        four_part_section(
            "1",
            "From forecasting pilot to controlled study",
            "Could staffing clusters support useful forecasts for an individual nursing home?",
            "Week 8 built a recursive forecasting and uncertainty scaffold for one facility and then an eight-facility diagnostic portfolio. It separated preforecast peers from retrospective cluster context and compared local, pooled, random-peer, tree, Bayesian Ridge, and MC-dropout models.",
            "The pipeline could forecast and score uncertainty, but the result depended strongly on the selected stable facility. In the eight-facility extension, facility-only Bayesian Ridge had the best average point accuracy. Peer and cluster pooling were not broadly superior.",
            "Week 8 established feasibility, not a model claim. It also exposed the key scientific requirement for Week 9: peer selection had to be tested against all-facility pooling and same-size random controls across a larger, prespecified portfolio.",
            style,
        )
    )
    story.extend([
        Spacer(1, 8),
        Paragraph("Project evolution", style["h2"]),
        Table(
            [[Paragraph("Week 8", style["center_white"]), Paragraph("Week 9", style["center_white"]), Paragraph("Week 9.5", style["center_white"])],
             [Paragraph("Forecasting scaffold<br/>1 then 8 facilities<br/>Cluster value unresolved", style["card_body"]), Paragraph("Leakage-safe H1/H3/H7<br/>64 development targets<br/>667 statewide facilities", style["card_body"]), Paragraph("New-onset risk within 7 days<br/>Calibrated alerts and intervals<br/>Full variational BNN", style["card_body"])]],
            colWidths=[2.3 * inch, 2.3 * inch, 2.3 * inch],
            style=TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("BACKGROUND", (0, 1), (0, 1), PALE_BLUE), ("BACKGROUND", (1, 1), (1, 1), PALE_GREEN), ("BACKGROUND", (2, 1), (2, 1), PALE_ORANGE), ("GRID", (0, 0), (-1, -1), 0.6, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]),
        ),
        PageBreak(),
    ])

    story.extend(
        four_part_section(
            "2",
            "Week 9 development test: does sharing help?",
            "Does borrowing historical data from other facilities improve H1, H3, and H7 CNA forecasts, and does similarity-based selection outperform generic sharing?",
            "A 64-facility portfolio was selected without using forecast-period outcomes. Models trained on Jan-Jun 2024, peer similarity used Jul-Sep only, and Q4 was evaluated with rolling origins. Facility-only, all-facility, same-cluster, kNN, and exact size-matched random peers were compared under facility-specific normalization.",
            "All-facility Bayesian Ridge reduced mean RMSE from 13.901 to 11.919. kNN-10 and same-cluster sharing also improved over facility-only. However, matched random peers achieved 11.931, essentially tying all-facility pooling and outperforming same-cluster sharing.",
            "Adding normalized data clearly helped this development portfolio. The current similarity rule did not explain that gain. The strongest Week 9 result is therefore about information quantity and normalization, not proof that clustering finds uniquely useful peers.",
            style,
            figures[0],
        )
    )
    story.append(PageBreak())

    story.extend(
        four_part_section(
            "3",
            "Week 9 statewide transport: does the Q4 result generalize?",
            "After freezing the Q4 choices, do the same sharing rules improve forecasts across nearly all eligible Florida nursing homes?",
            "The fixed specification was refit through March 2025 and evaluated retrospectively in April-May across 667 CNA facilities. No 2025 outcome changed k, cluster count, normalization, architecture, similarity weights, or seed.",
            "kNN-10 ranked first with RMSE 8.822 versus 8.918 facility-only, a mean difference of -0.096. The bootstrap interval was [-0.192, 0.002], only 332 of 667 facilities improved, and the adjusted p-value was 0.580. All-facility and same-cluster differences were even closer to zero.",
            "The development gain does not transport as a broad statewide CNA effect. Sharing creates positive transfer for some facilities and negative transfer for others. A universal similarity-sharing rule is not supported by these results.",
            style,
            figures[1],
        )
    )
    story.append(PageBreak())

    story.extend(
        four_part_section(
            "4",
            "Does deep learning or peer fusion add value?",
            "Does a standard MLP improve over strong classical models, and does explicit similarity-weighted peer fusion add further value?",
            "The standard MLP used the same lag, rolling, calendar, and trend inputs as the classical models. The peer-informed architecture encoded target and peer features separately, aggregated peers with historical similarity weights, fused both representations, and predicted only the target facility.",
            "In Q4, peer-informed MLP RMSE was 19.126 versus 15.041 for the standard MLP and 13.160 for Random Forest. Statewide, it was 11.111 versus 9.643 and 9.730. Its Q4 disadvantage grew from 2.953 RMSE at H1 to 5.115 at H7.",
            "The architecture was implemented and tested correctly, but it does not improve forecasting. This is a useful negative result: additional neural complexity and explicit peer fusion do not create value merely because peer information is available.",
            style,
            figures[2],
        )
    )
    story.append(PageBreak())

    story.extend(
        four_part_section(
            "5",
            "Week 9.5: can forecasts become a true early-warning system?",
            "Among facilities currently at or above the 120-minute CNA benchmark, what is the probability of a new deficiency onset in the next seven days?",
            "Week 9.5 retained leakage control but changed the estimand. It used safe forecast origins, a known prior-day state, direct seven-day classifiers, horizon-union models, Q4 Platt calibration, frozen alert cutoffs, conformal intervals, episode-specific lead time, and a full variational BNN with posterior trajectories.",
            "All-facility Bayesian Ridge had the best daily-risk Brier score at 0.07384. The full BNN was close at 0.07433 and had the highest pooled ranking metrics, but weaker calibration. For the primary onset endpoint, direct logistic had the best observed Brier score, 0.12475, with only a small and statistically uncertain advantage over the pooled Bayesian Ridge union.",
            "The early-warning task is now well defined and clinically clearer. Simple models remain highly competitive. The BNN is a substantive Bayesian deep-learning experiment, but its value lies in ranking, posterior analysis, and calibrated intervals rather than a point-accuracy win.",
            style,
            figures[3],
        )
    )
    story.append(PageBreak())

    story.extend(
        four_part_section(
            "6",
            "How much warning is available?",
            "When a new deficiency episode begins, was at least one alert issued during the eligible clean window before that onset?",
            "Alert credit was restricted to the period after the previous deficient episode and before the new onset. The conservative analysis retains all 2,466 observed onsets. A separate sensitivity keeps the 2,003 onsets with every origin from day -7 through day -1 observable.",
            "All-onset detection is 84.2% for direct logistic, 88.2% for all-facility Bayesian Ridge union, 88.8% for BNN trajectories, and 90.0% for the full BNN union. In the complete-window analysis, these rise to 89.8%, 94.2%, 94.9%, and 95.9%. Mean clean lead time is about 3.6 days.",
            "Boundary censoring changes detection more than lead time. Both denominators should remain visible: the all-onset result is conservative, while the complete-window result describes performance when a full warning opportunity exists.",
            style,
            figures[4],
        )
    )
    story.append(PageBreak())

    story.extend([
        Paragraph("7. Current interpretation and advisor decisions", style["h1"]),
        Paragraph("What the evidence supports", style["h2"]),
        Table(
            [[Paragraph("Supported", style["card_title_white"]), Paragraph("Not supported", style["card_title_white"])],
             [Paragraph("Within Bayesian Ridge, pooled and kNN fitting improve daily probability prediction relative to facility-only fitting.<br/><br/>Normalized pooling can improve Q4 point forecasts.<br/><br/>The early-warning endpoint can detect many new episodes several days in advance retrospectively.<br/><br/>The full BNN was genuinely tested with posterior weights, aleatoric uncertainty, Monte Carlo checks, trajectories, and calibrated intervals.", style["card_body"]),
              Paragraph("Similarity-based peer selection is not proven superior to all-facility or matched-random sharing.<br/><br/>The peer-informed MLP is not an accuracy improvement.<br/><br/>The full BNN is not superior on mean probability accuracy.<br/><br/>April-May 2025 is not untouched confirmation or evidence of real-time deployment performance.", style["card_body"])]],
            colWidths=[3.45 * inch, 3.45 * inch],
            style=TableStyle([("BACKGROUND", (0, 0), (0, 0), GREEN), ("BACKGROUND", (1, 0), (1, 0), RED), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("BACKGROUND", (0, 1), (0, 1), PALE_GREEN), ("BACKGROUND", (1, 1), (1, 1), PALE_RED), ("GRID", (0, 0), (-1, -1), 0.6, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 11), ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]),
        ),
        Spacer(1, 12),
        Paragraph("Recommended paper-level conclusion", style["h2"]),
        Table([[Paragraph(
            "This project provides a controlled evaluation of information sharing for nursing-home staffing forecasts. Generic pooled information can improve weak facility-only fits, but current similarity-guided peer rules and peer-informed deep learning do not consistently add value. A carefully calibrated seven-day onset warning system is feasible retrospectively, and simple pooled Bayesian or logistic models remain at least as useful as the full Bayesian neural model.",
            style["quote"],
        )]], colWidths=[6.95 * inch], style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), PALE_BLUE), ("BOX", (0, 0), (-1, -1), 0.8, BLUE), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)])),
        Spacer(1, 12),
        Paragraph("Three questions for advisor feedback", style["h2"]),
        Spacer(1, 4),
        Paragraph("1. Should the paper lead with information sharing and negative transfer, or with the seven-day early-warning application?", style["body"]),
        Spacer(1, 2),
        Paragraph("2. Should pooled Bayesian Ridge versus facility-only Bayesian Ridge anchor the primary claim, with the BNN presented as a rigorous secondary Bayesian deep-learning test?", style["body"]),
        Spacer(1, 2),
        Paragraph("3. Is the study ready to freeze for one untouched later-quarter confirmation after the worktree, configuration, seed, data hash, and analysis plan are sealed?", style["body"]),
        Spacer(1, 10),
        Paragraph("Boundaries to preserve", style["h2"]),
        Paragraph("The 120-minute endpoint is a CNA-only PBJ research proxy and not a legal-compliance determination. The current evaluation assumes daily staffing observations are available at the forecast origin; operational use would require timely data access. No additional architecture should be selected after viewing 2025 results.", style["body"]),
        Spacer(1, 10),
        Paragraph("Evidence sources", style["h2"]),
        Paragraph("Week 8 single-facility and eight-facility reports; Week 9 master report and rolling-origin/statewide result tables; Week 9.5 main report, probabilistic metrics, onset metrics, alert metrics, and 41-check reproducibility audit.", style["small"]),
    ])
    doc.build(story)
    return path


def main() -> None:
    setup()
    figure_paths = build_figures()
    style = styles()
    read_me = build_read_me(style)
    report = build_advisor_report(style, figure_paths)
    print(f"Created {read_me}")
    print(f"Created {report}")
    for path in figure_paths:
        print(f"Created {path}")


if __name__ == "__main__":
    main()
