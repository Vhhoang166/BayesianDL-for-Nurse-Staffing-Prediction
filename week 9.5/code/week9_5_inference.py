#!/usr/bin/env python3
"""Facility-level paired inference for daily risk and primary new onset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'week 9.5' / 'visualizations'
SEED = 42
BOOTSTRAP_REPETITIONS = 10_000
PERIOD = "Apr-May 2025 frozen retrospective"

DAILY_COMPARISONS = [
    ("All-facility Bayesian Ridge", "Facility-only Bayesian Ridge"),
    ("kNN-10 Bayesian Ridge", "Facility-only Bayesian Ridge"),
    ("Pooled logistic event classifier", "All-facility Bayesian Ridge"),
    ("Bayesian last-layer MLP", "All-facility Bayesian Ridge"),
    ("Full variational Bayesian MLP", "All-facility Bayesian Ridge"),
]

ONSET_COMPARISONS = [
    ("Direct 7-day logistic onset classifier", "All-facility Bayesian Ridge"),
    ("Full variational Bayesian MLP", "Direct 7-day logistic onset classifier"),
    ("Full BNN posterior trajectory simulation", "Direct 7-day logistic onset classifier"),
    ("Pooled logistic event classifier", "All-facility Bayesian Ridge"),
    ("All-facility Bayesian Ridge", "Facility-only Bayesian Ridge"),
]


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def paired_summary(
    wide: pd.DataFrame,
    comparisons: list[tuple[str, str]],
    endpoint: str,
    metric: str,
    negative_favors_candidate: bool,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows = []
    for candidate, reference in comparisons:
        pair = wide[[candidate, reference]].dropna()
        difference = (pair[candidate] - pair[reference]).to_numpy(float)
        sampled = rng.integers(0, len(difference), size=(BOOTSTRAP_REPETITIONS, len(difference)))
        bootstrap = difference[sampled].mean(axis=1)
        try:
            statistic, p_value = wilcoxon(difference, zero_method="wilcox", alternative="two-sided")
        except ValueError:
            statistic, p_value = 0.0, 1.0
        improved = difference < 0.0 if negative_favors_candidate else difference > 0.0
        rows.append(
            {
                "period": PERIOD,
                "endpoint": endpoint,
                "metric": metric,
                "candidate_method": candidate,
                "reference_method": reference,
                "difference_definition": (
                    f"candidate minus reference {metric}; "
                    + ("negative" if negative_favors_candidate else "positive")
                    + " favors candidate"
                ),
                "facilities": len(difference),
                "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
                "mean_paired_difference": float(difference.mean()),
                "bootstrap_95_ci_lower": float(np.quantile(bootstrap, 0.025)),
                "bootstrap_95_ci_upper": float(np.quantile(bootstrap, 0.975)),
                "facilities_improved_fraction": float(np.mean(improved)),
                "facilities_tied_fraction": float(np.mean(difference == 0.0)),
                "wilcoxon_statistic": float(statistic),
                "wilcoxon_p_unadjusted": float(p_value),
            }
        )
    result = pd.DataFrame(rows)
    result["wilcoxon_p_holm_within_family"] = holm_adjust(result["wilcoxon_p_unadjusted"].to_numpy())
    result["holm_significant_0_05"] = (result["wilcoxon_p_holm_within_family"] < 0.05).astype(int)
    return result


def brier_facility_table(
    frame: pd.DataFrame, target_column: str, probability_column: str, endpoint: str
) -> pd.DataFrame:
    valid = frame.dropna(subset=[target_column, probability_column]).copy()
    valid["squared_probability_error"] = (valid[target_column] - valid[probability_column]) ** 2
    result = (
        valid.groupby(["facility_id", "method"], as_index=False)
        .agg(brier_score=("squared_probability_error", "mean"), observations=("squared_probability_error", "size"))
    )
    result.insert(0, "endpoint", endpoint)
    return result


def discrimination_facility_table(daily: pd.DataFrame) -> pd.DataFrame:
    methods = ["Full variational Bayesian MLP", "All-facility Bayesian Ridge"]
    rows = []
    for (facility_id, method), group in daily.loc[daily["method"].isin(methods)].groupby(
        ["facility_id", "method"], sort=False
    ):
        actual = group["actual_below_threshold"].to_numpy(int)
        probability = group["probability_below_threshold_calibrated"].to_numpy(float)
        if np.unique(actual).size < 2:
            continue
        rows.append(
            {
                "facility_id": facility_id,
                "method": method,
                "observations": len(actual),
                "auroc": roc_auc_score(actual, probability),
                "auprc": average_precision_score(actual, probability),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    daily = pd.read_csv(OUT_DIR / "daily_risk_predictions.csv.gz")
    daily = daily.loc[daily["period"] == PERIOD].dropna(
        subset=["actual_below_threshold", "probability_below_threshold_calibrated"]
    )
    daily_facility = brier_facility_table(
        daily,
        "actual_below_threshold",
        "probability_below_threshold_calibrated",
        "daily deficiency risk, H1-H7",
    )
    daily_inference = paired_summary(
        daily_facility.pivot(index="facility_id", columns="method", values="brier_score"),
        DAILY_COMPARISONS,
        "daily deficiency risk, H1-H7",
        "facility Brier score",
        True,
        rng,
    )

    onset = pd.read_csv(OUT_DIR / "origin_early_warning_predictions.csv.gz")
    onset = onset.loc[onset["period"] == PERIOD]
    onset_facility = brier_facility_table(
        onset,
        "new_onset_within_7_days",
        "probability_calibrated",
        "safe-origin new onset within 7 days",
    )
    onset_inference = paired_summary(
        onset_facility.pivot(index="facility_id", columns="method", values="brier_score"),
        ONSET_COMPARISONS,
        "safe-origin new onset within 7 days",
        "facility Brier score",
        True,
        rng,
    )

    discrimination = discrimination_facility_table(daily)
    discrimination_rows = []
    for metric in ["auroc", "auprc"]:
        wide = discrimination.pivot(index="facility_id", columns="method", values=metric)
        discrimination_rows.append(
            paired_summary(
                wide,
                [("Full variational Bayesian MLP", "All-facility Bayesian Ridge")],
                "daily deficiency risk, H1-H7; mean within-facility discrimination",
                metric.upper(),
                False,
                rng,
            )
        )
    discrimination_inference = pd.concat(discrimination_rows, ignore_index=True)
    discrimination_inference["wilcoxon_p_holm_within_family"] = holm_adjust(
        discrimination_inference["wilcoxon_p_unadjusted"].to_numpy()
    )
    discrimination_inference["holm_significant_0_05"] = (
        discrimination_inference["wilcoxon_p_holm_within_family"] < 0.05
    ).astype(int)

    facility = pd.concat([daily_facility, onset_facility], ignore_index=True)
    inference = pd.concat([daily_inference, onset_inference], ignore_index=True)
    facility.to_csv(OUT_DIR / "facility_brier_scores_for_inference.csv", index=False)
    inference.to_csv(OUT_DIR / "facility_paired_inference.csv", index=False)
    onset_inference.to_csv(OUT_DIR / "primary_onset_facility_paired_inference.csv", index=False)
    discrimination.to_csv(OUT_DIR / "facility_discrimination_scores_for_inference.csv", index=False)
    discrimination_inference.to_csv(OUT_DIR / "facility_paired_discrimination_inference.csv", index=False)
    print("Daily Brier inference:\n", daily_inference.to_string(index=False))
    print("\nPrimary-onset Brier inference:\n", onset_inference.to_string(index=False))
    print("\nBNN versus all-facility discrimination inference:\n", discrimination_inference.to_string(index=False))


if __name__ == "__main__":
    main()
