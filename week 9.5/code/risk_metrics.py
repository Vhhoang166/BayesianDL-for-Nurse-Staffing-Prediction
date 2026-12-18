"""Probabilistic, calibration, and alert metrics for staffing-deficiency risk."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


HORIZON_GROUPS = (("overall_h1_h7", None), ("h1", 1), ("h3", 3), ("h7", 7))


def calibration_bins(actual: np.ndarray, probability: np.ndarray, bins: int = 10) -> tuple[pd.DataFrame, float]:
    actual = np.asarray(actual, int)
    probability = np.asarray(probability, float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    labels = np.arange(bins)
    assigned = pd.cut(probability, edges, labels=labels, include_lowest=True, right=True)
    rows = []
    ece = 0.0
    for index in labels:
        mask = np.asarray(assigned == index)
        count = int(mask.sum())
        if count:
            predicted = float(probability[mask].mean())
            observed = float(actual[mask].mean())
            ece += count / len(actual) * abs(predicted - observed)
        else:
            predicted = observed = np.nan
        rows.append(
            {
                "risk_bin": int(index + 1),
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "observations": count,
                "mean_predicted_risk": predicted,
                "observed_event_rate": observed,
            }
        )
    return pd.DataFrame(rows), float(ece)


def probabilistic_metrics(actual: np.ndarray, probability: np.ndarray) -> tuple[dict, pd.DataFrame]:
    actual = np.asarray(actual, float)
    probability = np.asarray(probability, float)
    valid = np.isfinite(actual) & np.isfinite(probability)
    actual = actual[valid].astype(int)
    probability = np.clip(probability[valid], 1e-6, 1 - 1e-6)
    bins, ece = calibration_bins(actual, probability)
    two_classes = np.unique(actual).size == 2
    return {
        "observations": int(len(actual)),
        "events": int(actual.sum()),
        "event_prevalence": float(actual.mean()),
        "brier_score": float(brier_score_loss(actual, probability)),
        "log_loss": float(log_loss(actual, probability, labels=[0, 1])),
        "auroc": float(roc_auc_score(actual, probability)) if two_classes else np.nan,
        "auprc": float(average_precision_score(actual, probability)) if two_classes else np.nan,
        "expected_calibration_error_10bin": ece,
    }, bins


def score_probability_table(
    frame: pd.DataFrame,
    probability_column: str,
    probability_version: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    bin_rows = []
    for (period, method), method_group in frame.groupby(["period", "method"], sort=False):
        for horizon_group, horizon in HORIZON_GROUPS:
            group = method_group if horizon is None else method_group.loc[method_group["horizon"] == horizon]
            metrics, bins = probabilistic_metrics(
                group["actual_below_threshold"].to_numpy(), group[probability_column].to_numpy()
            )
            metric_rows.append(
                {
                    "period": period,
                    "method": method,
                    "probability_version": probability_version,
                    "horizon_group": horizon_group,
                    **metrics,
                }
            )
            bins.insert(0, "horizon_group", horizon_group)
            bins.insert(0, "probability_version", probability_version)
            bins.insert(0, "method", method)
            bins.insert(0, "period", period)
            bin_rows.append(bins)
    return pd.DataFrame(metric_rows), pd.concat(bin_rows, ignore_index=True)


def alert_metrics(actual: np.ndarray, probability: np.ndarray, cutoff: float) -> dict:
    actual = np.asarray(actual, float)
    probability = np.asarray(probability, float)
    valid = np.isfinite(actual) & np.isfinite(probability)
    actual = actual[valid].astype(int)
    alert = probability[valid] >= cutoff
    tp = int(np.sum(alert & (actual == 1)))
    fp = int(np.sum(alert & (actual == 0)))
    tn = int(np.sum(~alert & (actual == 0)))
    fn = int(np.sum(~alert & (actual == 1)))
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    return {
        "observations": int(len(actual)),
        "cutoff": float(cutoff),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "false_alarm_rate": 1.0 - specificity,
        "f1": 2.0 * precision * sensitivity / max(precision + sensitivity, 1e-12),
    }
