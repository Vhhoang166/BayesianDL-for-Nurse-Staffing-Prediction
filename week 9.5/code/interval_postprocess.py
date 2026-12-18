#!/usr/bin/env python3
"""Calibrate 80/90/95% predictive intervals on Q4 and evaluate them in 2025."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'week 9.5' / 'visualizations'
LEVELS = (0.80, 0.90, 0.95)


def finite_sample_quantile(values: np.ndarray, coverage: float) -> float:
    values = np.sort(np.asarray(values, float))
    rank = min(len(values), math.ceil((len(values) + 1) * coverage))
    return float(values[rank - 1])


def interval_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    score = upper - lower
    score += (2.0 / alpha) * (lower - actual) * (actual < lower)
    score += (2.0 / alpha) * (actual - upper) * (actual > upper)
    return float(np.mean(score))


def main() -> None:
    daily = pd.read_csv(OUT_DIR / "daily_risk_predictions.csv.gz")
    regression = daily.dropna(subset=["predicted_mean", "predicted_std", "actual_staffing"]).copy()
    q4 = regression.loc[regression["period"] == "Q4 2024 development"].copy()
    q4["standardized_absolute_error"] = (
        (q4["actual_staffing"] - q4["predicted_mean"]).abs() / q4["predicted_std"].clip(lower=1e-6)
    )
    factor_rows = []
    for (method, horizon), group in q4.groupby(["method", "horizon"]):
        values = group["standardized_absolute_error"].dropna().to_numpy()
        for level in LEVELS:
            factor_rows.append(
                {
                    "method": method,
                    "horizon": int(horizon),
                    "interval_level": level,
                    "q4_rows": len(values),
                    "q4_standardized_residual_quantile": finite_sample_quantile(values, level),
                }
            )
    factors = pd.DataFrame(factor_rows)
    lookup = factors.set_index(["method", "horizon", "interval_level"])[
        "q4_standardized_residual_quantile"
    ]

    metric_rows = []
    for (period, method, horizon), group in regression.groupby(["period", "method", "horizon"], sort=False):
        actual = group["actual_staffing"].to_numpy(float)
        mean = group["predicted_mean"].to_numpy(float)
        std = group["predicted_std"].to_numpy(float)
        for level in LEVELS:
            for version, multiplier in [
                ("raw_gaussian", float(norm.ppf(0.5 + level / 2.0))),
                ("q4_standardized_residual_conformal", float(lookup.loc[(method, horizon, level)])),
            ]:
                lower = np.maximum(0.0, mean - multiplier * std)
                upper = mean + multiplier * std
                metric_rows.append(
                    {
                        "period": period,
                        "method": method,
                        "horizon": int(horizon),
                        "interval_version": version,
                        "interval_level": level,
                        "observations": len(actual),
                        "coverage": float(np.mean((actual >= lower) & (actual <= upper))),
                        "mean_width": float(np.mean(upper - lower)),
                        "interval_score": interval_score(actual, lower, upper, 1.0 - level),
                    }
                )
    metrics = pd.DataFrame(metric_rows)
    factors.to_csv(OUT_DIR / "q4_interval_scale_factors.csv", index=False)
    metrics.to_csv(OUT_DIR / "predictive_interval_metrics.csv", index=False)
    print("Q4-scaled predictive interval metrics complete.")


if __name__ == "__main__":
    main()
