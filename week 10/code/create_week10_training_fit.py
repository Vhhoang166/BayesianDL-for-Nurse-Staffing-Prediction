#!/usr/bin/env python3
"""Recreate training fits from recorded settings without changing Q4 forecasts."""

from pathlib import Path
from datetime import datetime, timezone
import json
import sys
import importlib.metadata

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from src.week10_diagnostics import DIAGNOSTIC_MODELS, refit_recorded_model, training_fit_rows
from src.week10_data import load_2024, complete_series
from src.week10_features import feature_vector
from src.week10_validation import sha256


def main() -> None:
    out = ROOT / 'week 10' / 'visualizations'
    daily = pd.read_csv(out / "week10_selected_daily_outcomes.csv", dtype={"PROVNUM": str}, parse_dates=["date"])
    # Recompute the staffing ratio at source precision, just as the forecast
    # runner did. CSV round-tripping can change tree splits/optimizer paths.
    raw = load_2024(ROOT / "dataset")
    params = pd.read_csv(out / "week10_selected_hyperparameters.csv", dtype={"facility": str})
    predictions = pd.read_csv(out / "week10_predictions.csv", dtype={"facility": str}, parse_dates=["forecast_origin"])
    rows, audit = [], []
    for facility, group in daily.groupby("PROVNUM"):
        print(f"Training diagnostic: {facility}", flush=True)
        series = complete_series(raw, facility)
        values = series.loc[:"2024-09-30"].to_numpy(float)
        models = {}
        for name in DIAGNOSTIC_MODELS:
            record = params.loc[params.facility.eq(facility) & params.model.eq(name)].iloc[0]
            fitted = refit_recorded_model(record, values)
            models[name] = fitted
            recreated = max(0.0, float(fitted.forecast(1)[0] if name == "SARIMA"
                            else fitted.predict(feature_vector(values).reshape(1, -1))[0]))
            reference = predictions.loc[predictions.facility.eq(facility) & predictions.model.eq(name)
                & predictions.horizon.eq(1) & predictions.forecast_origin.eq("2024-09-30"), "prediction"].iloc[0]
            audit.append({"facility": facility, "model": name,
                          "recreated_q4_first_h1": recreated, "saved_q4_first_h1": reference,
                          "absolute_difference": abs(recreated-reference),
                          "passed": int(np.isclose(recreated, reference, rtol=1e-7, atol=1e-6))})
        rows.append(training_fit_rows(facility, series, models, models["SARIMA"]))
    checks = pd.DataFrame(audit)
    checks.to_csv(out / "validation" / "week10_training_fit_refit_checks.csv", index=False)
    if not checks.passed.eq(1).all():
        raise AssertionError(checks.loc[checks.passed.ne(1)].to_dict("records"))
    fits = pd.concat(rows, ignore_index=True)
    if fits.duplicated(["facility", "date", "model"]).any() or not np.isfinite(fits.fitted_prediction).all():
        raise AssertionError("Invalid training diagnostic rows")
    fits.to_csv(out / "week10_training_fit_diagnostics.csv", index=False)
    # Preserve the forecast-run manifest. These hashes identify this later
    # diagnostic/reporting revision without claiming the forecasts were rerun.
    code_paths = sorted(p for p in HERE.rglob("*") if p.is_file() and p.suffix in {".py", ".sh", ".txt", ".json"})
    provenance = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "in-sample final-refit diagnostic and reporting revision",
        "selection": "reuse saved Jul-Sep H1-selected settings, seeds, and MLP epochs; no new tuning",
        "fit_period": "2024-01-01 to 2024-09-30",
        "diagnostic_target_period": "2024-01-15 to 2024-09-30",
        "forecast_accuracy_metrics_changed": False,
        "diagnostic_runtime_versions": {name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scikit-learn", "statsmodels"]},
        "refit_checks_passed": int(checks.passed.sum()), "refit_checks_total": len(checks),
        "source_sha256": {p.name: sha256(p) for p in [out / "week10_selected_daily_outcomes.csv",
            out / "week10_selected_hyperparameters.csv", out / "week10_predictions.csv",
            *[ROOT / "dataset" / f"pbj_data_florida_with_rating_q{q}_2024.csv" for q in range(1, 5)]]},
        "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in code_paths},
    }
    (out / "week10_training_fit_manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Saved {len(fits):,} in-sample diagnostic rows; {len(checks)} refit checks passed.")


if __name__ == "__main__":
    main()
