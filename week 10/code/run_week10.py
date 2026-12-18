#!/usr/bin/env python3
"""Run the complete Week 10 own-history-only CNA forecasting benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from src.week10_data import add_q4_followup, build_eligibility, complete_series, extreme_observation_audit, load_2024, load_bed_metadata, select_facilities
from src.week10_evaluation import build_metric_tables, extreme_value_sensitivity
from src.week10_forecasting import forecast_facility, select_sarima
from src.week10_models import select_mlp, select_standard_model
from src.week10_validation import save_run_manifest, validate
from src.week10_diagnostics import training_fit_rows


def main() -> None:
    started = time.time()
    config = json.loads((HERE / "config" / "week10_config.json").read_text(encoding="utf-8"))
    dataset_dir = ROOT / "dataset"
    source_paths = [dataset_dir / f"pbj_data_florida_with_rating_q{quarter}_2024.csv" for quarter in range(1, 5)]
    source_paths.append(dataset_dir / "star_rating_q2_2025.csv")
    out = ROOT / 'week 10' / 'visualizations'
    (out / "validation").mkdir(parents=True, exist_ok=True)
    data = load_2024(dataset_dir)
    beds = load_bed_metadata(dataset_dir)
    selection_data = data.loc[data["date"].le(config["eligibility"]["selection_period_end"])].copy()
    cohort = build_eligibility(selection_data, beds, config)
    selected = select_facilities(cohort, config)
    selected = add_q4_followup(selected, data)
    evaluated = selected.loc[selected["q4_complete_after_selection"].eq(1)].copy()
    cohort.to_csv(out / "validation" / "week10_eligibility_cohort.csv", index=False)
    selected.to_csv(out / "week10_selected_facilities.csv", index=False)
    evaluated.to_csv(out / "week10_evaluated_facilities.csv", index=False)
    selected_daily = data.loc[
        data["PROVNUM"].isin(set(evaluated["provider_id"])),
        ["PROVNUM", "PROVNAME", "date", "CNA_minutes_per_resident_day"],
    ].copy()
    selected_daily.to_csv(out / "week10_selected_daily_outcomes.csv", index=False)
    extreme_observation_audit(data, evaluated).to_csv(out / "week10_extreme_observation_audit.csv", index=False)

    prediction_frames = []
    diagnostic_frames = []
    parameter_rows = []
    for facility_number, row in enumerate(evaluated.itertuples(index=False), start=1):
        facility_id = row.provider_id
        print(f"[{facility_number:02d}/{len(evaluated):02d}] {facility_id} {row.facility_name}", flush=True)
        series = complete_series(data, facility_id)
        fit_values = series.loc["2024-01-01":"2024-06-30"].to_numpy(float)
        validation_values = series.loc["2024-07-01":"2024-09-30"].to_numpy(float)
        if not pd.notna(series.loc["2024-10-01":"2024-12-31"]).all():
            raise ValueError(f"Selected facility {facility_id} has missing Q4 outcomes.")
        models = {}
        standard_models = [
            ("AutoReg", 0), ("Ridge", 1), ("Random Forest", 2),
            ("Gradient Boosting", 3), ("SVR", 4), ("Lasso", 5),
            ("Decision Tree", 6),
        ]
        for name, offset in standard_models:
            model, details = select_standard_model(name, fit_values, validation_values, int(config["seed"]) + facility_number * 100 + offset)
            models[name] = model
            parameter_rows.append({
                "facility": facility_id, "model": name, **details,
                "selection_period": "Jul-Sep 2024 internal validation",
                "validation_objective": "rolling_one_step_H1_MAE",
                "refit_period": "Jan-Sep 2024", "max_training_input_date": "2024-09-30",
                "seed": int(config["seed"]) + facility_number * 100 + offset,
            })
        mlp, details = select_mlp(fit_values, validation_values, int(config["seed"]) + facility_number * 100 + 50)
        models["MLP"] = mlp
        parameter_rows.append({
            "facility": facility_id, "model": "MLP", **details,
            "selection_period": "Jul-Sep 2024 internal validation",
            "validation_objective": "rolling_one_step_H1_MAE",
            "refit_period": "Jan-Sep 2024", "max_training_input_date": "2024-09-30",
            "seed": int(config["seed"]) + facility_number * 100 + 50,
        })
        sarima, details = select_sarima(fit_values, validation_values)
        parameter_rows.append({
            "facility": facility_id, "model": "SARIMA", **details,
            "selection_period": "Jul-Sep 2024 internal validation",
            "validation_objective": "rolling_one_step_H1_MAE",
            "refit_period": "Jan-Sep 2024", "max_training_input_date": "2024-09-30",
            "seed": int(config["seed"]),
        })
        prediction_frames.append(forecast_facility(
            facility_id, row.facility_name, row.size_group, series, models, sarima,
            int(config["maximum_horizon"]),
        ))
        diagnostic_frames.append(training_fit_rows(facility_id, series, models, sarima))

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(out / "week10_predictions.csv", index=False)
    pd.concat(diagnostic_frames, ignore_index=True).to_csv(out / "week10_training_fit_diagnostics.csv", index=False)
    parameters = pd.DataFrame(parameter_rows)
    parameters.to_csv(out / "week10_selected_hyperparameters.csv", index=False)
    for filename, table in build_metric_tables(predictions).items():
        table.to_csv(out / filename, index=False)
    extreme_value_sensitivity(predictions).to_csv(out / "week10_extreme_value_sensitivity.csv", index=False)
    checks = validate(config, selected, evaluated, predictions, parameters, data)
    checks.to_csv(out / "week10_validation_checks.csv", index=False)
    code_paths = sorted(
        [path for path in HERE.rglob("*") if path.is_file() and path.suffix in {".py", ".sh", ".txt"}],
        key=lambda path: str(path),
    )
    save_run_manifest(
        out / "week10_run_manifest.json", config, selected, evaluated, checks,
        source_paths + [HERE / "config" / "week10_config.json"], code_paths,
    )
    print(f"Week 10 experiment complete in {(time.time() - started) / 60:.1f} minutes; {len(predictions):,} predictions.", flush=True)


if __name__ == "__main__":
    main()
