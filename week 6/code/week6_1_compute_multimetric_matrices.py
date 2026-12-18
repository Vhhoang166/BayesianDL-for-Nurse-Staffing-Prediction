"""
Week 6 — Step 1: Compute multiple time-series distance matrices

Purpose
-------
Extend the original DTW-only pipeline to several metrics so we can compare what
kind of similarity each metric captures.

Outputs under week 6/visualizations/:
- facilities.csv
- matrices/<target>__<metric>.npy
- matrices/<target>__combo_shape_level.npy
- matrices/<target>__combo_dtw_corr.npy
- matrices/metric_combinations.csv
- matrices/<target>__grid_*.npy

How to run
----------
  python "week 6/code/week6_1_compute_multimetric_matrices.py"
"""

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from week6_common import (
    FL_DATA,
    MULTIMETRIC_DIR,
    DATE_COL,
    PROVNUM_COL,
    MIN_DAYS,
    MAX_FACILITIES,
    FACILITIES_CSV,
    build_min_per_resident_series,
    compute_metric_matrix,
    combine_distance_matrices,
)

METRICS = ["dtw_z", "euclidean_z", "corr_z", "euclidean_raw", "level_diff"]
WEIGHT_STEPS = [0.2, 0.4, 0.6, 0.8]

ALL_METRIC_RATIO_PRESETS = [
    # Balanced shape and level candidates.
    ("balanced", 0.25, 0.20, 0.20, 0.20, 0.15),
    ("balanced2", 0.20, 0.20, 0.20, 0.20, 0.20),
    ("balanced3", 0.30, 0.15, 0.20, 0.20, 0.15),
    # Level-aware candidates for the current requirement: similar staffing level inside clusters.
    ("levelaware", 0.20, 0.15, 0.15, 0.25, 0.25),
    ("levelaware2", 0.15, 0.15, 0.15, 0.30, 0.25),
    ("levelaware3", 0.15, 0.10, 0.15, 0.30, 0.30),
    ("levelaware4", 0.20, 0.10, 0.10, 0.30, 0.30),
    ("levelaware5", 0.10, 0.10, 0.20, 0.30, 0.30),
    # Shape-level candidates that keep stronger trajectory shape while preserving level.
    ("shapelevel", 0.30, 0.20, 0.20, 0.15, 0.15),
    ("shapelevel2", 0.35, 0.15, 0.20, 0.15, 0.15),
    ("shapelevel3", 0.30, 0.25, 0.15, 0.15, 0.15),
    ("shapelevel4", 0.40, 0.15, 0.15, 0.15, 0.15),
    # RN/CNA level-tight candidates, included to test the high-level-similarity extreme.
    ("leveltight", 0.10, 0.10, 0.10, 0.35, 0.35),
    ("leveltight2", 0.15, 0.05, 0.10, 0.35, 0.35),
    ("leveltight3", 0.05, 0.10, 0.15, 0.35, 0.35),
]


def metric_label(metric_name: str) -> str:
    """Short filename-safe metric label."""
    return metric_name.replace("_", "")


def build_weight_grid_pairs(metric_a: str, metric_b: str):
    combos = []
    for w_a in WEIGHT_STEPS:
        w_b = round(1.0 - w_a, 10)
        combos.append(
            (
                f"grid_{metric_label(metric_a)}{int(round(w_a * 100)):02d}_"
                f"{metric_label(metric_b)}{int(round(w_b * 100)):02d}",
                [(w_a, metric_a), (w_b, metric_b)],
            )
        )
    return combos


def build_weight_grid_triples(metric_a: str, metric_b: str, metric_c: str):
    combos = []
    for w_a in WEIGHT_STEPS:
        for w_b in WEIGHT_STEPS:
            w_c = round(1.0 - w_a - w_b, 10)
            if w_c < min(WEIGHT_STEPS) or w_c > max(WEIGHT_STEPS):
                continue
            if not np.isclose((w_c * 100) % 20, 0):
                continue
            combos.append(
                (
                    f"grid_{metric_label(metric_a)}{int(round(w_a * 100)):02d}_"
                    f"{metric_label(metric_b)}{int(round(w_b * 100)):02d}_"
                    f"{metric_label(metric_c)}{int(round(w_c * 100)):02d}",
                    [(w_a, metric_a), (w_b, metric_b), (w_c, metric_c)],
                )
            )
    return combos


def build_all_metric_presets():
    combos = []
    metrics = ["dtw_z", "corr_z", "euclidean_z", "euclidean_raw", "level_diff"]
    for label, *weights in ALL_METRIC_RATIO_PRESETS:
        if not np.isclose(sum(weights), 1.0):
            raise ValueError(f"All-metric preset {label} does not sum to 1.")
        combo_name = "combo_all_" + label
        combos.append((combo_name, list(zip(weights, metrics))))
    return combos


WEIGHTED_COMBINATIONS = [
    ("combo_shape_level", [(0.5, "dtw_z"), (0.3, "euclidean_raw"), (0.2, "level_diff")]),
    ("combo_dtw_corr", [(0.6, "dtw_z"), (0.4, "corr_z")]),
]
WEIGHTED_COMBINATIONS.extend(build_all_metric_presets())
WEIGHTED_COMBINATIONS.extend(build_weight_grid_pairs("dtw_z", "corr_z"))
WEIGHTED_COMBINATIONS.extend(build_weight_grid_triples("dtw_z", "euclidean_raw", "level_diff"))


def target_matrix_path(target_name: str, metric_name: str) -> str:
    out_dir = os.path.join(MULTIMETRIC_DIR, "matrices")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"{target_name}__{metric_name}.npy")


def save_metric_combination_manifest() -> None:
    out_dir = os.path.join(MULTIMETRIC_DIR, "matrices")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for combo_name, weighted_metric_names in WEIGHTED_COMBINATIONS:
        rows.append(
            {
                "combo_metric": combo_name,
                "formula": " + ".join(
                    f"{weight:.2f}*{metric_name}" for weight, metric_name in weighted_metric_names
                ),
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "metric_combinations.csv"), index=False)


def main():
    if not os.path.isfile(FL_DATA):
        raise FileNotFoundError(f"Data not found: {FL_DATA}")

    df = pd.read_csv(FL_DATA, low_memory=False)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    if "STATE" in df.columns:
        df = df[df["STATE"] == "FL"].copy()

    series_cna = build_min_per_resident_series(df, "cna")
    series_rn = build_min_per_resident_series(df, "rn")
    facilities = sorted(
        {p for p, v in series_cna.items() if len(v) >= MIN_DAYS}
        & {p for p, v in series_rn.items() if len(v) >= MIN_DAYS}
    )
    if MAX_FACILITIES is not None and len(facilities) > int(MAX_FACILITIES):
        rng = np.random.RandomState(42)
        facilities = list(rng.choice(facilities, int(MAX_FACILITIES), replace=False))
    print(f"Facilities used: {len(facilities)}")

    pd.DataFrame({PROVNUM_COL: facilities}).to_csv(
        os.path.join(MULTIMETRIC_DIR, FACILITIES_CSV), index=False
    )
    save_metric_combination_manifest()

    target_series = {
        "cna": {p: series_cna[p] for p in facilities if p in series_cna},
        "rn": {p: series_rn[p] for p in facilities if p in series_rn},
    }

    for target_name, sdict in target_series.items():
        saved = {}
        print(f"\nTarget: {target_name}")
        for metric_name in METRICS:
            print(f"Computing {metric_name} ...")
            D = compute_metric_matrix(facilities, sdict, metric_name)
            np.save(target_matrix_path(target_name, metric_name), D)
            saved[metric_name] = D
            print(f"Saved: {target_matrix_path(target_name, metric_name)}")

        for combo_name, weighted_metric_names in WEIGHTED_COMBINATIONS:
            combo_matrix = combine_distance_matrices(
                [(weight, saved[metric_name]) for weight, metric_name in weighted_metric_names]
            )
            np.save(target_matrix_path(target_name, combo_name), combo_matrix)
            print(f"Saved: {target_matrix_path(target_name, combo_name)}")


if __name__ == "__main__":
    main()
