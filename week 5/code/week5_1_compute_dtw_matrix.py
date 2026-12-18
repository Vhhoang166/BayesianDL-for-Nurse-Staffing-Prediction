"""
Week 5 — Step 1: Compute and save DTW distance matrices (CNA and RN).

Run this once (slow). Then use week5_2_cluster_cna.py and week5_3_cluster_rn.py
to run clustering with different CUT_DEPTHS without recomputing DTW.

  python week5_1_compute_dtw_matrix.py

  Quick test: FL_CLUSTER_MAX_FAC=50 python week5_1_compute_dtw_matrix.py

Saves in week 5/visualizations/:
  - week5_facilities.csv   (PROVNUM per row; order = matrix row/col index)
  - week5_dtw_matrix_cna.npy
  - week5_dtw_matrix_rn.npy
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from week5_common import (
    FL_DATA,
    OUTPUT_DIR,
    DATE_COL,
    PROVNUM_COL,
    MIN_DAYS,
    MAX_FACILITIES,
    FACILITIES_CSV,
    DTW_MATRIX_CNA,
    DTW_MATRIX_RN,
    build_min_per_resident_series,
    compute_dtw_matrix,
)


def main():
    print("=" * 60)
    print("Week 5 — Compute DTW matrices (CNA and RN)")
    print("=" * 60)
    if not os.path.isfile(FL_DATA):
        print(f"Data not found: {FL_DATA}")
        return
    df = pd.read_csv(FL_DATA, low_memory=False)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    if "STATE" in df.columns:
        df = df[df["STATE"] == "FL"]

    series_cna = build_min_per_resident_series(df, "cna")
    series_rn = build_min_per_resident_series(df, "rn")
    facilities = sorted(
        {p for p, v in series_cna.items() if len(v) >= MIN_DAYS}
        & {p for p, v in series_rn.items() if len(v) >= MIN_DAYS}
    )
    print(f"Facilities with ≥{MIN_DAYS} days (CNA and RN): {len(facilities)}")
    if len(facilities) < 10:
        print("Too few facilities.")
        return
    if MAX_FACILITIES is not None:
        n = int(MAX_FACILITIES)
        if len(facilities) > n:
            rng = np.random.RandomState(42)
            facilities = list(rng.choice(facilities, n, replace=False))
            print(f"Subsampled to {len(facilities)} facilities")

    # Save facility order (must match matrix row/col index)
    pd.DataFrame({PROVNUM_COL: facilities}).to_csv(
        os.path.join(OUTPUT_DIR, FACILITIES_CSV), index=False
    )
    print(f"Saved: {OUTPUT_DIR}/{FACILITIES_CSV}")

    print("\nComputing DTW matrix for CNA (Z-score normalized)...")
    D_cna = compute_dtw_matrix(facilities, series_cna, normalized=True)
    np.save(os.path.join(OUTPUT_DIR, DTW_MATRIX_CNA), D_cna)
    print(f"Saved: {OUTPUT_DIR}/{DTW_MATRIX_CNA}")

    print("\nComputing DTW matrix for RN (Z-score normalized)...")
    D_rn = compute_dtw_matrix(facilities, series_rn, normalized=True)
    np.save(os.path.join(OUTPUT_DIR, DTW_MATRIX_RN), D_rn)
    print(f"Saved: {OUTPUT_DIR}/{DTW_MATRIX_RN}")

    print("\nDone. Run week5_2_cluster_cna.py and week5_3_cluster_rn.py next.")


if __name__ == "__main__":
    main()
