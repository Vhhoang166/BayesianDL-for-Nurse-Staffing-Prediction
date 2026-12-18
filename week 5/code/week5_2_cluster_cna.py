"""
Week 5 — Step 2: Cluster CNA using pre-computed DTW matrix.

Run after week5_1_compute_dtw_matrix.py. Change CUT_DEPTHS in week5_common.py
to test different clustering without recomputing DTW.

  python week5_2_cluster_cna.py

Outputs (same as before): baseline_all_facilities_cna.png, dendrogram_cna.png,
  scenario_1_t40_cna/, scenario_2_t45_cna/, ... (cluster_assignment.csv, temporal/*.png, map_clusters.html)
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform

from week5_common import (
    FL_DATA,
    OUTPUT_DIR,
    DATE_COL,
    PROVNUM_COL,
    CUT_DEPTHS,
    FACILITIES_CSV,
    DTW_MATRIX_CNA,
    build_min_per_resident_series,
    plot_baseline_all_facilities,
    run_scenario,
)


def main():
    print("=" * 60)
    print("Week 5 — Cluster CNA (using saved DTW matrix)")
    print("=" * 60)

    facilities_path = os.path.join(OUTPUT_DIR, FACILITIES_CSV)
    matrix_path = os.path.join(OUTPUT_DIR, DTW_MATRIX_CNA)
    if not os.path.isfile(facilities_path) or not os.path.isfile(matrix_path):
        print("Run week5_1_compute_dtw_matrix.py first.")
        return

    facilities = pd.read_csv(facilities_path)[PROVNUM_COL].tolist()
    D = np.load(matrix_path)
    print(f"Loaded {len(facilities)} facilities, matrix shape {D.shape}")

    if not os.path.isfile(FL_DATA):
        print(f"Data not found: {FL_DATA}")
        return
    df = pd.read_csv(FL_DATA, low_memory=False)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    if "STATE" in df.columns:
        df = df[df["STATE"] == "FL"]

    series_cna = build_min_per_resident_series(df, "cna")
    series_cna = {p: series_cna[p] for p in facilities if p in series_cna}
    dates_per_fac = {}
    for p in facilities:
        if p not in series_cna:
            continue
        g = df[df[PROVNUM_COL] == p].sort_values(DATE_COL)
        dates_per_fac[p] = g[DATE_COL].values[:len(series_cna[p])]

    agg_cols = {"PROVNAME": "first", "CITY": "first"}
    if "COUNTY_NAME" in df.columns:
        agg_cols["COUNTY_NAME"] = "first"
    df_meta = df.groupby(PROVNUM_COL).agg(agg_cols).reindex(facilities).dropna(how="all").reset_index()
    if "COUNTY_NAME" not in df_meta.columns:
        df_meta["COUNTY_NAME"] = ""

    # Baseline
    plot_baseline_all_facilities(
        series_cna,
        os.path.join(OUTPUT_DIR, "baseline_all_facilities_cna.png"),
        target_label="CNA",
        ylabel="CNA minutes per resident",
    )

    # Linkage from saved distance matrix
    cond = squareform(D, checks=False)
    Z = linkage(cond, method="average")
    cut_str = ", ".join(str(t) for t in CUT_DEPTHS)

    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(
        Z,
        labels=[str(p) for p in facilities],
        ax=ax,
        leaf_rotation=90,
        leaf_font_size=4,
        count_sort=False,
        distance_sort=False,
    )
    ax.set_title(f"Florida NHs — DTW clustering on CNA min/resident\nCut at t = {cut_str}")
    ax.set_xlabel("Facility PROVNUM")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "dendrogram_cna.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/dendrogram_cna.png")

    for i, t in enumerate(CUT_DEPTHS):
        scenario_name = f"scenario_{i+1}_t{t}_cna"
        clusters = fcluster(Z, t=t, criterion="distance")
        assign_df = pd.DataFrame({"PROVNUM": facilities, "cluster": clusters})
        run_scenario(
            scenario_name, t, facilities, series_cna, assign_df, df_meta, dates_per_fac,
            ylabel="CNA min/resident",
        )

    print("\nDone. Outputs in", OUTPUT_DIR)


if __name__ == "__main__":
    main()
