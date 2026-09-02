"""
Build cluster pattern CSVs from existing cluster assignment CSVs and original data.
No DTW or clustering — just reads florida_dtw_cluster_assignment_*.csv and the
Florida PBJ data, then outputs one CSV per target with the actual pattern (mean
series by cluster and date) so you can see what each cluster's pattern is.

Outputs in visualizations/week4/:
  florida_dtw_cluster_pattern_cna.csv
  florida_dtw_cluster_pattern_rn.csv

Each row: cluster, WorkDate, mean_value, std_value, n_facilities
"""
import os
import pandas as pd
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, "visualizations")
OUTPUT_DIR = os.environ.get("VIZ_DIR", os.path.join(VIZ_DIR, "week4"))
FL_DATA = os.path.join(DATA_DIR, "pbj_data_florida_with_rating_q2_2025.csv")
if not os.path.isfile(FL_DATA):
    FL_DATA = os.path.join(DATA_DIR, "pbj_data_florida_q2_2025.csv")
DATE_COL = "WorkDate"
PROVNUM_COL = "PROVNUM"
TARGET_CNA = "Hrs_CNA"
TARGET_RN = "Hrs_RN"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    if not os.path.isfile(FL_DATA):
        print(f"Data not found: {FL_DATA}")
        return

    assign_cna_path = os.path.join(OUTPUT_DIR, "florida_dtw_cluster_assignment_cna.csv")
    assign_rn_path = os.path.join(OUTPUT_DIR, "florida_dtw_cluster_assignment_rn.csv")
    if not os.path.isfile(assign_cna_path) or not os.path.isfile(assign_rn_path):
        print("Cluster assignment CSVs not found. Run 16_florida_dtw_clustering_gis.py first.")
        return

    assign_cna = pd.read_csv(assign_cna_path)
    assign_rn = pd.read_csv(assign_rn_path)
    df = pd.read_csv(FL_DATA, low_memory=False)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    if "STATE" in df.columns:
        df = df[df["STATE"] == "FL"]

    # CNA: pattern = mean Hrs_CNA per (cluster, date)
    df_cna = df[[PROVNUM_COL, DATE_COL, TARGET_CNA]].copy()
    df_cna = df_cna.merge(assign_cna, on=PROVNUM_COL, how="inner")
    df_cna[TARGET_CNA] = pd.to_numeric(df_cna[TARGET_CNA], errors="coerce").fillna(0)
    pattern_cna = (
        df_cna.groupby(["cluster", DATE_COL], as_index=False)[TARGET_CNA]
        .agg(mean_value="mean", std_value="std", n_facilities="count")
    )
    pattern_cna["std_value"] = pattern_cna["std_value"].fillna(0)
    out_cna = os.path.join(OUTPUT_DIR, "florida_dtw_cluster_pattern_cna.csv")
    pattern_cna.to_csv(out_cna, index=False)
    print(f"Saved: {out_cna} ({len(pattern_cna)} rows)")

    # RN: same as clustering — use RN per resident when census available
    df_rn = df[[PROVNUM_COL, DATE_COL, TARGET_RN]].copy()
    if "MDScensus" in df.columns:
        df_rn["MDScensus"] = df["MDScensus"]
        df_rn["_value"] = df_rn[TARGET_RN] / df_rn["MDScensus"].replace(0, np.nan)
    else:
        df_rn["_value"] = df_rn[TARGET_RN]
    df_rn = df_rn.merge(assign_rn, on=PROVNUM_COL, how="inner")
    df_rn["_value"] = pd.to_numeric(df_rn["_value"], errors="coerce").fillna(0)
    pattern_rn = (
        df_rn.groupby(["cluster", DATE_COL], as_index=False)["_value"]
        .agg(mean_value="mean", std_value="std", n_facilities="count")
    )
    pattern_rn["std_value"] = pattern_rn["std_value"].fillna(0)
    out_rn = os.path.join(OUTPUT_DIR, "florida_dtw_cluster_pattern_rn.csv")
    pattern_rn.to_csv(out_rn, index=False)
    print(f"Saved: {out_rn} ({len(pattern_rn)} rows)")

    print("Done. Open the CSV and filter by cluster to see that cluster's pattern over time.")


if __name__ == "__main__":
    main()
