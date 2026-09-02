"""
Week 6 — Step 3: Sequential multi-metric clustering

Purpose
-------
Apply two metrics sequentially:
1. Primary metric creates coarse groups.
2. Secondary metric refines only overly large primary groups.

This implements the professor's suggestion of using one metric first and a
secondary metric for finer pruning.

Defaults
--------
- primary metric: dtw_z
- secondary metric: euclidean_raw
- primary linkage: average
- secondary linkage: complete
- target: all (CNA and RN)
- target cluster size: around 20-30

How to run
----------
  python "code/week 6/week6_3_sequential_metric_clustering.py"
"""

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from week6_common import (
    FL_DATA,
    MULTIMETRIC_DIR,
    OUTPUT_DIR,
    DATE_COL,
    PROVNUM_COL,
    build_min_per_resident_series,
    cluster_size_stats_from_labels,
    run_scenario,
)


TARGET_CLUSTER_RANGE = (20, 30)
TARGET_SIZE_RANGE = (20, 30)


def facilities_path():
    return os.path.join(MULTIMETRIC_DIR, "week6_facilities.csv")


def matrix_path(target_name: str, metric_name: str) -> str:
    return os.path.join(MULTIMETRIC_DIR, "matrices", f"{target_name}__{metric_name}.npy")


def load_facilities():
    return pd.read_csv(facilities_path())[PROVNUM_COL].tolist()


def choose_primary_threshold(Z: np.ndarray) -> float:
    vals = np.unique(np.asarray(Z[:, 2], dtype=float))
    vals = vals[np.isfinite(vals)]
    best_t = float(vals[len(vals) // 2])
    best_obj = float("inf")
    for t in np.unique(np.quantile(vals, np.linspace(0.05, 0.95, 40))):
        clusters = fcluster(Z, t=float(t), criterion="distance")
        stats = cluster_size_stats_from_labels(clusters)
        obj = (
            abs(stats["num_clusters"] - np.mean(TARGET_CLUSTER_RANGE))
            + 50.0 * stats["singleton_fraction"]
            + abs(stats["median_cluster_size"] - np.mean(TARGET_SIZE_RANGE))
        )
        if obj < best_obj:
            best_obj = obj
            best_t = float(t)
    return best_t


def choose_secondary_threshold(D_sub: np.ndarray, linkage_name: str) -> float:
    cond = squareform(D_sub, checks=False)
    Z = linkage(cond, method=linkage_name)
    vals = np.unique(np.asarray(Z[:, 2], dtype=float))
    vals = vals[np.isfinite(vals)]
    best_t = float(vals[len(vals) // 2])
    best_obj = float("inf")
    for t in np.unique(np.quantile(vals, np.linspace(0.05, 0.95, min(30, len(vals))))):
        clusters = fcluster(Z, t=float(t), criterion="distance")
        stats = cluster_size_stats_from_labels(clusters)
        obj = (
            abs(stats["median_cluster_size"] - np.mean(TARGET_SIZE_RANGE))
            + 25.0 * stats["singleton_fraction"]
            + abs(stats["num_clusters"] - max(2, round(len(D_sub) / np.mean(TARGET_SIZE_RANGE))))
        )
        if obj < best_obj:
            best_obj = obj
            best_t = float(t)
    return best_t


def build_dates_per_fac(df: pd.DataFrame, facilities: list, series_dict: dict) -> dict:
    out = {}
    for p in facilities:
        if p not in series_dict:
            continue
        g = df[df[PROVNUM_COL] == p].sort_values(DATE_COL)
        out[p] = g[DATE_COL].values[: len(series_dict[p])]
    return out


def get_env_with_legacy(new_key: str, legacy_key: str, default: str) -> str:
    return os.environ.get(new_key, os.environ.get(legacy_key, default)).strip()


def run_for_target(
    target_name: str,
    facilities: list,
    df: pd.DataFrame,
    primary_metric: str,
    secondary_metric: str,
    primary_linkage: str,
    secondary_linkage: str,
    max_cluster_size: int,
):
    D_primary = np.load(matrix_path(target_name, primary_metric))
    D_secondary = np.load(matrix_path(target_name, secondary_metric))

    cond_primary = squareform(D_primary, checks=False)
    Z_primary = linkage(cond_primary, method=primary_linkage)
    primary_t = choose_primary_threshold(Z_primary)
    primary_clusters = fcluster(Z_primary, t=primary_t, criterion="distance")

    final_labels = np.zeros(len(facilities), dtype=int)
    next_cluster_id = 1
    summary_rows = []

    for primary_cluster in sorted(np.unique(primary_clusters)):
        member_idx = np.where(primary_clusters == primary_cluster)[0]
        if len(member_idx) <= max_cluster_size:
            final_labels[member_idx] = next_cluster_id
            summary_rows.append(
                {
                    "stage": "primary_only",
                    "primary_cluster": int(primary_cluster),
                    "final_cluster": int(next_cluster_id),
                    "cluster_size": int(len(member_idx)),
                    "primary_metric": primary_metric,
                    "secondary_metric": secondary_metric,
                    "primary_t": float(primary_t),
                }
            )
            next_cluster_id += 1
            continue

        D_sub = D_secondary[np.ix_(member_idx, member_idx)]
        secondary_t = choose_secondary_threshold(D_sub, secondary_linkage)
        Z_secondary = linkage(squareform(D_sub, checks=False), method=secondary_linkage)
        secondary_clusters = fcluster(Z_secondary, t=secondary_t, criterion="distance")

        for sec_cluster in sorted(np.unique(secondary_clusters)):
            sec_idx_local = np.where(secondary_clusters == sec_cluster)[0]
            sec_idx_global = member_idx[sec_idx_local]
            final_labels[sec_idx_global] = next_cluster_id
            summary_rows.append(
                {
                    "stage": "secondary_refine",
                    "primary_cluster": int(primary_cluster),
                    "final_cluster": int(next_cluster_id),
                    "cluster_size": int(len(sec_idx_global)),
                    "primary_metric": primary_metric,
                    "secondary_metric": secondary_metric,
                    "primary_t": float(primary_t),
                    "secondary_t": float(secondary_t),
                }
            )
            next_cluster_id += 1

    assign_df = pd.DataFrame({PROVNUM_COL: facilities, "cluster": final_labels})

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    if "STATE" in df.columns:
        df = df[df["STATE"] == "FL"].copy()

    series_dict = build_min_per_resident_series(df, target_name)
    series_dict = {p: series_dict[p] for p in facilities if p in series_dict}
    dates_per_fac = build_dates_per_fac(df, facilities, series_dict)

    agg_cols = {"PROVNAME": "first", "CITY": "first"}
    if "COUNTY_NAME" in df.columns:
        agg_cols["COUNTY_NAME"] = "first"
    if "overall_rating" in df.columns:
        agg_cols["overall_rating"] = "first"
    df_meta = (
        df.groupby(PROVNUM_COL)
        .agg(agg_cols)
        .reindex(facilities)
        .dropna(how="all")
        .reset_index()
    )
    if "COUNTY_NAME" not in df_meta.columns:
        df_meta["COUNTY_NAME"] = ""

    scenario_name = f"sequential_{target_name}_{primary_metric}_then_{secondary_metric}"
    run_scenario(
        scenario_name=scenario_name,
        t=float(primary_t),
        facilities=facilities,
        series_dict=series_dict,
        assign_df=assign_df,
        df_meta=df_meta,
        dates_per_fac=dates_per_fac,
        ylabel=f"{target_name.upper()} min/resident",
    )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUTPUT_DIR, scenario_name, "sequential_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")


def main():
    target_name = get_env_with_legacy("WEEK6_SEQ_TARGET", "WEEK5_SEQ_TARGET", "all").lower()
    primary_metric = get_env_with_legacy("WEEK6_SEQ_PRIMARY_METRIC", "WEEK5_SEQ_PRIMARY_METRIC", "dtw_z")
    secondary_metric = get_env_with_legacy(
        "WEEK6_SEQ_SECONDARY_METRIC", "WEEK5_SEQ_SECONDARY_METRIC", "euclidean_raw"
    )
    primary_linkage = get_env_with_legacy("WEEK6_SEQ_PRIMARY_LINKAGE", "WEEK5_SEQ_PRIMARY_LINKAGE", "average")
    secondary_linkage = get_env_with_legacy(
        "WEEK6_SEQ_SECONDARY_LINKAGE", "WEEK5_SEQ_SECONDARY_LINKAGE", "complete"
    )
    max_cluster_size = int(
        get_env_with_legacy("WEEK6_SEQ_MAX_CLUSTER_SIZE", "WEEK5_SEQ_MAX_CLUSTER_SIZE", "30")
    )

    facilities = load_facilities()
    df = pd.read_csv(FL_DATA, low_memory=False)
    targets = ["cna", "rn"] if target_name in ("", "all", "both") else [target_name]

    for one_target in targets:
        run_for_target(
            target_name=one_target,
            facilities=facilities,
            df=df.copy(),
            primary_metric=primary_metric,
            secondary_metric=secondary_metric,
            primary_linkage=primary_linkage,
            secondary_linkage=secondary_linkage,
            max_cluster_size=max_cluster_size,
        )


if __name__ == "__main__":
    main()
