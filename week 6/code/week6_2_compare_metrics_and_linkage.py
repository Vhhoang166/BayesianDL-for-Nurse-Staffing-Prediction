"""
Week 6 — Step 2: Compare metrics, linkage criteria, and threshold choices

Purpose
-------
Given multiple pre-computed distance matrices, compare clustering behavior across:
- metric choice
- linkage criterion
- threshold choice

This script searches thresholds using sampled dendrogram heights and scores them
according to the professor's practical request:
- number of clusters around 20-30
- average / median cluster size around 20-30
- not too many singletons
- not too unbalanced
- facilities inside a cluster should have similar staffing levels

Outputs under week 6/visualizations/comparison/:
- threshold_search_summary.csv
- best_configurations.csv
- top_configurations.csv
- best_configurations.png
- scenario folders for the top configurations by objective

How to run
----------
  python "week 6/code/week6_2_compare_metrics_and_linkage.py"
"""

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from week6_common import (
    FL_DATA,
    MULTIMETRIC_DIR,
    OUTPUT_DIR,
    DATE_COL,
    PROVNUM_COL,
    cluster_size_stats_from_labels,
    build_min_per_resident_series,
    plot_baseline_all_facilities,
    run_scenario,
)

LINKAGES = ["average", "complete", "single"]
TARGET_CLUSTER_RANGE = (20, 30)
TARGET_SIZE_RANGE = (20, 30)
SEARCH_POINTS = 80
TOP_SCENARIOS_PER_TARGET = int(os.environ.get("WEEK6_TOP_SCENARIOS_PER_TARGET", "6"))
GENERATE_ALL_SCENARIOS = os.environ.get("WEEK6_GENERATE_ALL_SCENARIOS", "0").strip() == "1"


def facilities_path():
    return os.path.join(MULTIMETRIC_DIR, "week6_facilities.csv")


def matrix_path(target_name: str, metric_name: str) -> str:
    return os.path.join(MULTIMETRIC_DIR, "matrices", f"{target_name}__{metric_name}.npy")


def available_metrics(target_name: str) -> list:
    matrices_dir = os.path.join(MULTIMETRIC_DIR, "matrices")
    prefix = f"{target_name}__"
    suffix = ".npy"
    if not os.path.isdir(matrices_dir):
        raise FileNotFoundError(f"Matrix directory not found: {matrices_dir}")
    metrics = []
    for filename in sorted(os.listdir(matrices_dir)):
        if filename.startswith(prefix) and filename.endswith(suffix):
            metrics.append(filename[len(prefix):-len(suffix)])
    return metrics


def load_facilities():
    return pd.read_csv(facilities_path())[PROVNUM_COL].tolist()


def sampled_thresholds_from_linkage(Z: np.ndarray, n_points: int = SEARCH_POINTS) -> np.ndarray:
    vals = np.unique(np.asarray(Z[:, 2], dtype=float))
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.array([], dtype=float)
    if len(vals) <= n_points:
        return vals
    qs = np.linspace(0.01, 0.99, n_points)
    sampled = np.quantile(vals, qs)
    return np.unique(sampled)


def cluster_level_stats_from_labels(clusters: np.ndarray, facilities: list, series_dict: dict) -> dict:
    rows = []
    for prov, cluster in zip(facilities, clusters):
        vals = np.asarray(series_dict.get(prov, []), dtype=float)
        if vals.size == 0:
            continue
        rows.append({"cluster": cluster, "facility_mean_level": float(np.mean(vals))})
    if not rows:
        return {
            "median_level_range": 0.0,
            "mean_level_range": 0.0,
            "max_level_range": 0.0,
            "median_level_std": 0.0,
            "level_range_scale": 1.0,
        }

    df = pd.DataFrame(rows)
    means = df["facility_mean_level"].to_numpy(dtype=float)
    scale = float(np.nanpercentile(means, 90) - np.nanpercentile(means, 10))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.nanmax(means) - np.nanmin(means))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0

    grouped = df.groupby("cluster")["facility_mean_level"]
    ranges = grouped.max() - grouped.min()
    stds = grouped.std(ddof=0).fillna(0.0)
    return {
        "median_level_range": float(ranges.median()),
        "mean_level_range": float(ranges.mean()),
        "max_level_range": float(ranges.max()),
        "median_level_std": float(stds.median()),
        "level_range_scale": scale,
    }


def threshold_objective(stats: dict) -> float:
    target_cluster_mid = float(np.mean(TARGET_CLUSTER_RANGE))
    target_size_mid = float(np.mean(TARGET_SIZE_RANGE))
    cluster_penalty = 1.5 * abs(stats["num_clusters"] - target_cluster_mid)
    size_penalty = 1.25 * abs(stats["median_cluster_size"] - target_size_mid)
    singleton_penalty = 55.0 * stats["singleton_fraction"]
    balance_penalty = 12.0 * (stats["cluster_size_cv"] if np.isfinite(stats["cluster_size_cv"]) else 2.0)
    large_cluster_penalty = max(stats["largest_cluster_size"] - TARGET_SIZE_RANGE[1] * 3, 0) / 1.5
    level_scale = max(float(stats.get("level_range_scale", 1.0)), 1e-12)
    level_penalty = 45.0 * (float(stats.get("median_level_range", 0.0)) / level_scale)
    level_tail_penalty = 18.0 * (float(stats.get("max_level_range", 0.0)) / level_scale)
    return float(
        cluster_penalty
        + size_penalty
        + singleton_penalty
        + balance_penalty
        + large_cluster_penalty
        + level_penalty
        + level_tail_penalty
    )


def target_flags(stats: dict) -> dict:
    return {
        "cluster_range_ok": int(TARGET_CLUSTER_RANGE[0] <= stats["num_clusters"] <= TARGET_CLUSTER_RANGE[1]),
        "median_size_ok": int(TARGET_SIZE_RANGE[0] <= stats["median_cluster_size"] <= TARGET_SIZE_RANGE[1]),
        "mean_size_ok": int(TARGET_SIZE_RANGE[0] <= stats["mean_cluster_size"] <= TARGET_SIZE_RANGE[1]),
    }


def build_dates_per_fac(df: pd.DataFrame, facilities: list, series_dict: dict) -> dict:
    out = {}
    for p in facilities:
        if p not in series_dict:
            continue
        g = df[df[PROVNUM_COL] == p].sort_values(DATE_COL)
        out[p] = g[DATE_COL].values[: len(series_dict[p])]
    return out


def save_best_config_plot(best_df: pd.DataFrame, out_path: str) -> None:
    if best_df.empty:
        return
    labels = [f"{r.target}-{r.metric}-{r.linkage}" for r in best_df.itertuples()]
    plt.figure(figsize=(16, 6))
    plt.bar(labels, best_df["objective"], color="steelblue")
    plt.xticks(rotation=70, ha="right")
    plt.ylabel("Objective (smaller is better)")
    plt.title("Best threshold objective by target / metric / linkage")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_rating_coverage_summary(df_meta: pd.DataFrame, out_dir: str) -> None:
    if "overall_rating" not in df_meta.columns:
        return
    rating = pd.to_numeric(df_meta["overall_rating"], errors="coerce")
    summary = pd.DataFrame(
        [
            {
                "facilities_total": int(df_meta[PROVNUM_COL].nunique()),
                "facilities_with_rating": int(rating.notna().sum()),
                "facilities_missing_rating": int(rating.isna().sum()),
                "rating_coverage_fraction": float(rating.notna().mean()) if len(rating) else 0.0,
            }
        ]
    )
    summary.to_csv(os.path.join(out_dir, "rating_coverage_summary.csv"), index=False)

    counts = rating.value_counts(dropna=False).sort_index().rename_axis("overall_rating").reset_index(name="facility_count")
    counts.to_csv(os.path.join(out_dir, "rating_value_counts.csv"), index=False)


def format_threshold_label(t: float) -> str:
    """Use readable threshold labels such as 65 or 0p478 instead of rounding all to integers."""
    if np.isclose(t, round(t)):
        return str(int(round(t)))
    return f"{t:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def select_scenarios_to_generate(best_df: pd.DataFrame) -> pd.DataFrame:
    if GENERATE_ALL_SCENARIOS:
        return best_df.copy()
    return (
        best_df.sort_values(["target", "objective", "metric", "linkage"])
        .groupby("target", as_index=False)
        .head(TOP_SCENARIOS_PER_TARGET)
        .reset_index(drop=True)
    )


def main():
    if not os.path.isfile(FL_DATA):
        raise FileNotFoundError(f"Data not found: {FL_DATA}")
    facilities = load_facilities()

    df = pd.read_csv(FL_DATA, low_memory=False)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    if "STATE" in df.columns:
        df = df[df["STATE"] == "FL"].copy()

    out_dir = os.path.join(MULTIMETRIC_DIR, "comparison")
    os.makedirs(out_dir, exist_ok=True)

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

    target_series = {
        "cna": build_min_per_resident_series(df, "cna"),
        "rn": build_min_per_resident_series(df, "rn"),
    }
    target_series = {
        k: {p: v[p] for p in facilities if p in v}
        for k, v in target_series.items()
    }

    all_rows = []

    for target_name in ["cna", "rn"]:
        metrics = available_metrics(target_name)
        plot_baseline_all_facilities(
            target_series[target_name],
            os.path.join(out_dir, f"baseline_all_facilities_{target_name}.png"),
            target_label=f"{target_name.upper()} comparison",
            ylabel=f"{target_name.upper()} minutes per resident",
        )

        for metric_name in metrics:
            D_path = matrix_path(target_name, metric_name)
            if not os.path.isfile(D_path):
                print(f"Skipping missing matrix: {D_path}")
                continue
            D = np.load(D_path)
            cond = squareform(D, checks=False)
            for linkage_name in LINKAGES:
                Z = linkage(cond, method=linkage_name)
                thresholds = sampled_thresholds_from_linkage(Z)
                for t in thresholds:
                    clusters = fcluster(Z, t=float(t), criterion="distance")
                    stats = cluster_size_stats_from_labels(clusters)
                    level_stats = cluster_level_stats_from_labels(
                        clusters, facilities, target_series[target_name]
                    )
                    stats = {**stats, **level_stats}
                    flags = target_flags(stats)
                    all_rows.append(
                        {
                            "target": target_name,
                            "metric": metric_name,
                            "linkage": linkage_name,
                            "t": float(t),
                            **stats,
                            **flags,
                            "objective": threshold_objective(stats),
                        }
                    )

    summary_df = pd.DataFrame(all_rows)
    if summary_df.empty:
        raise RuntimeError("No threshold-search rows generated.")
    summary_df["objective_rank_within_setup"] = (
        summary_df.groupby(["target", "metric", "linkage"])["objective"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    summary_csv = os.path.join(out_dir, "threshold_search_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    best_df = (
        summary_df.sort_values(["target", "metric", "linkage", "objective", "t"])
        .groupby(["target", "metric", "linkage"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    best_csv = os.path.join(out_dir, "best_configurations.csv")
    best_df.to_csv(best_csv, index=False)
    best_png = os.path.join(out_dir, "best_configurations.png")
    save_best_config_plot(best_df, best_png)
    save_rating_coverage_summary(df_meta, out_dir)

    scenario_df = select_scenarios_to_generate(best_df)
    top_csv = os.path.join(out_dir, "top_configurations.csv")
    scenario_df.to_csv(top_csv, index=False)

    for row in scenario_df.itertuples():
        D = np.load(matrix_path(row.target, row.metric))
        cond = squareform(D, checks=False)
        Z = linkage(cond, method=row.linkage)
        clusters = fcluster(Z, t=float(row.t), criterion="distance")
        assign_df = pd.DataFrame({PROVNUM_COL: facilities, "cluster": clusters})
        dates_per_fac = build_dates_per_fac(df, facilities, target_series[row.target])
        scenario_name = (
            f"compare_{row.target}_{row.metric}_{row.linkage}_t{format_threshold_label(float(row.t))}"
        )
        run_scenario(
            scenario_name=scenario_name,
            t=float(row.t),
            facilities=facilities,
            series_dict=target_series[row.target],
            assign_df=assign_df,
            df_meta=df_meta,
            dates_per_fac=dates_per_fac,
            ylabel=f"{row.target.upper()} min/resident",
        )

    print(f"Saved: {summary_csv}")
    print(f"Saved: {best_csv}")
    print(f"Saved: {top_csv}")
    print(f"Saved: {best_png}")


if __name__ == "__main__":
    main()
