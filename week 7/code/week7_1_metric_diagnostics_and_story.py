"""
Week 7 - Metric diagnostics, ablation checks, and story figures.

This script reuses the Week 6 distance matrices and clustering summaries. It
does not recompute pairwise distances and does not train prediction models.

Main purpose
------------
Answer the advisor's Week 7 feedback:
- Show whether individual distance metrics are redundant or complementary.
- Test whether raw Euclidean and standardized Euclidean add distinct value.
- Compare single metrics, existing composites, and cleaner composite variants.
- Visualize weight sensitivity for the composite distance.

Outputs under week 7/visualizations/:
- metric_distance_correlations.csv
- metric_distance_correlation_heatmap_<target>.png
- ablation_search_summary.csv
- ablation_best_configurations.csv
- weight_sensitivity_summary.csv
- weight_sensitivity_top_configurations.csv
- single_vs_composite_story_<target>.png
- redundancy_ablation_<target>.png
- weight_sensitivity_<target>.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WEEK6_CODE = ROOT / 'week 6' / 'code'
sys.path.insert(0, str(WEEK6_CODE))

from week6_common import (  # noqa: E402
    DATE_COL,
    FL_DATA,
    MULTIMETRIC_DIR,
    OUTPUT_DIR as WEEK6_OUTPUT_DIR,
    PROVNUM_COL,
    build_min_per_resident_series,
    combine_distance_matrices,
    normalize_distance_matrix,
)

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402


WEEK7_DIR = ROOT / 'week 7' / 'visualizations'
WEEK7_DIR.mkdir(parents=True, exist_ok=True)

BASE_METRICS = ["dtw_z", "corr_z", "euclidean_z", "euclidean_raw", "level_diff"]
TARGETS = ["cna", "rn"]
TARGET_CLUSTER_RANGE = (20, 30)
TARGET_SIZE_RANGE = (20, 30)
SEARCH_POINTS = int(os.environ.get("WEEK7_SEARCH_POINTS", "80"))
WEIGHT_STEP = float(os.environ.get("WEEK7_WEIGHT_STEP", "0.05"))

METRIC_LABELS = {
    "dtw_z": "DTW (z)",
    "corr_z": "Correlation (z)",
    "euclidean_z": "Euclidean (z)",
    "euclidean_raw": "Euclidean (raw)",
    "level_diff": "Mean level difference",
    "clean_shape_level": "Clean composite",
    "clean_level_heavy": "Level-heavy clean composite",
    "clean_shape_heavy": "Shape-heavy clean composite",
    "raw_only_ablation": "Raw Euclidean only",
    "z_only_ablation": "Z Euclidean only",
    "both_euclidean_ablation": "Both Euclidean versions",
}

ABLATION_COMBINATIONS = {
    "clean_shape_level": [(0.35, "dtw_z"), (0.25, "corr_z"), (0.40, "level_diff")],
    "clean_level_heavy": [(0.20, "dtw_z"), (0.20, "corr_z"), (0.60, "level_diff")],
    "clean_shape_heavy": [(0.55, "dtw_z"), (0.25, "corr_z"), (0.20, "level_diff")],
    "raw_only_ablation": [
        (0.25, "dtw_z"),
        (0.20, "corr_z"),
        (0.20, "euclidean_raw"),
        (0.35, "level_diff"),
    ],
    "z_only_ablation": [
        (0.25, "dtw_z"),
        (0.20, "corr_z"),
        (0.20, "euclidean_z"),
        (0.35, "level_diff"),
    ],
    "both_euclidean_ablation": [
        (0.20, "dtw_z"),
        (0.20, "corr_z"),
        (0.15, "euclidean_z"),
        (0.20, "euclidean_raw"),
        (0.25, "level_diff"),
    ],
}


def matrix_path(target: str, metric: str) -> Path:
    return Path(MULTIMETRIC_DIR) / "matrices" / f"{target}__{metric}.npy"


def load_facilities() -> list[str]:
    path = Path(MULTIMETRIC_DIR) / "week6_facilities.csv"
    return pd.read_csv(path, dtype={PROVNUM_COL: str})[PROVNUM_COL].tolist()


def load_base_matrices(target: str) -> dict[str, np.ndarray]:
    matrices = {}
    for metric in BASE_METRICS:
        path = matrix_path(target, metric)
        if not path.exists():
            raise FileNotFoundError(f"Missing Week 6 matrix: {path}")
        matrices[metric] = np.load(path)
    return matrices


def upper_triangle_values(D: np.ndarray) -> np.ndarray:
    idx = np.triu_indices_from(D, k=1)
    vals = np.asarray(D[idx], dtype=float)
    return vals[np.isfinite(vals)]


def sampled_thresholds_from_linkage(Z: np.ndarray) -> np.ndarray:
    vals = np.unique(np.asarray(Z[:, 2], dtype=float))
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.array([], dtype=float)
    if len(vals) <= SEARCH_POINTS:
        return vals
    return np.unique(np.quantile(vals, np.linspace(0.01, 0.99, SEARCH_POINTS)))


def cluster_size_stats(clusters: np.ndarray) -> dict:
    _, counts = np.unique(clusters, return_counts=True)
    num_clusters = int(counts.shape[0])
    mean_size = float(np.mean(counts)) if num_clusters else 0.0
    std_size = float(np.std(counts, ddof=0)) if num_clusters else 0.0
    return {
        "num_clusters": num_clusters,
        "num_singletons": int(np.sum(counts == 1)) if num_clusters else 0,
        "singleton_fraction": float(np.sum(counts == 1) / num_clusters) if num_clusters else 0.0,
        "largest_cluster_size": int(np.max(counts)) if num_clusters else 0,
        "median_cluster_size": float(np.median(counts)) if num_clusters else 0.0,
        "mean_cluster_size": mean_size,
        "std_cluster_size": std_size,
        "cluster_size_cv": float(std_size / mean_size) if mean_size > 0 else np.nan,
    }


def facility_mean_levels(facilities: list[str], series_dict: dict[str, np.ndarray]) -> np.ndarray:
    values = []
    for prov in facilities:
        vals = np.asarray(series_dict.get(prov, []), dtype=float)
        values.append(float(vals.mean()) if vals.size else np.nan)
    return np.asarray(values, dtype=float)


def cluster_level_stats(clusters: np.ndarray, mean_levels: np.ndarray) -> dict:
    valid = np.isfinite(mean_levels)
    if not np.any(valid):
        return {
            "median_level_range": 0.0,
            "mean_level_range": 0.0,
            "max_level_range": 0.0,
            "median_level_std": 0.0,
            "level_range_scale": 1.0,
        }

    clusters = np.asarray(clusters)[valid]
    means = np.asarray(mean_levels, dtype=float)[valid]
    scale = float(np.nanpercentile(means, 90) - np.nanpercentile(means, 10))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.nanmax(means) - np.nanmin(means))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0

    ranges = []
    stds = []
    for cluster_id in np.unique(clusters):
        vals = means[clusters == cluster_id]
        ranges.append(float(np.max(vals) - np.min(vals)))
        stds.append(float(np.std(vals, ddof=0)))
    ranges = np.asarray(ranges, dtype=float)
    stds = np.asarray(stds, dtype=float)
    return {
        "median_level_range": float(np.median(ranges)),
        "mean_level_range": float(np.mean(ranges)),
        "max_level_range": float(np.max(ranges)),
        "median_level_std": float(np.median(stds)),
        "level_range_scale": scale,
    }


def objective(stats: dict) -> float:
    cluster_mid = float(np.mean(TARGET_CLUSTER_RANGE))
    size_mid = float(np.mean(TARGET_SIZE_RANGE))
    level_scale = max(float(stats.get("level_range_scale", 1.0)), 1e-12)
    return float(
        1.5 * abs(stats["num_clusters"] - cluster_mid)
        + 1.25 * abs(stats["median_cluster_size"] - size_mid)
        + 55.0 * stats["singleton_fraction"]
        + 12.0 * (stats["cluster_size_cv"] if np.isfinite(stats["cluster_size_cv"]) else 2.0)
        + max(stats["largest_cluster_size"] - TARGET_SIZE_RANGE[1] * 3, 0) / 1.5
        + 45.0 * (float(stats.get("median_level_range", 0.0)) / level_scale)
        + 18.0 * (float(stats.get("max_level_range", 0.0)) / level_scale)
    )


def evaluate_matrix(
    target: str,
    metric: str,
    D: np.ndarray,
    facilities: list[str],
    mean_levels: np.ndarray,
    linkage_name: str = "complete",
) -> pd.DataFrame:
    cond = squareform(D, checks=False)
    Z = linkage(cond, method=linkage_name)
    rows = []
    for threshold in sampled_thresholds_from_linkage(Z):
        clusters = fcluster(Z, t=float(threshold), criterion="distance")
        stats = {**cluster_size_stats(clusters), **cluster_level_stats(clusters, mean_levels)}
        rows.append(
            {
                "target": target,
                "metric": metric,
                "linkage": linkage_name,
                "t": float(threshold),
                **stats,
                "objective": objective(stats),
            }
        )
    return pd.DataFrame(rows)


def load_target_series(facilities: list[str]) -> dict[str, dict[str, np.ndarray]]:
    df = pd.read_csv(FL_DATA, low_memory=False, dtype={PROVNUM_COL: str})
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    if "STATE" in df.columns:
        df = df[df["STATE"] == "FL"].copy()
    out = {}
    for target in TARGETS:
        series = build_min_per_resident_series(df, target)
        out[target] = {p: series[p] for p in facilities if p in series}
    return out


def save_metric_correlation_outputs() -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        matrices = load_base_matrices(target)
        vectors = {metric: upper_triangle_values(D) for metric, D in matrices.items()}
        corr = pd.DataFrame(index=BASE_METRICS, columns=BASE_METRICS, dtype=float)
        for a in BASE_METRICS:
            for b in BASE_METRICS:
                corr.loc[a, b] = float(pd.Series(vectors[a]).corr(pd.Series(vectors[b]), method="spearman"))
                rows.append(
                    {
                        "target": target,
                        "metric_a": a,
                        "metric_b": b,
                        "spearman_correlation": corr.loc[a, b],
                    }
                )
        save_heatmap(
            corr,
            WEEK7_DIR / f"metric_distance_correlation_heatmap_{target}.png",
            f"{target.upper()} distance-matrix correlation",
        )
    out = pd.DataFrame(rows)
    out.to_csv(WEEK7_DIR / "metric_distance_correlations.csv", index=False)
    return out


def save_heatmap(corr: pd.DataFrame, out_path: Path, title: str) -> None:
    labels = [METRIC_LABELS.get(m, m) for m in corr.index]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title(title)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            val = corr.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="black", fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman correlation")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_ablation_search(facilities: list[str], target_series: dict[str, dict[str, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_rows = []
    for target in TARGETS:
        print(f"[Week 7] Ablation search for {target.upper()}...")
        matrices = load_base_matrices(target)
        mean_levels = facility_mean_levels(facilities, target_series[target])
        for metric in BASE_METRICS:
            print(f"  - {metric}")
            all_rows.append(evaluate_matrix(target, metric, matrices[metric], facilities, mean_levels))
        for name, recipe in ABLATION_COMBINATIONS.items():
            print(f"  - {name}")
            D = combine_distance_matrices([(weight, matrices[metric]) for weight, metric in recipe])
            all_rows.append(evaluate_matrix(target, name, D, facilities, mean_levels))

    summary = pd.concat(all_rows, ignore_index=True)
    summary["objective_rank_within_setup"] = (
        summary.groupby(["target", "metric", "linkage"])["objective"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    best = (
        summary.sort_values(["target", "metric", "linkage", "objective", "t"])
        .groupby(["target", "metric", "linkage"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    summary.to_csv(WEEK7_DIR / "ablation_search_summary.csv", index=False)
    best.to_csv(WEEK7_DIR / "ablation_best_configurations.csv", index=False)
    return summary, best


def weight_grid(step: float = WEIGHT_STEP) -> list[tuple[str, list[tuple[float, str]]]]:
    if step <= 0 or step >= 1:
        raise ValueError("WEEK7_WEIGHT_STEP must be between 0 and 1.")
    values = [round(i * step, 2) for i in range(1, int(1 / step))]
    combos = []
    for w_dtw in values:
        for w_corr in values:
            w_level = round(1.0 - w_dtw - w_corr, 2)
            if w_level < step or w_level > 1.0 - step:
                continue
            label = (
                f"grid_clean_dtw{int(round(w_dtw * 100)):02d}_"
                f"corr{int(round(w_corr * 100)):02d}_level{int(round(w_level * 100)):02d}"
            )
            combos.append((label, [(w_dtw, "dtw_z"), (w_corr, "corr_z"), (w_level, "level_diff")]))
    return combos


def run_weight_sensitivity(facilities: list[str], target_series: dict[str, dict[str, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    grid = weight_grid()
    print(f"[Week 7] Clean-composite weight grid: {len(grid)} combinations at step {WEIGHT_STEP:g}.")
    for target in TARGETS:
        print(f"[Week 7] Weight sensitivity for {target.upper()}...")
        matrices = load_base_matrices(target)
        mean_levels = facility_mean_levels(facilities, target_series[target])
        for idx, (label, recipe) in enumerate(grid, start=1):
            if idx == 1 or idx % 25 == 0 or idx == len(grid):
                print(f"  - {target.upper()} grid {idx}/{len(grid)}")
            D = combine_distance_matrices([(weight, matrices[metric]) for weight, metric in recipe])
            best = evaluate_matrix(target, label, D, facilities, mean_levels).sort_values("objective").iloc[0]
            row = best.to_dict()
            for weight, metric in recipe:
                row[f"weight_{metric}"] = weight
            rows.append(row)
    summary = pd.DataFrame(rows)
    top = (
        summary.sort_values(["target", "objective", "median_level_range", "largest_cluster_size"])
        .groupby("target", as_index=False)
        .head(20)
        .reset_index(drop=True)
    )
    summary.to_csv(WEEK7_DIR / "weight_sensitivity_summary.csv", index=False)
    top.to_csv(WEEK7_DIR / "weight_sensitivity_top_configurations.csv", index=False)
    return summary, top


def parse_clean_grid_metric(metric: str) -> list[tuple[float, str]]:
    parts = metric.replace("grid_clean_", "").split("_")
    weights = {}
    for part in parts:
        if part.startswith("dtw"):
            weights["dtw_z"] = int(part.replace("dtw", "")) / 100.0
        elif part.startswith("corr"):
            weights["corr_z"] = int(part.replace("corr", "")) / 100.0
        elif part.startswith("level"):
            weights["level_diff"] = int(part.replace("level", "")) / 100.0
    required = ["dtw_z", "corr_z", "level_diff"]
    if any(metric_name not in weights for metric_name in required):
        raise ValueError(f"Cannot parse clean-grid metric: {metric}")
    return [(weights[metric_name], metric_name) for metric_name in required]


def format_threshold_label(t: float) -> str:
    if np.isclose(t, round(t)):
        return str(int(round(t)))
    return f"{t:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def load_source_dataframe() -> pd.DataFrame:
    df = pd.read_csv(FL_DATA, low_memory=False, dtype={PROVNUM_COL: str})
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    if "STATE" in df.columns:
        df = df[df["STATE"] == "FL"].copy()
    return df


def build_dates_per_fac(df: pd.DataFrame, facilities: list[str], series_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for prov in facilities:
        if prov not in series_dict:
            continue
        g = df[df[PROVNUM_COL] == prov].sort_values(DATE_COL)
        out[prov] = g[DATE_COL].values[: len(series_dict[prov])]
    return out


def facility_stats_for_target(facilities: list[str], series_dict: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for prov in facilities:
        vals = np.asarray(series_dict.get(prov, []), dtype=float)
        if vals.size == 0:
            continue
        rows.append(
            {
                PROVNUM_COL: prov,
                "series_days": int(vals.size),
                "mean_min_per_resident": float(np.mean(vals)),
                "median_min_per_resident": float(np.median(vals)),
                "std_min_per_resident": float(np.std(vals, ddof=0)),
                "min_min_per_resident": float(np.min(vals)),
                "max_min_per_resident": float(np.max(vals)),
                "range_min_per_resident": float(np.max(vals) - np.min(vals)),
                "zero_day_fraction": float(np.mean(vals <= 0)),
            }
        )
    return pd.DataFrame(rows)


def top_value(series: pd.Series) -> str:
    s = series.dropna().astype(str)
    s = s[s.str.strip() != ""]
    if s.empty:
        return ""
    return s.value_counts().idxmax()


def make_cluster_label(row: pd.Series, level_low: float, level_high: float, vol_high: float, target: str) -> str:
    mean_level = float(row["mean_of_facility_means"])
    volatility = float(row["mean_daily_volatility"])
    if mean_level <= level_low:
        level = f"lower {target.upper()} level"
    elif mean_level >= level_high:
        level = f"higher {target.upper()} level"
    else:
        level = f"moderate {target.upper()} level"
    vol = "high volatility" if volatility >= vol_high else "stable-to-moderate volatility"
    parts = [level, vol]
    if float(row.get("mean_zero_day_fraction", 0.0)) >= 0.01:
        parts.append("zero-day signal")
    return " / ".join(parts)


def save_selected_temporal_plots(
    out_dir: Path,
    target: str,
    assign_df: pd.DataFrame,
    series_dict: dict[str, np.ndarray],
    dates_per_fac: dict[str, np.ndarray],
) -> None:
    temporal_dir = out_dir / "temporal"
    temporal_dir.mkdir(parents=True, exist_ok=True)
    for cluster_id in sorted(assign_df["cluster"].unique()):
        provnums = assign_df[assign_df["cluster"] == cluster_id][PROVNUM_COL].tolist()
        fig, ax = plt.subplots(figsize=(10, 4))
        aligned_values = []
        aligned_x = None
        for prov in provnums:
            vals = np.asarray(series_dict.get(prov, []), dtype=float)
            if vals.size == 0:
                continue
            dates = dates_per_fac.get(prov)
            n = min(len(dates), len(vals)) if dates is not None else len(vals)
            x = dates[:n] if dates is not None else np.arange(n)
            ax.plot(x, vals[:n], alpha=0.22, linewidth=0.9, color="#6f8fb9")
            if aligned_x is None or n < len(aligned_x):
                aligned_x = x
            aligned_values.append(vals[:n])
        if aligned_values and aligned_x is not None:
            n_common = min(len(v) for v in aligned_values)
            stack = np.vstack([v[:n_common] for v in aligned_values])
            x_common = aligned_x[:n_common]
            mean_line = np.nanmean(stack, axis=0)
            lower = np.nanpercentile(stack, 10, axis=0)
            upper = np.nanpercentile(stack, 90, axis=0)
            if len(aligned_values) >= 3:
                ax.fill_between(x_common, lower, upper, color="#3b9c78", alpha=0.18, label="10-90% band")
            ax.plot(x_common, mean_line, color="#17233c", linewidth=2.4, label="Cluster mean")
        if any(np.any(np.asarray(series_dict.get(prov, []), dtype=float) <= 0) for prov in provnums):
            ax.axhline(0, color="#ba4a42", linewidth=1.2, linestyle="--", alpha=0.8, label="Zero staffing line")
        ax.set_title(f"Week 7 selected {target.upper()} - Cluster {cluster_id} ({len(provnums)} facilities)")
        ax.set_xlabel("Date")
        ax.set_ylabel(f"{target.upper()} minutes per resident")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        plt.xticks(rotation=25)
        fig.tight_layout()
        fig.savefig(temporal_dir / f"cluster_{int(cluster_id):03d}_n{len(provnums):03d}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)


def save_selected_cluster_profiles(
    facilities: list[str],
    target_series: dict[str, dict[str, np.ndarray]],
    weight_top: pd.DataFrame,
) -> None:
    print("[Week 7] Saving selected clean-composite cluster profiles...")
    df = load_source_dataframe()
    meta_cols = [PROVNUM_COL]
    for col in ["PROVNAME", "CITY", "COUNTY_NAME", "overall_rating"]:
        if col in df.columns:
            meta_cols.append(col)
    df_meta = (
        df[meta_cols]
        .drop_duplicates(PROVNUM_COL)
        .set_index(PROVNUM_COL)
        .reindex(facilities)
        .reset_index()
    )
    selected_rows = []

    selected_root = WEEK7_DIR / "selected_clean_composite_clusters"
    selected_root.mkdir(parents=True, exist_ok=True)

    for target in TARGETS:
        best = weight_top[weight_top["target"] == target].sort_values("objective").iloc[0]
        recipe = parse_clean_grid_metric(str(best.metric))
        matrices = load_base_matrices(target)
        D = combine_distance_matrices([(weight, matrices[metric]) for weight, metric in recipe])
        cond = squareform(D, checks=False)
        Z = linkage(cond, method=str(best.linkage))
        clusters = fcluster(Z, t=float(best.t), criterion="distance")

        scenario_name = (
            f"{target}_{best.metric}_{best.linkage}_t{format_threshold_label(float(best.t))}"
        )
        out_dir = selected_root / scenario_name
        out_dir.mkdir(parents=True, exist_ok=True)

        assign_df = pd.DataFrame({PROVNUM_COL: facilities, "cluster": clusters})
        fac_stats = facility_stats_for_target(facilities, target_series[target])
        enriched = assign_df.merge(fac_stats, on=PROVNUM_COL, how="left").merge(df_meta, on=PROVNUM_COL, how="left")
        enriched.to_csv(out_dir / "facility_cluster_stats.csv", index=False)
        assign_df.to_csv(out_dir / "cluster_assignment.csv", index=False)

        cluster_summary = (
            enriched.groupby("cluster", as_index=False)
            .agg(
                n_facilities=(PROVNUM_COL, "size"),
                mean_of_facility_means=("mean_min_per_resident", "mean"),
                median_of_facility_means=("mean_min_per_resident", "median"),
                std_of_facility_means=("mean_min_per_resident", "std"),
                mean_daily_volatility=("std_min_per_resident", "mean"),
                median_daily_volatility=("std_min_per_resident", "median"),
                mean_zero_day_fraction=("zero_day_fraction", "mean"),
                min_facility_mean=("mean_min_per_resident", "min"),
                max_facility_mean=("mean_min_per_resident", "max"),
                top_county=("COUNTY_NAME", top_value) if "COUNTY_NAME" in enriched.columns else (PROVNUM_COL, "size"),
                mean_overall_rating=("overall_rating", "mean") if "overall_rating" in enriched.columns else (PROVNUM_COL, "size"),
            )
        )
        cluster_summary["mean_range"] = cluster_summary["max_facility_mean"] - cluster_summary["min_facility_mean"]
        level_low = cluster_summary["mean_of_facility_means"].quantile(0.33)
        level_high = cluster_summary["mean_of_facility_means"].quantile(0.67)
        vol_high = cluster_summary["mean_daily_volatility"].quantile(0.75)
        cluster_summary["cluster_label"] = cluster_summary.apply(
            lambda row: make_cluster_label(row, level_low, level_high, vol_high, target),
            axis=1,
        )
        cluster_summary["review_flag"] = np.where(
            (cluster_summary["mean_zero_day_fraction"] >= 0.01)
            | (cluster_summary["mean_range"] >= cluster_summary["mean_range"].quantile(0.85))
            | (cluster_summary["mean_daily_volatility"] >= vol_high),
            "review",
            "",
        )
        cols = [
            "cluster",
            "cluster_label",
            "review_flag",
            "n_facilities",
            "mean_of_facility_means",
            "median_of_facility_means",
            "mean_daily_volatility",
            "mean_zero_day_fraction",
            "min_facility_mean",
            "max_facility_mean",
            "mean_range",
            "top_county",
            "mean_overall_rating",
        ]
        cluster_summary = cluster_summary[cols].sort_values(["n_facilities", "cluster"], ascending=[False, True])
        cluster_summary.to_csv(out_dir / "cluster_profile_table.csv", index=False)
        cluster_summary[cluster_summary["review_flag"] == "review"].to_csv(out_dir / "clusters_for_manual_review.csv", index=False)

        dates_per_fac = build_dates_per_fac(df, facilities, target_series[target])
        save_selected_temporal_plots(out_dir, target, assign_df, target_series[target], dates_per_fac)

        selected_rows.append(
            {
                "target": target,
                "scenario_name": scenario_name,
                "metric": best.metric,
                "linkage": best.linkage,
                "threshold": float(best.t),
                "objective": float(best.objective),
                "weight_dtw_z": float(best.weight_dtw_z),
                "weight_corr_z": float(best.weight_corr_z),
                "weight_level_diff": float(best.weight_level_diff),
                "num_clusters": int(best.num_clusters),
                "largest_cluster_size": int(best.largest_cluster_size),
                "median_level_range": float(best.median_level_range),
                "cluster_profile_table": str(out_dir / "cluster_profile_table.csv"),
            }
        )
        print(f"  - {target.upper()}: {scenario_name}")

    pd.DataFrame(selected_rows).to_csv(selected_root / "selected_scenarios.csv", index=False)


def metric_group(metric: str) -> str:
    if metric in BASE_METRICS:
        return "Single metric"
    if "ablation" in metric:
        return "Ablation composite"
    return "Clean composite"


def save_story_figures(ablation_best: pd.DataFrame, weight_summary: pd.DataFrame) -> None:
    for target in TARGETS:
        target_best = ablation_best[ablation_best["target"] == target].copy()
        target_best["label"] = target_best["metric"].map(lambda m: METRIC_LABELS.get(m, m))
        target_best["group"] = target_best["metric"].map(metric_group)
        order = [
            "dtw_z",
            "corr_z",
            "euclidean_z",
            "euclidean_raw",
            "level_diff",
            "clean_shape_level",
            "clean_level_heavy",
            "clean_shape_heavy",
            "raw_only_ablation",
            "z_only_ablation",
            "both_euclidean_ablation",
        ]
        target_best["order"] = target_best["metric"].map({m: i for i, m in enumerate(order)})
        plot_df = target_best.sort_values("order")

        fig, axes = plt.subplots(2, 2, figsize=(15, 9))
        colors = plot_df["group"].map(
            {
                "Single metric": "#6f8fb9",
                "Clean composite": "#3b9c78",
                "Ablation composite": "#d28f3d",
            }
        )
        x = np.arange(len(plot_df))
        for ax, col, title, ylabel in [
            (axes[0, 0], "objective", "Overall selection objective", "Objective, lower is better"),
            (axes[0, 1], "median_level_range", "Within-cluster level tightness", "Median level range"),
            (axes[1, 0], "largest_cluster_size", "Dominant-cluster risk", "Largest cluster size"),
            (axes[1, 1], "singleton_fraction", "Singleton-cluster risk", "Singleton fraction"),
        ]:
            ax.bar(x, plot_df[col], color=colors)
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xticks(x)
            ax.set_xticklabels(plot_df["label"], rotation=35, ha="right", fontsize=8)
            ax.grid(True, axis="y", alpha=0.25)
        fig.suptitle(
            f"{target.upper()}: single metrics versus cleaner composite metrics",
            fontsize=15,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(WEEK7_DIR / f"single_vs_composite_story_{target}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        red_metrics = ["clean_shape_level", "raw_only_ablation", "z_only_ablation", "both_euclidean_ablation"]
        red_df = target_best[target_best["metric"].isin(red_metrics)].copy()
        red_df["label"] = red_df["metric"].map(lambda m: METRIC_LABELS.get(m, m))
        red_df = red_df.set_index("metric").loc[red_metrics].reset_index()
        fig, ax1 = plt.subplots(figsize=(11, 5))
        x = np.arange(len(red_df))
        ax1.bar(x - 0.2, red_df["objective"], width=0.4, color="#3b9c78", label="Objective")
        ax1.set_ylabel("Objective, lower is better")
        ax1.grid(True, axis="y", alpha=0.25)
        ax2 = ax1.twinx()
        ax2.plot(x + 0.2, red_df["median_level_range"], color="#ba4a42", marker="o", linewidth=2, label="Median level range")
        ax2.set_ylabel("Median level range")
        ax1.set_xticks(x)
        ax1.set_xticklabels(red_df["label"], rotation=20, ha="right")
        ax1.set_title(f"{target.upper()}: Euclidean redundancy ablation")
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + lines2, labels + labels2, loc="upper left")
        fig.tight_layout()
        fig.savefig(WEEK7_DIR / f"redundancy_ablation_{target}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        wdf = weight_summary[weight_summary["target"] == target].copy()
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        scatter = axes[0].scatter(
            wdf["weight_level_diff"],
            wdf["objective"],
            c=wdf["weight_dtw_z"],
            s=45,
            cmap="viridis",
            alpha=0.8,
        )
        axes[0].set_title("Objective by level weight")
        axes[0].set_xlabel("Level-difference weight")
        axes[0].set_ylabel("Objective, lower is better")
        fig.colorbar(scatter, ax=axes[0], label="DTW weight")

        axes[1].scatter(wdf["weight_level_diff"], wdf["median_level_range"], c="#ba4a42", alpha=0.75)
        axes[1].set_title("Level tightness by level weight")
        axes[1].set_xlabel("Level-difference weight")
        axes[1].set_ylabel("Median level range")

        axes[2].scatter(wdf["weight_level_diff"], wdf["num_clusters"], c="#6f8fb9", alpha=0.75)
        axes[2].axhspan(TARGET_CLUSTER_RANGE[0], TARGET_CLUSTER_RANGE[1], color="#3b9c78", alpha=0.15)
        axes[2].set_title("Cluster count by level weight")
        axes[2].set_xlabel("Level-difference weight")
        axes[2].set_ylabel("Number of clusters")

        selected = wdf.sort_values(["objective", "median_level_range", "largest_cluster_size"]).iloc[0]
        for ax, y_col in [
            (axes[0], "objective"),
            (axes[1], "median_level_range"),
            (axes[2], "num_clusters"),
        ]:
            ax.scatter(
                [selected["weight_level_diff"]],
                [selected[y_col]],
                marker="*",
                s=230,
                color="#f2c94c",
                edgecolor="#17233c",
                linewidth=1.1,
                zorder=5,
                label="Selected grid weight",
            )
            ax.annotate(
                f"{selected['weight_level_diff']:.2f} level",
                xy=(selected["weight_level_diff"], selected[y_col]),
                xytext=(6, 8),
                textcoords="offset points",
                fontsize=8,
                color="#17233c",
            )
        if target == "rn":
            nearby = wdf[
                (np.isclose(wdf["weight_dtw_z"], 0.10))
                & (np.isclose(wdf["weight_corr_z"], 0.05))
                & (np.isclose(wdf["weight_level_diff"], 0.85))
            ]
            if not nearby.empty:
                option = nearby.iloc[0]
                for ax, y_col in [
                    (axes[0], "objective"),
                    (axes[1], "median_level_range"),
                    (axes[2], "num_clusters"),
                ]:
                    ax.scatter(
                        [option["weight_level_diff"]],
                        [option[y_col]],
                        marker="D",
                        s=80,
                        color="#ba4a42",
                        edgecolor="white",
                        linewidth=0.8,
                        zorder=5,
                        label="Nearby 85% level option",
                    )

        for ax in axes:
            ax.grid(True, alpha=0.25)
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            by_label = dict(zip(labels, handles))
            axes[0].legend(by_label.values(), by_label.keys(), loc="best", fontsize=8)
        fig.suptitle(
            f"{target.upper()}: clean-composite weight sensitivity (5% grid)",
            fontsize=15,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(WEEK7_DIR / f"weight_sensitivity_{target}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def write_interpretation_notes(correlations: pd.DataFrame, ablation_best: pd.DataFrame, weight_top: pd.DataFrame) -> None:
    lines = [
        "# Week 7 Diagnostics Interpretation Notes",
        "",
        "These notes summarize the new Week 7 diagnostics. They are generated from Week 6 distance matrices and are exploratory only.",
        "",
    ]
    for target in TARGETS:
        corr_pair = correlations[
            (correlations["target"] == target)
            & (correlations["metric_a"] == "euclidean_z")
            & (correlations["metric_b"] == "euclidean_raw")
        ]["spearman_correlation"].iloc[0]
        best_ablation = (
            ablation_best[(ablation_best["target"] == target) & (~ablation_best["metric"].isin(BASE_METRICS))]
            .sort_values("objective")
            .iloc[0]
        )
        best_weight = weight_top[weight_top["target"] == target].sort_values("objective").iloc[0]
        lines.extend(
            [
                f"## {target.upper()}",
                "",
                f"- Spearman correlation between raw Euclidean and standardized Euclidean distance matrices: `{corr_pair:.3f}`.",
                f"- Best Week 7 ablation/composite candidate: `{best_ablation.metric}` with objective `{best_ablation.objective:.2f}`, `{int(best_ablation.num_clusters)}` clusters, largest cluster `{int(best_ablation.largest_cluster_size)}`, median level range `{best_ablation.median_level_range:.2f}`.",
                f"- Best clean three-component weight grid candidate: `{best_weight.metric}` with DTW `{best_weight.weight_dtw_z:.2f}`, correlation `{best_weight.weight_corr_z:.2f}`, level difference `{best_weight.weight_level_diff:.2f}`, objective `{best_weight.objective:.2f}`.",
                "",
            ]
        )
    (WEEK7_DIR / "week7_diagnostic_interpretation_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    facilities = load_facilities()
    target_series = load_target_series(facilities)
    correlations = save_metric_correlation_outputs()
    ablation_summary, ablation_best = run_ablation_search(facilities, target_series)
    weight_summary, weight_top = run_weight_sensitivity(facilities, target_series)
    save_selected_cluster_profiles(facilities, target_series, weight_top)
    save_story_figures(ablation_best, weight_summary)
    write_interpretation_notes(correlations, ablation_best, weight_top)

    print(f"Saved Week 7 diagnostics to: {WEEK7_DIR}")
    print(f"Ablation rows: {len(ablation_summary):,}")
    print(f"Weight sensitivity rows: {len(weight_summary):,}")


if __name__ == "__main__":
    main()
