"""
Week 7 - Generate manuscript-style master report.

Run this only after:
  python "week 7/code/week7_1_metric_diagnostics_and_story.py"

The report is intentionally written as an unsupervised exploratory clustering
report. It discusses implications for later prediction, but it does not claim
that deep learning, transfer learning, or Bayesian prediction has been done.

Outputs:
- reports and documents/master_report.md
- reports and documents/master_report.html, if pandoc is available
- reports and documents/master_report.docx, if pandoc is available
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.vq import kmeans2


ROOT = Path(__file__).resolve().parents[2]
WEEK7_DIR = ROOT / 'week 7' / 'visualizations'
WEEK7_SELECTED_DIR = WEEK7_DIR / "selected_clean_composite_clusters"
WEEK6_DIR = ROOT / 'week 6' / 'visualizations'
REPORT_DIR = ROOT / 'week 7' / 'documents'
FIGURE_DIR = REPORT_DIR / "figures"
HTML_CSS_PATH = REPORT_DIR / "master_report.css"

BASE_METRICS = ["dtw_z", "corr_z", "euclidean_z", "euclidean_raw", "level_diff"]
TARGETS = ["cna", "rn"]

METRIC_NAMES = {
    "dtw_z": "DTW on standardized trajectories",
    "corr_z": "Correlation distance on standardized trajectories",
    "euclidean_z": "Euclidean distance on standardized trajectories",
    "euclidean_raw": "Raw Euclidean distance",
    "level_diff": "Mean level difference",
    "clean_shape_level": "Pre-grid clean composite candidate",
    "clean_level_heavy": "Pre-grid level-heavy composite candidate",
    "clean_shape_heavy": "Pre-grid shape-heavy composite candidate",
    "raw_only_ablation": "Raw-Euclidean ablation composite",
    "z_only_ablation": "Standardized-Euclidean ablation composite",
    "both_euclidean_ablation": "Both-Euclidean ablation composite",
}

REQUIRED_WEEK7_FILES = [
    "metric_distance_correlations.csv",
    "ablation_best_configurations.csv",
    "weight_sensitivity_summary.csv",
    "weight_sensitivity_top_configurations.csv",
    "single_vs_composite_story_cna.png",
    "single_vs_composite_story_rn.png",
    "redundancy_ablation_cna.png",
    "redundancy_ablation_rn.png",
    "weight_sensitivity_cna.png",
    "weight_sensitivity_rn.png",
    "selected_clean_composite_clusters/selected_scenarios.csv",
]


def require_outputs() -> None:
    missing = [name for name in REQUIRED_WEEK7_FILES if not (WEEK7_DIR / name).exists()]
    if missing:
        joined = "\n".join(f"- {name}" for name in missing)
        raise FileNotFoundError(
            "Week 7 outputs are missing. Run week7_1_metric_diagnostics_and_story.py first.\n"
            f"Missing files:\n{joined}"
        )


def fmt(value, digits: int = 2) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def table(headers: list[str], rows: list[list[object]]) -> str:
    def clean(value) -> str:
        return str(value).replace("|", "\\|")

    lines = [
        "| " + " | ".join(clean(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(clean(v) for v in row) + " |")
    return "\n".join(lines)


def copy_report_figures() -> dict[str, str]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {}
    figure_names = {
        "metric_distance_correlation_heatmap_cna.png": "metric_distance_correlation_heatmap_cna.png",
        "metric_distance_correlation_heatmap_rn.png": "metric_distance_correlation_heatmap_rn.png",
        "single_vs_composite_story_cna.png": "single_vs_composite_story_cna.png",
        "single_vs_composite_story_rn.png": "single_vs_composite_story_rn.png",
        "redundancy_ablation_cna.png": "euclidean_redundancy_ablation_cna.png",
        "redundancy_ablation_rn.png": "euclidean_redundancy_ablation_rn.png",
        "weight_sensitivity_cna.png": "composite_weight_sensitivity_cna.png",
        "weight_sensitivity_rn.png": "composite_weight_sensitivity_rn.png",
    }
    for src_name, dst_name in figure_names.items():
        src = WEEK7_DIR / src_name
        dst = FIGURE_DIR / dst_name
        shutil.copy2(src, dst)
        mapping[src_name] = f"figures/{dst.name}"
    return mapping


def copy_representative_temporal_figures() -> dict[str, str]:
    scenarios = load_selected_scenarios()
    mapping = {}
    if scenarios.empty:
        return mapping
    for scenario in scenarios.itertuples(index=False):
        target = str(scenario.target)
        profile_path = Path(scenario.cluster_profile_table)
        scenario_dir = profile_path.parent
        if not profile_path.exists():
            continue
        profile = pd.read_csv(profile_path)
        picks = []
        largest = profile.sort_values(["n_facilities", "cluster"], ascending=[False, True]).iloc[0]
        picks.append(("largest", int(largest.cluster), int(largest.n_facilities)))
        high_zero = profile.sort_values(["mean_zero_day_fraction", "n_facilities"], ascending=[False, False]).iloc[0]
        if float(high_zero.mean_zero_day_fraction) >= 0.01 and int(high_zero.cluster) != int(largest.cluster):
            picks.append(("zero_day_signal", int(high_zero.cluster), int(high_zero.n_facilities)))
        multi_facility_high_level = profile[profile["n_facilities"] >= 3].sort_values(
            "mean_of_facility_means", ascending=False
        )
        high_level = (
            multi_facility_high_level.iloc[0]
            if not multi_facility_high_level.empty
            else profile.sort_values("mean_of_facility_means", ascending=False).iloc[0]
        )
        if int(high_level.cluster) not in {p[1] for p in picks}:
            picks.append(("high_level", int(high_level.cluster), int(high_level.n_facilities)))

        for label, cluster_id, n_facilities in picks[:3]:
            src = scenario_dir / "temporal" / f"cluster_{cluster_id:03d}_n{n_facilities:03d}.png"
            if not src.exists():
                continue
            dst = FIGURE_DIR / f"temporal_{target}_{label}_cluster_{cluster_id:03d}.png"
            shutil.copy2(src, dst)
            mapping[f"{target}_{label}"] = f"figures/{dst.name}"
    return mapping


def write_html_css() -> None:
    HTML_CSS_PATH.write_text(
        """
body {
  max-width: 1180px;
  margin: 2.5rem auto;
  padding: 0 2rem;
  font-family: Georgia, "Times New Roman", serif;
  line-height: 1.55;
  color: #1f2933;
}
h1, h2, h3 {
  font-family: Arial, Helvetica, sans-serif;
  color: #17233c;
}
img {
  display: block;
  max-width: 100%;
  height: auto;
  margin: 1.25rem auto 0.5rem auto;
}
table {
  display: block;
  width: 100%;
  overflow-x: auto;
  border-collapse: collapse;
  margin: 1rem 0 1.35rem 0;
  font-size: 0.92rem;
}
th, td {
  border: 1px solid #d7dde8;
  padding: 0.45rem 0.55rem;
  vertical-align: top;
}
th {
  background: #eef3f8;
  font-family: Arial, Helvetica, sans-serif;
}
em {
  color: #3d4d63;
}
""".strip()
        + "\n",
        encoding="utf-8",
    )


def euclidean_redundancy_text(corr_value: float) -> str:
    if corr_value >= 0.85:
        return (
            "This is strong evidence that the two Euclidean variants carry overlapping "
            "pairwise information. Keeping both in the same composite metric would require "
            "an empirical reason, because otherwise the composite may double-count one idea."
        )
    if corr_value >= 0.60:
        return (
            "This is moderate evidence of overlap. The two Euclidean variants are not identical, "
            "but they are related enough that an ablation comparison is needed before both are kept."
        )
    return (
        "This suggests that the two Euclidean variants are not simply duplicates in this dataset. "
        "They may still need ablation testing, but the redundancy concern is weaker."
    )


def best_rows(ablation_best: pd.DataFrame, target: str) -> tuple[pd.Series, pd.Series]:
    sub = ablation_best[ablation_best["target"] == target].copy()
    best_single = sub[sub["metric"].isin(BASE_METRICS)].sort_values("objective").iloc[0]
    best_composite = sub[~sub["metric"].isin(BASE_METRICS)].sort_values("objective").iloc[0]
    return best_single, best_composite


def formula_for_metric(metric: str) -> str:
    formulas = {
        "dtw_z": "`d_DTW(z_i,z_j) = min_path sum abs(z_i[a] - z_j[b])`",
        "corr_z": "`d_corr(z_i,z_j) = 1 - corr(z_i, z_j)`",
        "euclidean_z": "`d_E,z(z_i,z_j) = sqrt(sum_t (z_i[t] - z_j[t])^2)`",
        "euclidean_raw": "`d_E,raw(x_i,x_j) = sqrt(sum_t (x_i[t] - x_j[t])^2)`",
        "level_diff": "`d_level(x_i,x_j) = abs(mean(x_i) - mean(x_j))`",
    }
    return formulas.get(metric, metric)


def load_selected_scenarios() -> pd.DataFrame:
    path = WEEK7_SELECTED_DIR / "selected_scenarios.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_profile_summary(target: str) -> list[list[object]]:
    scenarios = load_selected_scenarios()
    if scenarios.empty:
        return []
    match = scenarios[scenarios["target"] == target]
    if match.empty:
        return []
    path = Path(match.iloc[0]["cluster_profile_table"])
    if not path.exists():
        return []
    df = pd.read_csv(path).head(8)
    rows = []
    for row in df.itertuples(index=False):
        rows.append(
            [
                int(getattr(row, "cluster")),
                int(getattr(row, "n_facilities")),
                getattr(row, "cluster_label", ""),
                fmt(getattr(row, "mean_of_facility_means", np.nan)),
                fmt(getattr(row, "mean_daily_volatility", np.nan)),
                fmt(getattr(row, "mean_range", np.nan)),
                fmt(getattr(row, "mean_overall_rating", np.nan)),
            ]
        )
    return rows


def summarize_rating_validation() -> list[list[object]]:
    scenarios = load_selected_scenarios()
    if scenarios.empty:
        return []
    rows = []
    for scenario in scenarios.itertuples(index=False):
        path = Path(scenario.cluster_profile_table)
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "mean_overall_rating" not in df.columns or df["mean_overall_rating"].dropna().empty:
            continue
        target = str(scenario.target).upper()
        low = df.sort_values("mean_of_facility_means").head(5)
        high = df.sort_values("mean_of_facility_means", ascending=False).head(5)
        zero = df[df["mean_zero_day_fraction"] >= 0.01]
        rows.append(
            [
                target,
                "Lowest staffing-level clusters",
                fmt(low["mean_of_facility_means"].mean()),
                fmt(low["mean_overall_rating"].mean()),
                int(low["n_facilities"].sum()),
            ]
        )
        rows.append(
            [
                target,
                "Highest staffing-level clusters",
                fmt(high["mean_of_facility_means"].mean()),
                fmt(high["mean_overall_rating"].mean()),
                int(high["n_facilities"].sum()),
            ]
        )
        if not zero.empty:
            rows.append(
                [
                    target,
                    "Zero-day signal clusters",
                    fmt(zero["mean_of_facility_means"].mean()),
                    fmt(zero["mean_overall_rating"].mean()),
                    int(zero["n_facilities"].sum()),
                ]
            )
    return rows


def statistical_validation_rows() -> list[list[object]]:
    scenarios = load_selected_scenarios()
    rows = []
    if scenarios.empty:
        return rows
    for scenario in scenarios.itertuples(index=False):
        fac_path = Path(scenario.cluster_profile_table).parent / "facility_cluster_stats.csv"
        if not fac_path.exists():
            continue
        df = pd.read_csv(fac_path)
        if "overall_rating" not in df.columns:
            continue
        df["overall_rating"] = pd.to_numeric(df["overall_rating"], errors="coerce")
        df["mean_min_per_resident"] = pd.to_numeric(df["mean_min_per_resident"], errors="coerce")
        valid = df.dropna(subset=["overall_rating", "cluster", "mean_min_per_resident"])
        groups = [g["overall_rating"].to_numpy(dtype=float) for _, g in valid.groupby("cluster") if len(g) >= 2]
        if len(groups) >= 2:
            h_stat, p_value = stats.kruskal(*groups)
            test_text = f"Kruskal-Wallis H={h_stat:.2f}, p={p_value:.4g}"
        else:
            test_text = "Not enough rated clusters"
        if len(valid) >= 3:
            rho, rho_p = stats.spearmanr(valid["mean_min_per_resident"], valid["overall_rating"], nan_policy="omit")
            corr_text = f"Spearman rho={rho:.3f}, p={rho_p:.4g}"
        else:
            corr_text = "Not enough rated facilities"
        rows.append([str(scenario.target).upper(), int(valid.shape[0]), test_text, corr_text])
    return rows


def zero_day_rows() -> list[list[object]]:
    scenarios = load_selected_scenarios()
    rows = []
    if scenarios.empty:
        return rows
    for scenario in scenarios.itertuples(index=False):
        profile_path = Path(scenario.cluster_profile_table)
        if not profile_path.exists():
            continue
        df = pd.read_csv(profile_path)
        flagged = df[df["mean_zero_day_fraction"] >= 0.01].sort_values(
            ["mean_zero_day_fraction", "n_facilities"], ascending=[False, False]
        )
        for row in flagged.head(5).itertuples(index=False):
            rows.append(
                [
                    str(scenario.target).upper(),
                    int(row.cluster),
                    int(row.n_facilities),
                    getattr(row, "cluster_label", ""),
                    fmt(row.mean_zero_day_fraction, 3),
                    fmt(row.mean_of_facility_means),
                    fmt(row.mean_overall_rating),
                ]
            )
    return rows


def objective_from_stats(
    row: pd.Series,
    singleton_multiplier: float = 1.0,
    level_multiplier: float = 1.0,
    size_multiplier: float = 1.0,
) -> float:
    level_scale = max(float(row.get("level_range_scale", 1.0)), 1e-12)
    cluster_cv = float(row.get("cluster_size_cv", 0.0))
    if not np.isfinite(cluster_cv):
        cluster_cv = 2.0
    return float(
        1.5 * size_multiplier * abs(float(row["num_clusters"]) - 25)
        + 1.25 * size_multiplier * abs(float(row["median_cluster_size"]) - 25)
        + 55.0 * singleton_multiplier * float(row["singleton_fraction"])
        + 12.0 * size_multiplier * cluster_cv
        + max(float(row["largest_cluster_size"]) - 90, 0) / 1.5 * size_multiplier
        + 45.0 * level_multiplier * (float(row["median_level_range"]) / level_scale)
        + 18.0 * level_multiplier * (float(row["max_level_range"]) / level_scale)
    )


def penalty_sensitivity_rows(weight_summary: pd.DataFrame) -> list[list[object]]:
    variants = [
        ("Default objective", 1.0, 1.0, 1.0),
        ("Singleton penalty -20%", 0.8, 1.0, 1.0),
        ("Singleton penalty +20%", 1.2, 1.0, 1.0),
        ("Level penalties -20%", 1.0, 0.8, 1.0),
        ("Level penalties +20%", 1.0, 1.2, 1.0),
        ("Size-balance penalties -20%", 1.0, 1.0, 0.8),
        ("Size-balance penalties +20%", 1.0, 1.0, 1.2),
    ]
    rows = []
    for target in TARGETS:
        sub = weight_summary[weight_summary["target"] == target].copy()
        if sub.empty:
            continue
        for variant, singleton_mult, level_mult, size_mult in variants:
            scored = sub.copy()
            scored["sensitivity_objective"] = scored.apply(
                lambda r: objective_from_stats(
                    r,
                    singleton_multiplier=singleton_mult,
                    level_multiplier=level_mult,
                    size_multiplier=size_mult,
                ),
                axis=1,
            )
            best = scored.sort_values(
                ["sensitivity_objective", "median_level_range", "largest_cluster_size"]
            ).iloc[0]
            rows.append(
                [
                    target.upper(),
                    variant,
                    fmt(best.weight_dtw_z, 2),
                    fmt(best.weight_corr_z, 2),
                    fmt(best.weight_level_diff, 2),
                    fmt(best.sensitivity_objective),
                    int(best.num_clusters),
                    int(best.largest_cluster_size),
                    fmt(best.median_level_range),
                ]
            )
    return rows


def cluster_quality_from_labels(df: pd.DataFrame, labels: pd.Series | np.ndarray) -> dict:
    data = df.copy()
    data["_baseline_cluster"] = np.asarray(labels)
    sizes = data.groupby("_baseline_cluster").size()
    level = pd.to_numeric(data["mean_min_per_resident"], errors="coerce")
    scale = float(np.nanpercentile(level, 90) - np.nanpercentile(level, 10))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    ranges = data.groupby("_baseline_cluster")["mean_min_per_resident"].agg(lambda s: s.max() - s.min())
    mean_size = float(sizes.mean()) if len(sizes) else 0.0
    std_size = float(sizes.std(ddof=0)) if len(sizes) else 0.0
    stats_row = pd.Series(
        {
            "num_clusters": int(len(sizes)),
            "singleton_fraction": float(sizes.eq(1).sum() / len(sizes)) if len(sizes) else 0.0,
            "largest_cluster_size": int(sizes.max()) if len(sizes) else 0,
            "median_cluster_size": float(sizes.median()) if len(sizes) else 0.0,
            "cluster_size_cv": float(std_size / mean_size) if mean_size > 0 else np.nan,
            "median_level_range": float(ranges.median()) if len(ranges) else 0.0,
            "max_level_range": float(ranges.max()) if len(ranges) else 0.0,
            "level_range_scale": scale,
        }
    )
    return {
        "num_clusters": int(stats_row["num_clusters"]),
        "largest_cluster_size": int(stats_row["largest_cluster_size"]),
        "median_cluster_size": float(stats_row["median_cluster_size"]),
        "median_level_range": float(stats_row["median_level_range"]),
        "max_level_range": float(stats_row["max_level_range"]),
        "objective": objective_from_stats(stats_row),
    }


def normalize_matrix_for_report(D: np.ndarray) -> np.ndarray:
    D = np.asarray(D, dtype=float)
    finite = D[np.isfinite(D)]
    if finite.size == 0:
        return np.zeros_like(D)
    lo = float(np.nanmin(finite))
    hi = float(np.nanmax(finite))
    if not np.isfinite(hi - lo) or hi <= lo:
        return np.zeros_like(D)
    return (D - lo) / (hi - lo)


def mean_within_cluster_shape_distance(target: str, df: pd.DataFrame, labels: pd.Series | np.ndarray) -> float:
    facilities_path = WEEK6_DIR / "week6_facilities.csv"
    dtw_path = WEEK6_DIR / "matrices" / f"{target}__dtw_z.npy"
    corr_path = WEEK6_DIR / "matrices" / f"{target}__corr_z.npy"
    if not facilities_path.exists() or not dtw_path.exists() or not corr_path.exists():
        return np.nan
    matrix_facilities = pd.read_csv(facilities_path, dtype={"PROVNUM": str})["PROVNUM"].tolist()
    matrix_index = {prov: idx for idx, prov in enumerate(matrix_facilities)}
    provnums = df["PROVNUM"].astype(str).tolist()
    indices = [matrix_index.get(prov) for prov in provnums]
    if any(idx is None for idx in indices):
        return np.nan
    D_shape = 0.5 * normalize_matrix_for_report(np.load(dtw_path)) + 0.5 * normalize_matrix_for_report(np.load(corr_path))
    labels_array = np.asarray(labels)
    values = []
    for cluster_id in pd.unique(labels_array):
        members = np.where(labels_array == cluster_id)[0]
        if len(members) < 2:
            continue
        matrix_members = np.asarray([indices[m] for m in members], dtype=int)
        sub = D_shape[np.ix_(matrix_members, matrix_members)]
        tri = sub[np.triu_indices_from(sub, k=1)]
        tri = tri[np.isfinite(tri)]
        if tri.size:
            values.append(float(np.mean(tri)))
    return float(np.mean(values)) if values else np.nan


def baseline_comparison_rows() -> list[list[object]]:
    scenarios = load_selected_scenarios()
    rows = []
    if scenarios.empty:
        return rows
    for scenario in scenarios.itertuples(index=False):
        fac_path = Path(scenario.cluster_profile_table).parent / "facility_cluster_stats.csv"
        if not fac_path.exists():
            continue
        df = pd.read_csv(fac_path)
        df["overall_rating"] = pd.to_numeric(df.get("overall_rating"), errors="coerce")
        target = str(scenario.target).upper()
        baselines: list[tuple[str, str, np.ndarray | pd.Series]] = [
            ("Selected composite clustering", "Full trajectory distances: shape + level", df["cluster"]),
            (
                "Naive level tertiles",
                "Facility mean only",
                pd.qcut(df["mean_min_per_resident"], 3, labels=False, duplicates="drop"),
            ),
            (
                "Naive 25 level quantiles",
                "Facility mean only",
                pd.qcut(df["mean_min_per_resident"].rank(method="first"), 25, labels=False, duplicates="drop"),
            ),
        ]
        feature_cols = [
            "mean_min_per_resident",
            "std_min_per_resident",
            "range_min_per_resident",
            "zero_day_fraction",
        ]
        features = df[feature_cols].astype(float)
        z = (features - features.mean()) / features.std(ddof=0).replace(0, 1)
        try:
            _, kmeans_labels = kmeans2(z.to_numpy(), 25, minit="points", seed=7, iter=50)
            baselines.append(("K-means on summary features", "Static summary features only", kmeans_labels))
        except Exception:
            pass

        for method, information_used, labels in baselines:
            q = cluster_quality_from_labels(df, labels)
            shape_distance = mean_within_cluster_shape_distance(str(scenario.target), df, labels)
            rows.append(
                [
                    target,
                    method,
                    information_used,
                    int(q["num_clusters"]),
                    int(q["largest_cluster_size"]),
                    fmt(q["median_level_range"]),
                    fmt(q["max_level_range"]),
                    fmt(shape_distance, 3),
                    fmt(q["objective"]),
                ]
            )
    return rows


def baseline_comparison_rows_for_target(target: str) -> list[list[object]]:
    target_upper = target.upper()
    rows = []
    for row in baseline_comparison_rows():
        if row[0] == target_upper:
            rows.append(row[1:])
    return rows


def outlier_diagnostic_rows() -> list[list[object]]:
    scenarios = load_selected_scenarios()
    rows = []
    if scenarios.empty:
        return rows
    for scenario in scenarios.itertuples(index=False):
        fac_path = Path(scenario.cluster_profile_table).parent / "facility_cluster_stats.csv"
        if not fac_path.exists():
            continue
        df = pd.read_csv(fac_path)
        max_threshold = float(df["max_min_per_resident"].quantile(0.99))
        range_threshold = float(df["range_min_per_resident"].quantile(0.99))
        rows.append(
            [
                str(scenario.target).upper(),
                int(df.shape[0]),
                int((df["zero_day_fraction"] > 0).sum()),
                fmt(df["zero_day_fraction"].max(), 3),
                fmt(max_threshold),
                int((df["max_min_per_resident"] > max_threshold).sum()),
                fmt(range_threshold),
                int((df["range_min_per_resident"] > range_threshold).sum()),
            ]
        )
    return rows


def build_report() -> str:
    require_outputs()
    figures = copy_report_figures()
    temporal_figures = copy_representative_temporal_figures()

    correlations = pd.read_csv(WEEK7_DIR / "metric_distance_correlations.csv")
    ablation_best = pd.read_csv(WEEK7_DIR / "ablation_best_configurations.csv")
    weight_summary = pd.read_csv(WEEK7_DIR / "weight_sensitivity_summary.csv")
    weight_top = pd.read_csv(WEEK7_DIR / "weight_sensitivity_top_configurations.csv")
    selected_scenarios = load_selected_scenarios()

    lines: list[str] = []
    lines.extend(
        [
            "# Master Report: Composite Metric Time-Series Clustering for Nursing Home Staffing",
            "",
            "## Executive Summary",
            "",
            "This report develops an unsupervised clustering framework for Florida Q2 2025 nursing home staffing trajectories. The goal is to create interpretable facility groups that are similar in both temporal staffing behavior and staffing intensity, so that downstream predictive models can later share information within operationally meaningful groups rather than across dissimilar facilities.",
            "",
            "The main finding is that single distance metrics are insufficient. Shape-oriented metrics capture daily movement but can ignore staffing magnitude; level-oriented metrics create level-tight groups but ignore temporal behavior. The recommended primary approach is a clean three-component composite distance using DTW, correlation distance, and mean level difference with complete linkage. The selected CNA weights are 25% DTW, 10% correlation, and 65% level difference. The selected RN weights are 10% DTW, 10% correlation, and 80% level difference.",
            "",
            "These selected weights should be interpreted as representative choices from a stable level-heavy composite region rather than universal constants.",
            "",
            "The analysis first defines the staffing trajectories and individual distance metrics, then evaluates single-metric limitations, composite specifications, Euclidean redundancy, optimized weight sensitivity, baseline comparisons, and healthcare interpretability.",
            "",
            "## 1. Purpose and Scope",
            "",
            "This project studies daily staffing-quality trajectories for Florida nursing home facilities in Q2 2025. The two staffing outcomes are Certified Nursing Assistant (CNA) minutes per resident and Registered Nurse (RN) minutes per resident. Each facility is represented as a time series, and the goal is to group facilities with similar staffing behavior.",
            "",
            "The analysis is an unsupervised exploratory clustering study. It does not train predictive, deep learning, transfer learning, or Bayesian models. The purpose is to make the clustering method clear and defensible so that facility groups are meaningful before they are used in any downstream modeling.",
            "",
            "The downstream motivation is information sharing. If future predictive models borrow information across facilities, the groups should contain facilities that are genuinely similar in both day-to-day staffing behavior and actual staffing intensity. Poorly defined clusters can create negative transfer, where information from dissimilar facilities harms rather than helps prediction.",
            "",
            "The central research idea is that no single distance metric fully describes a staffing trajectory. Some metrics capture temporal shape, some capture absolute staffing level, and some capture synchronized day-to-day movement. The composite metric is designed to combine complementary information while avoiding redundant components.",
            "",
            "## 2. Data and Staffing Outcomes",
            "",
            "For each facility and day, staffing hours are converted to minutes per resident using the resident census. The resulting daily series is interpreted as a staffing-output trajectory. CNA and RN are analyzed separately because they represent different staffing roles and may show different facility-level behavior.",
            "",
            "This exploratory pipeline keeps the observed daily staffing values rather than smoothing or winsorizing them before clustering. This choice preserves potential reporting-quality signals, including zero-day observations, but it also means that extreme values can affect standardized distances, correlation distances, and raw Euclidean distances. Zero-day fractions, facility-level maxima, and facility-level ranges are therefore reported as diagnostics rather than hidden during preprocessing.",
            "",
            "The clustering task asks: which facilities have similar staffing patterns over time? A useful cluster should be interpretable in both shape and level. In other words, facilities in one cluster should not only move similarly over time, but should also have comparable staffing intensity when level is important.",
            "",
        ]
    )

    outlier_rows = outlier_diagnostic_rows()
    if outlier_rows:
        lines.extend(
            [
                "The table below summarizes the main outlier and reporting-anomaly checks available from the selected cluster outputs. These diagnostics do not replace a full cleaning sensitivity analysis, but they make the current treatment transparent.",
                "",
                table(
                    [
                        "Outcome",
                        "Facilities",
                        "Facilities with any zero day",
                        "Maximum zero-day fraction",
                        "99th pct. facility max",
                        "Facilities above 99th pct. max",
                        "99th pct. facility range",
                        "Facilities above 99th pct. range",
                    ],
                    outlier_rows,
                ),
                "",
                "A formal confirmatory analysis should rerun the full distance-matrix pipeline after prespecified outlier rules, such as winsorizing extreme daily values and separately excluding likely reporting-error zero days. That sensitivity run is needed before treating the selected clusters as final operational strata.",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Individual Distance Metrics",
            "",
            "Let $x_i=(x_{i1},\\ldots,x_{iT})$ be the raw staffing trajectory for facility $i$, and let $z_i$ be the standardized version of that trajectory. The individual metrics are:",
            "",
            table(
                ["Metric", "Formula", "Interpretation", "Main limitation"],
                [
                    [
                        "DTW on standardized trajectories",
                        formula_for_metric("dtw_z"),
                        "Captures similar temporal shape even when peaks or dips are shifted in time.",
                        "Can over-align trajectories and may ignore absolute staffing level.",
                    ],
                    [
                        "Correlation distance",
                        formula_for_metric("corr_z"),
                        "Captures co-movement or similar up-and-down pattern.",
                        "Can treat facilities as similar even if one has much higher staffing level.",
                    ],
                    [
                        "Standardized Euclidean",
                        formula_for_metric("euclidean_z"),
                        "Measures pointwise distance after removing facility-specific mean and scale.",
                        "Mostly shape-oriented; raw staffing intensity is removed.",
                    ],
                    [
                        "Raw Euclidean",
                        formula_for_metric("euclidean_raw"),
                        "Measures pointwise absolute staffing difference.",
                        "Can be dominated by level and may be sensitive to timing mismatch.",
                    ],
                    [
                        "Mean level difference",
                        formula_for_metric("level_diff"),
                        "Measures difference in average staffing intensity.",
                        "Ignores temporal volatility and daily trajectory shape.",
                    ],
                ],
            ),
            "",
            "The composite distance is defined as:",
            "",
            r"$$D_w(i,j)=\sum_{m=1}^{M} w_m \widetilde{d}_m(i,j), \qquad \sum_{m=1}^{M}w_m=1,\quad w_m\ge 0,$$",
            "",
            "where $\\widetilde{d}_m$ is a normalized distance matrix for component metric $m$. Each component distance matrix is normalized to a common 0-to-1 scale before weighting using min-max scaling over the off-diagonal facility-pair distances, so no component dominates only because of its numerical magnitude.",
            "",
            "## 4. Clustering Criteria and Linkage",
            "",
            "The clustering solution is selected using practical criteria rather than a single abstract score. The target is approximately 20 to 30 clusters, with reasonable median and mean cluster size, few singleton clusters, no overwhelmingly dominant cluster, and limited within-cluster staffing-level range. These criteria are designed to make the clusters useful for interpretation and for later information sharing.",
            "",
            "Hierarchical clustering was evaluated with single, average, and complete linkage. Complete linkage is preferred for the selected solutions because it is stricter about within-cluster similarity:",
            "",
            r"$$D_{complete}(A,B)=\max_{i\in A,\,j\in B}D_w(i,j).$$",
            "",
            "Single linkage can create chain effects, where a large cluster forms through a sequence of weak pairwise connections. Average linkage can still produce a dominant cluster when many facilities are moderately close. Complete linkage reduces this risk by requiring every facility in a merged group to remain reasonably close to the others, which better matches the goal of compact and interpretable facility groups.",
            "",
            "The objective score used to rank candidate thresholds is:",
            "",
            "```text\nO = 1.5*abs(K - 25)\n  + 1.25*abs(median_cluster_size - 25)\n  + 55*singleton_fraction\n  + 12*cluster_size_CV\n  + max(largest_cluster_size - 90, 0)/1.5\n  + 45*(median_level_range / level_spread)\n  + 18*(max_level_range / level_spread)\n```",
            "",
            "where $K$ is the number of clusters, $\\tilde{n}$ is median cluster size, $s$ is singleton-cluster fraction, $CV_n$ is the coefficient of variation of cluster sizes, $n_{\\max}$ is largest cluster size, $\\tilde{R}_{level}$ is median within-cluster level range, $R_{\\max,level}$ is maximum within-cluster level range, and $S_{level}$ is the 90th-to-10th percentile spread of facility mean staffing levels. The largest-cluster penalty begins above 90 facilities because 30 facilities per cluster is the upper target size and three times that size represents a potentially dominant cluster.",
            "",
            "The 20-to-30 cluster target is a practical exploratory choice rather than a fixed healthcare rule. Florida has roughly 687 usable facilities in this analysis, so 25 clusters gives an average size near 27 facilities per cluster. This is large enough to estimate cluster-level summaries and potential priors for later information sharing, while still small enough to avoid mixing facilities with very different staffing behavior. Fewer clusters would risk over-broad groups; many more clusters would create small or singleton groups that are hard to interpret and less useful for downstream model training.",
            "",
            "The penalty coefficients are intentionally practical rather than theoretically unique. They encode the working preference for roughly 25 compact clusters, limited singleton formation, and tight within-cluster staffing levels. Because these coefficients are partly subjective, they should be interpreted as a transparent selection rule rather than a universal statistical optimum.",
            "",
            "## 5. Metric Redundancy Check",
            "",
            "Raw Euclidean and standardized Euclidean come from the same Euclidean formula, so they may partly duplicate information. A distance-matrix correlation analysis checks whether these components behave similarly across all facility pairs. If two distance matrices are highly correlated, including both may double-count one idea in the composite metric.",
            "",
            f"![CNA distance-matrix correlation heatmap]({figures['metric_distance_correlation_heatmap_cna.png']})",
            "",
            "*Figure 1. CNA distance-matrix correlation heatmap. The heatmap shows nuanced redundancy: standardized Euclidean largely follows shape/co-movement information, while raw Euclidean is closer to level-oriented information, supporting the cleaner DTW-correlation-level composite.*",
            "",
            f"![RN distance-matrix correlation heatmap]({figures['metric_distance_correlation_heatmap_rn.png']})",
            "",
            "*Figure 2. RN distance-matrix correlation heatmap. RN metric relationships are evaluated separately because RN trajectories have different level and volatility behavior; the same redundancy logic supports a cleaner final composite.*",
            "",
        ]
    )

    raw_z_corr = {}
    for target in TARGETS:
        raw_z_corr[target] = correlations[
            (correlations["target"] == target)
            & (correlations["metric_a"] == "euclidean_z")
            & (correlations["metric_b"] == "euclidean_raw")
        ]["spearman_correlation"].iloc[0]
    lines.extend(
        [
            f"Raw-versus-standardized Euclidean correlations are near zero in both outcomes: CNA = {fmt(raw_z_corr['cna'], 3)} and RN = {fmt(raw_z_corr['rn'], 3)}.",
            "",
            "The observed raw-versus-standardized Euclidean correlations are near zero, so those two Euclidean variants are not direct duplicates of each other. However, the full heatmaps show that standardized Euclidean overlaps strongly with correlation-style shape information, while raw Euclidean overlaps with level-oriented information. The cleaner primary composite therefore uses DTW, correlation distance, and mean level difference, while Euclidean variants remain useful as sensitivity comparisons.",
            "",
            "## 6. Single Metrics Versus Composite Metrics",
            "",
            "The key comparison figure contrasts single metrics, fixed pre-grid composite candidates, and Euclidean ablation candidates. Lower objective is better. The objective summarizes the practical selection criteria used in this exploratory clustering stage: target cluster count, reasonable cluster size, low singleton fraction, no dominant cluster, and within-cluster level tightness.",
            "",
            f"![CNA single metrics versus composite metrics]({figures['single_vs_composite_story_cna.png']})",
            "",
            "*Figure 3. CNA single-metric versus pre-grid composite comparison. Shape-only metrics have weaker level tightness, while level-only metrics ignore daily temporal behavior; composite candidates provide a more balanced trade-off before final weight optimization.*",
            "",
            f"![RN single metrics versus composite metrics]({figures['single_vs_composite_story_rn.png']})",
            "",
            "*Figure 4. RN single-metric versus pre-grid composite comparison. Shape-only metrics have weaker level tightness, while level-only metrics ignore daily temporal behavior; composite candidates provide a more balanced trade-off before final weight optimization.*",
            "",
        ]
    )

    comparison_rows = []
    for target in TARGETS:
        single, comp = best_rows(ablation_best, target)
        comparison_rows.append(
            [
                target.upper(),
                METRIC_NAMES.get(single.metric, single.metric),
                fmt(single.objective),
                int(single.num_clusters),
                int(single.largest_cluster_size),
                fmt(single.median_level_range),
                METRIC_NAMES.get(comp.metric, comp.metric),
                fmt(comp.objective),
                int(comp.num_clusters),
                int(comp.largest_cluster_size),
                fmt(comp.median_level_range),
            ]
        )
    lines.extend(
        [
            table(
                [
                    "Outcome",
                    "Best single metric",
                    "Single objective",
                    "Single clusters",
                    "Single largest cluster",
                    "Single median level range",
                    "Best pre-grid composite candidate",
                    "Pre-grid composite objective",
                    "Pre-grid composite clusters",
                    "Pre-grid composite largest cluster",
                    "Pre-grid composite median level range",
                ],
                comparison_rows,
            ),
            "",
            "The main interpretation is not only which objective is smallest. Mean level difference performs well on level tightness because it is optimized for level only. However, this is not a fair full-trajectory solution: it ignores daily movement and produces more clusters than the target range. It should therefore be treated as a level-only benchmark, not as the preferred time-series clustering method.",
            "",
            "The purpose of the composite metric is not to win every individual diagnostic. Rather, it is to avoid the major failure mode of each single metric: shape-only metrics can ignore staffing magnitude, while level-only metrics can ignore daily temporal behavior.",
            "",
            "The pre-grid composite objectives in this section are not the final selected objectives. They are fixed baseline composite specifications used to test the story that combining shape and level can improve the practical trade-off. The final selected clean composites are chosen later through the 5% weight-grid search, so their objective values are expected to differ.",
            "",
            "## 7. Euclidean Ablation Results",
            "",
            "The ablation analysis tests whether adding raw Euclidean, standardized Euclidean, or both improves the fixed pre-grid clean composite candidate. This step is important because each composite component should represent a distinct type of information.",
            "",
            f"![CNA Euclidean redundancy ablation]({figures['redundancy_ablation_cna.png']})",
            "",
            "*Figure 5. CNA Euclidean ablation. This fixed pre-grid ablation tests whether adding Euclidean variants improves the clean composite enough to justify extra complexity.*",
            "",
            f"![RN Euclidean redundancy ablation]({figures['redundancy_ablation_rn.png']})",
            "",
            "*Figure 6. RN Euclidean ablation. This is a fixed pre-grid diagnostic rather than final model selection; after clean-grid optimization, the selected RN clean composite reaches a lower objective than the fixed Euclidean-ablation candidates shown here.*",
            "",
        ]
    )

    ablation_rows = []
    for target in TARGETS:
        sub = ablation_best[
            (ablation_best["target"] == target)
            & (ablation_best["metric"].isin(["clean_shape_level", "raw_only_ablation", "z_only_ablation", "both_euclidean_ablation"]))
        ].sort_values("objective")
        for row in sub.itertuples(index=False):
            ablation_rows.append(
                [
                    target.upper(),
                    METRIC_NAMES.get(row.metric, row.metric),
                    fmt(row.objective),
                    int(row.num_clusters),
                    int(row.largest_cluster_size),
                    fmt(row.median_level_range),
                    fmt(row.singleton_fraction, 3),
                ]
            )
    lines.extend(
        [
            table(
                ["Outcome", "Candidate", "Objective", "Clusters", "Largest cluster", "Median level range", "Singleton fraction"],
                ablation_rows,
            ),
            "",
            "The ablation results in this section compare fixed pre-grid candidates only; they should not be interpreted as outperforming the final optimized clean composite selected in Section 8.",
            "",
            "A cleaner composite is preferable when it performs similarly to or better than a larger composite, because it is easier to explain scientifically. A larger composite is justified only if it produces a clearly better clustering trade-off.",
            "",
            "## 8. Weight Sensitivity",
            "",
            "The earlier clean-composite candidates are fixed baseline specifications. The final selected clean composites are chosen after the 5% weight-grid search below, so their objective values differ from the pre-grid candidates in Sections 6 and 7.",
            "",
            "An optimized clean three-component composite is evaluated using a 5% weight grid over DTW, correlation distance, and mean level difference. This creates 171 candidate weight combinations for each outcome. The sensitivity analysis asks how clustering changes when more weight is assigned to temporal shape versus staffing level.",
            "",
            "The final selected weights are taken from the optimized clean-composite grid, not from the earlier fixed pre-grid comparisons. The pre-grid results are used only to motivate the composite idea, while the grid-search results provide the recommended operational clustering specifications.",
            "",
            "The defensible conclusion is a level-heavy composite region, not a uniquely optimal ratio. For this staffing application, level coherence is operationally central, but nonzero temporal-shape weights remain necessary to avoid grouping facilities with similar averages but different daily behavior.",
            "",
            f"![CNA clean-composite weight sensitivity]({figures['weight_sensitivity_cna.png']})",
            "",
            "*Figure 7. CNA optimized clean-composite weight sensitivity. The figure shows that the strongest CNA solutions come from a level-heavy region while still retaining temporal-shape information through DTW and correlation distance.*",
            "",
            f"![RN clean-composite weight sensitivity]({figures['weight_sensitivity_rn.png']})",
            "",
            "*Figure 8. RN optimized clean-composite weight sensitivity. RN clustering favors an even stronger level component, supporting the interpretation that staffing intensity is central for operationally coherent RN groups.*",
            "",
        ]
    )

    weight_rows = []
    for target in TARGETS:
        sub = weight_top[weight_top["target"] == target].sort_values("objective").head(5)
        for row in sub.itertuples(index=False):
            weight_rows.append(
                [
                    target.upper(),
                    fmt(row.weight_dtw_z, 2),
                    fmt(row.weight_corr_z, 2),
                    fmt(row.weight_level_diff, 2),
                    fmt(row.objective),
                    int(row.num_clusters),
                    int(row.largest_cluster_size),
                    fmt(row.median_level_range),
                ]
            )
    lines.extend(
        [
            table(
                ["Outcome", "DTW weight", "Correlation weight", "Level weight", "Objective", "Clusters", "Largest cluster", "Median level range"],
                weight_rows,
            ),
            "",
            "Because the objective contains practical penalty weights, the table below re-scores all clean-composite grid candidates after changing major penalty groups by 20% in either direction. This checks whether the selected ratios are stable or whether a nearby configuration would become preferable under reasonable changes to the ranking rule.",
            "",
            table(
                [
                    "Outcome",
                    "Penalty setting",
                    "DTW weight",
                    "Correlation weight",
                    "Level weight",
                    "Re-scored objective",
                    "Clusters",
                    "Largest cluster",
                    "Median level range",
                ],
                penalty_sensitivity_rows(weight_summary),
            ),
            "",
            "The sensitivity check supports the level-heavy conclusion but also shows that the exact ratio should not be overinterpreted. CNA is stable under these perturbations except when size-balance penalties are reduced, where a nearby level-heavier option becomes competitive. RN alternates between 10% DTW, 10% correlation, 80% level and the nearby 10% DTW, 5% correlation, 85% level option under some penalty changes. The defensible conclusion is therefore a level-heavy composite region, not one uniquely optimal ratio.",
            "",
            "For the staffing application, level weight is not just a mathematical tuning parameter. It represents how strongly the clustering should require facilities in the same group to operate at comparable staffing intensity. Shape weights represent similarity in temporal movement. The final recommendation should balance both, rather than optimizing one at the expense of interpretability.",
            "",
            "The numerical pattern shows that staffing level receives the largest selected weight for both outcomes. This suggests an important domain insight: for grouping nursing homes, actual staffing intensity matters more than temporal shape alone. Shape remains useful, but it should be combined with level to avoid grouping facilities that fluctuate similarly while operating at very different staffing levels.",
            "",
            "## 9. Baseline Comparisons",
            "",
            "A composite trajectory method should be compared against simple baselines. The table below compares the selected composite clusters with naive level-only groupings and K-means on static facility summaries. These baselines are useful controls, but they do not use the full pairwise trajectory-distance information used by the composite hierarchical clustering.",
            "",
            "Mean shape distance is computed as the mean of cluster-level average within-cluster pairwise distances using an equal-weight normalized combination of DTW and correlation distance. Lower values indicate stronger temporal-pattern coherence. This metric is reported alongside the objective score to avoid selecting a purely level-tight but temporally incoherent clustering solution.",
            "",
            "### CNA Baseline Comparison",
            "",
            table(
                [
                    "Method",
                    "Information used",
                    "Clusters",
                    "Largest cluster",
                    "Median level range",
                    "Max level range",
                    "Mean shape distance",
                    "Objective",
                ],
                baseline_comparison_rows_for_target("cna"),
            ),
            "",
            "### RN Baseline Comparison",
            "",
            table(
                [
                    "Method",
                    "Information used",
                    "Clusters",
                    "Largest cluster",
                    "Median level range",
                    "Max level range",
                    "Mean shape distance",
                    "Objective",
                ],
                baseline_comparison_rows_for_target("rn"),
            ),
            "",
            "The naive three-level baseline is too coarse: it creates very large groups and wide within-group staffing ranges. The 25-quantile level baseline can look strong on level tightness because it is built directly from facility mean staffing, but it is not a time-series clustering method and cannot distinguish facilities with similar mean levels but different temporal behavior. Its lower CNA objective is expected because the quantile baseline is directly organized around facility mean level, but it is not trajectory-aware and therefore does not address the main time-series clustering goal. The mean shape-distance column adds this missing trajectory check by summarizing within-cluster DTW/correlation-style distance. K-means on summary features is a stronger static baseline, yet it still discards the full daily trajectory-distance structure. The selected composite is therefore best interpreted as a trajectory-aware compromise: it is not always the lowest possible level-only score, but it preserves temporal information while keeping level ranges controlled.",
            "",
            "## 10. Selected Exploratory Cluster Profiles",
            "",
            "The following tables summarize the largest clusters from the selected clean-composite solutions. These rule-based labels support interpretation by naming the dominant staffing level and volatility pattern in each cluster. Final presentation labels can be refined after visual review of the temporal plots.",
            "",
        ]
    )

    selected_rows = []
    for row in selected_scenarios.itertuples(index=False):
        selected_rows.append(
            [
                str(row.target).upper(),
                str(row.metric),
                fmt(row.weight_dtw_z, 2),
                fmt(row.weight_corr_z, 2),
                fmt(row.weight_level_diff, 2),
                fmt(row.objective),
                int(row.num_clusters),
                int(row.largest_cluster_size),
                fmt(row.median_level_range),
            ]
        )
    if selected_rows:
        lines.extend(
            [
                table(
                    [
                        "Outcome",
                        "Selected metric",
                        "DTW weight",
                        "Correlation weight",
                        "Level weight",
                        "Objective",
                        "Clusters",
                        "Largest cluster",
                        "Median level range",
                    ],
                    selected_rows,
                ),
                "",
            ]
        )

    lines.extend(
        [
            "",
            "### CNA Primary Cluster Profiles",
            "",
        ]
    )

    cna_rows = load_profile_summary("cna")
    if cna_rows:
        lines.append(
            table(
                ["Cluster", "Facilities", "Cluster label", "Mean level", "Daily volatility", "Mean range", "Mean CMS rating"],
                cna_rows,
            )
        )
    else:
        lines.append("CNA profile table was not available.")

    lines.extend(["", "### RN Primary Cluster Profiles", ""])
    rn_rows = load_profile_summary("rn")
    if rn_rows:
        lines.append(
            table(
                ["Cluster", "Facilities", "Cluster label", "Mean level", "Daily volatility", "Mean range", "Mean CMS rating"],
                rn_rows,
            )
        )
    else:
        lines.append("RN profile table was not available.")

    lines.extend(
        [
            "",
            "### Representative Temporal Cluster Plots",
            "",
            "The temporal plots below show representative selected clusters. They are included to make the cluster interpretation visible rather than relying only on summary tables.",
            "",
        ]
    )
    temporal_caption_map = {
        "cna_largest": "Figure 9. CNA largest selected cluster. This plot shows the most common CNA trajectory group and provides a visual check that the selected composite creates interpretable facility-level patterns.",
        "cna_zero_day_signal": "Figure 10. CNA zero-day signal cluster. This one-facility cluster highlights zero-day or reporting-anomaly behavior that should be audited before operational interpretation.",
        "cna_high_level": "Figure 11. CNA high-level cluster. This plot shows the upper-staffing CNA pattern and helps distinguish genuinely high staffing intensity from shape-only similarity.",
        "rn_largest": "Figure 12. RN largest selected cluster. This plot shows the dominant RN trajectory group and supports interpretation of the final RN cluster profile table.",
        "rn_zero_day_signal": "Figure 13. RN zero-day signal cluster. This plot makes the low/zero RN staffing signal visible, which is important for separating possible staffing problems from reporting problems.",
        "rn_high_level": "Figure 14. RN high-level cluster. This plot illustrates a multi-facility high RN staffing group, avoiding overinterpretation of a singleton high-level outlier.",
    }
    for key, title in [
        ("cna_largest", "CNA largest selected cluster"),
        ("cna_zero_day_signal", "CNA zero-day signal cluster"),
        ("cna_high_level", "CNA high-level cluster"),
        ("rn_largest", "RN largest selected cluster"),
        ("rn_zero_day_signal", "RN zero-day signal cluster"),
        ("rn_high_level", "RN high-level cluster"),
    ]:
        if key in temporal_figures:
            lines.extend(
                [
                    f"![{title}]({temporal_figures[key]})",
                    "",
                    f"*{temporal_caption_map[key]}*",
                    "",
                ]
            )

    lines.extend(
        [
            "Together, these representative plots support the cluster labels: the largest CNA and RN clusters show stable moderate or lower staffing patterns, the zero-day clusters mainly function as audit flags, and the high-level clusters confirm that the composite preserves staffing-intensity differences.",
            "",
            "## 11. Interpretation for Healthcare Staffing",
            "",
            "The healthcare-operational value of clustering is that it converts hundreds of noisy facility trajectories into interpretable groups. A stable moderate-level group, a lower-staffing group, and a high-volatility group have different practical meanings for monitoring. CMS star ratings and other facility descriptors are not used as clustering inputs here; they are used after clustering as descriptive validation signals.",
            "",
            "CMS star ratings provide a useful external descriptive check, but they should not be treated as proof of clinical validity. In the selected clusters, higher staffing-level groups generally have higher average ratings than lower staffing-level groups, while low-level or zero-day-signal groups tend to sit around the lower-to-moderate rating range. This pattern supports the practical meaning of the clusters without overstating the result as causal validation.",
            "",
        ]
    )

    rating_rows = summarize_rating_validation()
    if rating_rows:
        lines.extend(
            [
                table(
                    ["Outcome", "Cluster group", "Mean staffing level", "Mean CMS rating", "Facilities"],
                    rating_rows,
                ),
                "",
            ]
        )

    test_rows = statistical_validation_rows()
    if test_rows:
        lines.extend(
            [
                "The table below adds formal exploratory statistical checks. These tests do not establish causality, but they quantify whether CMS ratings differ across clusters and whether facility-level staffing level is associated with CMS rating.",
                "",
                table(
                    ["Outcome", "Facilities with rating", "Rating difference across clusters", "Facility-level staffing-rating association"],
                    test_rows,
                ),
                "",
            ]
        )

    z_rows = zero_day_rows()
    if z_rows:
        lines.extend(
            [
                "Clusters with nontrivial zero-day fractions should be interpreted carefully. They may represent true low staffing, reporting gaps, or data-quality problems. Rather than silently removing them, the clustering output isolates these facilities for review, which can be useful for data auditing.",
                "",
                table(
                    ["Outcome", "Cluster", "Facilities", "Cluster label", "Zero-day fraction", "Mean level", "Mean CMS rating"],
                    z_rows,
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## 12. Implications for Later Prediction",
            "",
            "The clustering analysis prepares a foundation for downstream predictive modeling without performing prediction in this report. Well-defined clusters can support information sharing by grouping facilities with similar staffing dynamics before forecasting. In later modeling studies, cluster membership can be used to stratify models, share information among similar facilities, or define facility subgroups for Bayesian or deep learning approaches.",
            "",
            "## 13. Limitations and Next Steps",
            "",
            "- The selected weights are optimal within the evaluated 5% grid, not proven globally optimal over all possible continuous weights.",
            "- The objective-score coefficients are transparent but partly subjective. Penalty-weight sensitivity supports the level-heavy region, but the exact selected ratio should be confirmed with broader sensitivity analysis.",
            "- The analysis uses Florida Q2 2025. Temporal robustness should be checked on another quarter, such as Q3 2025, before claiming the weights are stable.",
            "- The exploratory pipeline retains observed zero-day and extreme daily values. A confirmatory analysis should rerun the distance matrices under prespecified winsorization and zero-day exclusion rules.",
            "- Naive baselines show that pure level stratification can be competitive on level-tightness metrics, especially when many level quantiles are allowed. The composite method is justified by preserving trajectory-shape information, so future evaluation should include both level-tightness and temporal-pattern criteria.",
            "- The Euclidean redundancy check does not show strong pairwise redundancy between raw and standardized Euclidean distances in this dataset, but the cleaner three-component composite is still easier to defend as the primary metric because it performs well and has clearer interpretation.",
            "- Cluster labels are rule-based interpretive labels and should be manually reviewed with temporal plots.",
            "- Zero-day clusters may reflect poor staffing, missing reports, or data-quality anomalies; these facilities should be audited before using the clusters as predictive-model strata.",
            "- Additional descriptive validation and confounding assessment can be strengthened using ownership, bed size, chain status, county, deficiencies, staffing-star variables, and resident case-mix measures.",
            "",
            "## 14. Conclusion",
            "",
            "The results support the main research story: single metrics are interpretable but incomplete, while composite metrics combine complementary trajectory information and better match the staffing application. The recommended primary clustering metric is the clean three-component composite. For CNA, the selected weights are 25% DTW, 10% correlation, and 65% level difference, producing 25 clusters with a median within-cluster level range of 14.80. For RN, the selected weights are 10% DTW, 10% correlation, and 80% level difference, producing 25 clusters with a median within-cluster level range of 9.68. Penalty sensitivity suggests these should be treated as representative choices from a level-heavy composite region rather than universal constants. Raw Euclidean remains useful as a sensitivity analysis for absolute pointwise-distance comparison, but the primary manuscript story is cleaner without including both Euclidean variants in the final composite.",
            "",
        ]
    )

    return "\n".join(lines)


def style_master_docx_like_html(docx_path: Path) -> None:
    """Apply the same visual language used by the HTML companion file."""
    try:
        from docx import Document
        from docx.enum.section import WD_ORIENT
        from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Inches, Pt, RGBColor
    except ImportError:
        print("python-docx not available; DOCX styling skipped.")
        return

    def set_cell_shading(cell, fill: str) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        shd = tc_pr.find(qn("w:shd"))
        if shd is None:
            shd = OxmlElement("w:shd")
            tc_pr.append(shd)
        shd.set(qn("w:fill"), fill)

    def set_cell_margins(cell, margin_twips: int = 90) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_mar = tc_pr.first_child_found_in("w:tcMar")
        if tc_mar is None:
            tc_mar = OxmlElement("w:tcMar")
            tc_pr.append(tc_mar)
        for side in ("top", "start", "bottom", "end"):
            node = tc_mar.find(qn(f"w:{side}"))
            if node is None:
                node = OxmlElement(f"w:{side}")
                tc_mar.append(node)
            node.set(qn("w:w"), str(margin_twips))
            node.set(qn("w:type"), "dxa")

    def set_table_borders(table) -> None:
        tbl_pr = table._tbl.tblPr
        borders = tbl_pr.find(qn("w:tblBorders"))
        if borders is None:
            borders = OxmlElement("w:tblBorders")
            tbl_pr.append(borders)
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            tag = qn(f"w:{edge}")
            element = borders.find(tag)
            if element is None:
                element = OxmlElement(f"w:{edge}")
                borders.append(element)
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), "4")
            element.set(qn("w:space"), "0")
            element.set(qn("w:color"), "D7DDE8")

    def set_table_width(table, width_twips: int) -> None:
        tbl_pr = table._tbl.tblPr
        tbl_w = tbl_pr.find(qn("w:tblW"))
        if tbl_w is None:
            tbl_w = OxmlElement("w:tblW")
            tbl_pr.append(tbl_w)
        tbl_w.set(qn("w:w"), str(width_twips))
        tbl_w.set(qn("w:type"), "dxa")

    def set_cell_width(cell, width_twips: int) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_w = tc_pr.find(qn("w:tcW"))
        if tc_w is None:
            tc_w = OxmlElement("w:tcW")
            tc_pr.append(tc_w)
        tc_w.set(qn("w:w"), str(width_twips))
        tc_w.set(qn("w:type"), "dxa")

    def set_table_column_widths(table, widths_twips: list[int]) -> None:
        table.autofit = False
        tbl_grid = table._tbl.tblGrid
        if tbl_grid is None:
            tbl_grid = OxmlElement("w:tblGrid")
            table._tbl.insert(0, tbl_grid)
        for child in list(tbl_grid):
            tbl_grid.remove(child)
        for width in widths_twips:
            grid_col = OxmlElement("w:gridCol")
            grid_col.set(qn("w:w"), str(width))
            tbl_grid.append(grid_col)
        set_table_width(table, sum(widths_twips))
        for row in table.rows:
            for idx, cell in enumerate(row.cells):
                if idx < len(widths_twips):
                    set_cell_width(cell, widths_twips[idx])

    def set_row_keep_together(row) -> None:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = tr_pr.find(qn("w:cantSplit"))
        if cant_split is None:
            tr_pr.append(OxmlElement("w:cantSplit"))

    def set_row_as_repeating_header(row) -> None:
        tr_pr = row._tr.get_or_add_trPr()
        tbl_header = tr_pr.find(qn("w:tblHeader"))
        if tbl_header is None:
            tbl_header = OxmlElement("w:tblHeader")
            tr_pr.append(tbl_header)
        tbl_header.set(qn("w:val"), "true")

    def table_headers(table) -> list[str]:
        if not table.rows:
            return []
        return [cell.text.strip() for cell in table.rows[0].cells]

    def widths_from_weights(weights: list[float]) -> list[int]:
        total = sum(weights)
        if total <= 0:
            return [usable_width_twips // len(weights)] * len(weights)
        widths = [int(usable_width_twips * w / total) for w in weights[:-1]]
        widths.append(usable_width_twips - sum(widths))
        return widths

    def column_weights_for_headers(headers: list[str]) -> list[float] | None:
        if headers[:4] == ["Metric", "Formula", "Interpretation", "Main limitation"]:
            return [0.16, 0.50, 0.17, 0.17]
        if headers[:8] == [
            "Outcome",
            "Facilities",
            "Facilities with any zero day",
            "Maximum zero-day fraction",
            "99th pct. facility max",
            "Facilities above 99th pct. max",
            "99th pct. facility range",
            "Facilities above 99th pct. range",
        ]:
            return [0.08, 0.08, 0.18, 0.14, 0.14, 0.14, 0.12, 0.12]
        if headers[:3] == ["Outcome", "Raw vs standardized Euclidean correlation", "Interpretation"]:
            return [0.09, 0.24, 0.67]
        if headers[:11] == [
            "Outcome",
            "Best single metric",
            "Single objective",
            "Single clusters",
            "Single largest cluster",
            "Single median level range",
            "Best pre-grid composite candidate",
            "Pre-grid composite objective",
            "Pre-grid composite clusters",
            "Pre-grid composite largest cluster",
            "Pre-grid composite median level range",
        ]:
            return [0.06, 0.13, 0.07, 0.07, 0.08, 0.10, 0.19, 0.08, 0.07, 0.08, 0.07]
        if headers[:7] == [
            "Outcome",
            "Candidate",
            "Objective",
            "Clusters",
            "Largest cluster",
            "Median level range",
            "Singleton fraction",
        ]:
            return [0.08, 0.36, 0.10, 0.09, 0.12, 0.15, 0.10]
        if headers[:8] == [
            "Outcome",
            "DTW weight",
            "Correlation weight",
            "Level weight",
            "Objective",
            "Clusters",
            "Largest cluster",
            "Median level range",
        ]:
            return [0.09, 0.12, 0.16, 0.12, 0.12, 0.10, 0.14, 0.15]
        if headers[:9] == [
            "Outcome",
            "Penalty setting",
            "DTW weight",
            "Correlation weight",
            "Level weight",
            "Re-scored objective",
            "Clusters",
            "Largest cluster",
            "Median level range",
        ]:
            return [0.07, 0.25, 0.10, 0.13, 0.10, 0.13, 0.07, 0.08, 0.07]
        if headers[:8] == [
            "Method",
            "Information used",
            "Clusters",
            "Largest cluster",
            "Median level range",
            "Max level range",
            "Mean shape distance",
            "Objective",
        ]:
            return [0.21, 0.30, 0.07, 0.10, 0.11, 0.10, 0.11, 0.10]
        if headers[:9] == [
            "Outcome",
            "Selected metric",
            "DTW weight",
            "Correlation weight",
            "Level weight",
            "Objective",
            "Clusters",
            "Largest cluster",
            "Median level range",
        ]:
            return [0.07, 0.31, 0.09, 0.12, 0.09, 0.09, 0.07, 0.08, 0.08]
        if headers[:7] == [
            "Cluster",
            "Facilities",
            "Cluster label",
            "Mean level",
            "Daily volatility",
            "Mean range",
            "Mean CMS rating",
        ]:
            return [0.08, 0.09, 0.36, 0.11, 0.13, 0.12, 0.11]
        if headers[:5] == ["Outcome", "Cluster group", "Mean staffing level", "Mean CMS rating", "Facilities"]:
            return [0.10, 0.36, 0.18, 0.18, 0.18]
        if headers[:4] == [
            "Outcome",
            "Facilities with rating",
            "Rating difference across clusters",
            "Facility-level staffing-rating association",
        ]:
            return [0.10, 0.17, 0.36, 0.37]
        if headers[:7] == [
            "Outcome",
            "Cluster",
            "Facilities",
            "Cluster label",
            "Zero-day fraction",
            "Mean level",
            "Mean CMS rating",
        ]:
            return [0.08, 0.08, 0.09, 0.39, 0.13, 0.12, 0.11]
        return None

    doc = Document(str(docx_path))

    # HTML uses a wide reading column. Match that by using landscape letter
    # pages with generous but not wasteful margins.
    for section in doc.sections:
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width = Inches(11)
        section.page_height = Inches(8.5)
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    accent = RGBColor(23, 35, 60)
    body = RGBColor(31, 41, 51)
    muted = RGBColor(61, 77, 99)
    usable_width_twips = int((11 - 1.3) * 1440)

    normal = doc.styles["Normal"]
    normal.font.name = "Georgia"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Georgia")
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = body
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)

    for style_name, size, before, after in [
        ("Title", 20, 0, 14),
        ("Heading 1", 15, 16, 7),
        ("Heading 2", 13, 12, 5),
        ("Heading 3", 11.5, 10, 4),
    ]:
        style = doc.styles[style_name]
        style.font.name = "Arial"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = accent
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    caption_style = doc.styles["Caption"] if "Caption" in doc.styles else doc.styles["Normal"]
    if caption_style.name == "Caption":
        caption_style.font.name = "Georgia"
        caption_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Georgia")
        caption_style.font.size = Pt(9.5)
        caption_style.font.italic = True
        caption_style.font.color.rgb = muted

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text.startswith("Figure "):
            paragraph.style = caption_style
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before = Pt(2)
            paragraph.paragraph_format.space_after = Pt(10)
        elif paragraph.style.name == "Image Caption":
            # Pandoc inserts alt text as a separate caption paragraph before
            # our explicit Figure captions. Hide those duplicates in the DOCX.
            paragraph.clear()
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.space_before = Pt(0)
        elif text.startswith("##"):
            # Defensive only; pandoc normally maps markdown headings to styles.
            paragraph.style = doc.styles["Heading 1"]

        for run in paragraph.runs:
            if paragraph.style.name.startswith("Heading") or paragraph.style.name == "Title":
                run.font.name = "Arial"
                run._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
                run.font.color.rgb = accent
            else:
                run.font.name = "Georgia"
                run._element.rPr.rFonts.set(qn("w:eastAsia"), "Georgia")
                if paragraph.style.name == "Caption":
                    run.font.size = Pt(9.5)
                    run.font.italic = True
                    run.font.color.rgb = muted
                else:
                    run.font.size = Pt(10.5)
                    run.font.color.rgb = body

    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True
        set_table_width(table, usable_width_twips)
        set_table_borders(table)
        headers = table_headers(table)
        is_metric_table = headers[:4] == ["Metric", "Formula", "Interpretation", "Main limitation"]
        weights = column_weights_for_headers(headers)
        if weights and len(weights) == len(headers):
            set_table_column_widths(table, widths_from_weights(weights))
        if table.rows:
            set_row_as_repeating_header(table.rows[0])
        if headers[:5] == ["Outcome", "Cluster group", "Mean staffing level", "Mean CMS rating", "Facilities"]:
            previous = table._element.getprevious()
            if previous is not None and previous.tag == qn("w:p"):
                previous_ppr = previous.get_or_add_pPr()
                page_break = previous_ppr.find(qn("w:pageBreakBefore"))
                if page_break is None:
                    previous_ppr.append(OxmlElement("w:pageBreakBefore"))
        for row_idx, row in enumerate(table.rows):
            set_row_keep_together(row)
            for cell_idx, cell in enumerate(row.cells):
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
                set_cell_margins(cell, 90)
                if row_idx == 0:
                    set_cell_shading(cell, "EEF3F8")
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(2)
                    for run in paragraph.runs:
                        run.font.name = "Georgia"
                        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Georgia")
                        run.font.size = Pt(7.8 if is_metric_table and cell_idx == 1 else 8.5)
                        run.font.color.rgb = body
                        if row_idx == 0:
                            run.font.name = "Arial"
                            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
                            run.font.bold = True
                            run.font.color.rgb = accent

    # Keep figures comfortably within the landscape content column. The dense
    # multi-panel figures are allowed to occupy the full width.
    shape_index = 0
    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            drawing_count = len(run._element.xpath(".//w:drawing"))
            for _ in range(drawing_count):
                if shape_index >= len(doc.inline_shapes):
                    break
                shape = doc.inline_shapes[shape_index]
                target_width = Inches(9.7 if shape_index in {2, 3, 6, 7} else 9.5)
                if shape_index in {2, 3, 6, 7} or shape.width > target_width:
                    ratio = target_width / shape.width
                    shape.width = target_width
                    shape.height = int(shape.height * ratio)
                shape_index += 1

    doc.save(str(docx_path))


def run_pandoc(md_path: Path) -> None:
    html_path = REPORT_DIR / "master_report.html"
    docx_path = REPORT_DIR / "master_report.docx"
    pdf_path = REPORT_DIR / "master_report.pdf"
    resource_path = f"{REPORT_DIR}:{FIGURE_DIR}"
    write_html_css()

    commands = [
        [
            "pandoc",
            str(md_path),
            "-o",
            str(html_path),
            "--standalone",
            "--mathml",
            "--css",
            HTML_CSS_PATH.name,
            f"--resource-path={resource_path}",
        ],
        [
            "pandoc",
            str(md_path),
            "-o",
            str(docx_path),
            f"--resource-path={resource_path}",
        ],
    ]
    for cmd in commands:
        try:
            subprocess.run(cmd, check=True, cwd=str(REPORT_DIR))
        except FileNotFoundError:
            print("pandoc not found; only Markdown report was generated.")
            return
    if docx_path.exists():
        style_master_docx_like_html(docx_path)
        try:
            subprocess.run(
                [
                    "soffice",
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(REPORT_DIR),
                    str(docx_path),
                ],
                check=True,
                cwd=str(REPORT_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if pdf_path.exists():
                print(f"Saved report PDF: {pdf_path}")
        except (FileNotFoundError, subprocess.CalledProcessError):
            print("PDF export skipped because LibreOffice/soffice conversion was not available.")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md_path = REPORT_DIR / "master_report.md"
    md_path.write_text(build_report(), encoding="utf-8")
    run_pandoc(md_path)
    print(f"Saved report Markdown: {md_path}")
    if (REPORT_DIR / "master_report.html").exists():
        print(f"Saved report HTML: {REPORT_DIR / 'master_report.html'}")
    if (REPORT_DIR / "master_report.docx").exists():
        print(f"Saved report DOCX: {REPORT_DIR / 'master_report.docx'}")
    if (REPORT_DIR / "master_report.pdf").exists():
        print(f"Saved report PDF: {REPORT_DIR / 'master_report.pdf'}")


if __name__ == "__main__":
    main()
