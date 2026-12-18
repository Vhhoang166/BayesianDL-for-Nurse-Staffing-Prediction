"""
Week 5 — Threshold selection summary (CNA & RN)

Goal
----
Given pre-computed DTW distance matrices (week5_dtw_matrix_*.npy) and the
current CUT_DEPTHS in week5_common.py, compute a compact summary per threshold:
- number of clusters
- number of singleton clusters (clusters of size 1)
- largest / median / mean / std cluster sizes

This provides the missing "decision/support for interpretation" layer:
choose a threshold that is not too low (too many singletons) and not too high
(too coarse).

How to run
-----------
1) Make sure you already ran:
   python "week 5/code/week5_1_compute_dtw_matrix.py"

2) Then run:
   python "week 5/code/week5_4_threshold_summary.py"

Outputs
--------
Saved under: week 5/visualizations/threshold_summary/
- threshold_summary.csv
- threshold_vs_num_clusters.png (per target)
- threshold_vs_singletons.png (per target)
- threshold_vs_largest_cluster.png (per target)
- threshold_vs_singleton_fraction.png (per target)

Tip
----
To test a different set of thresholds, edit CUT_DEPTHS in week5_common.py
(e.g., add 10 or 65) and rerun this script.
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

from week5_common import (
    OUTPUT_DIR,
    CUT_DEPTHS,
    FACILITIES_CSV,
    DTW_MATRIX_CNA,
    DTW_MATRIX_RN,
    PROVNUM_COL,
)


def cluster_size_stats(clusters: np.ndarray) -> dict:
    """
    clusters: array of cluster labels (1..k).
    Returns descriptive stats to support threshold selection.
    """
    s = pd.Series(clusters).value_counts().sort_index()
    num_clusters = int(s.shape[0])
    num_singletons = int((s == 1).sum())
    largest = int(s.max()) if num_clusters > 0 else 0
    median = float(s.median()) if num_clusters > 0 else 0.0
    mean = float(s.mean()) if num_clusters > 0 else 0.0
    std = float(s.std(ddof=0)) if num_clusters > 0 else 0.0

    singleton_fraction = float(num_singletons / num_clusters) if num_clusters > 0 else 0.0
    return {
        "num_clusters": num_clusters,
        "num_singletons": num_singletons,
        "singleton_fraction": singleton_fraction,
        "largest_cluster_size": largest,
        "median_cluster_size": median,
        "mean_cluster_size": mean,
        "std_cluster_size": std,
    }


def recommend_threshold(df: pd.DataFrame) -> pd.DataFrame:
    """
    Heuristic recommendation using a simple score.
    Higher score => more "meaningful" grouping.

    Score idea:
    - prefer low singleton fraction (not too fragmented)
    - prefer moderate/high number of clusters (still has grouping granularity)
    """
    d = df.copy()
    # Avoid log(0). Singleton fraction already in [0,1].
    d["score"] = (1.0 - d["singleton_fraction"]) * np.log(d["num_clusters"] + 1.0)
    # Rank highest score first.
    d["score_rank"] = d["score"].rank(ascending=False, method="min").astype(int)
    return d


def load_facilities_order() -> list:
    facilities_path = os.path.join(OUTPUT_DIR, FACILITIES_CSV)
    facs = pd.read_csv(facilities_path)[PROVNUM_COL].tolist()
    return facs


def summarize_thresholds_for_target(
    target_name: str,
    dtw_matrix_path: str,
    facilities: list,
    cut_depths: list,
) -> pd.DataFrame:
    """
    Build linkage once from the precomputed DTW matrix, then evaluate fcluster
    for each cut-depth t.
    """
    D = np.load(dtw_matrix_path)
    if D.shape[0] != len(facilities) or D.shape[1] != len(facilities):
        raise ValueError(
            f"{target_name}: DTW matrix shape {D.shape} does not match facilities ({len(facilities)})."
        )

    # scipy linkage expects a condensed distance vector; we use squareform
    # on the full matrix for consistency with the other Week 5 scripts.
    cond = squareform(D, checks=False)
    Z = linkage(cond, method="average")

    records = []
    for t in cut_depths:
        clusters = fcluster(Z, t=t, criterion="distance")
        stats = cluster_size_stats(clusters)
        records.append(
            {
                "target": target_name,
                "t": t,
                **stats,
            }
        )
    df = pd.DataFrame(records).sort_values("t")
    df = recommend_threshold(df)
    return df


def plot_threshold_curves(df: pd.DataFrame, out_dir: str, target_name: str) -> None:
    """
    df contains rows for a single target with columns:
    t, num_clusters, num_singletons, largest_cluster_size, singleton_fraction
    """
    d = df.sort_values("t")

    def save_plot(x, y, title, ylabel, filename):
        plt.figure(figsize=(9, 4))
        plt.plot(x, y, marker="o")
        plt.title(title)
        plt.xlabel("Cut-depth t")
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, filename), dpi=180, bbox_inches="tight")
        plt.close()

    t_vals = d["t"].tolist()

    save_plot(
        t_vals,
        d["num_clusters"].tolist(),
        f"{target_name}: threshold vs #clusters",
        "# clusters",
        f"threshold_vs_num_clusters_{target_name}.png",
    )
    save_plot(
        t_vals,
        d["num_singletons"].tolist(),
        f"{target_name}: threshold vs #singletons",
        "# singleton clusters",
        f"threshold_vs_singletons_{target_name}.png",
    )
    save_plot(
        t_vals,
        d["largest_cluster_size"].tolist(),
        f"{target_name}: threshold vs largest cluster size",
        "largest cluster size",
        f"threshold_vs_largest_cluster_{target_name}.png",
    )
    save_plot(
        t_vals,
        d["singleton_fraction"].tolist(),
        f"{target_name}: threshold vs singleton fraction",
        "singleton_fraction",
        f"threshold_vs_singleton_fraction_{target_name}.png",
    )


def main():
    facilities = load_facilities_order()

    out_dir = os.path.join(OUTPUT_DIR, "threshold_summary")
    os.makedirs(out_dir, exist_ok=True)

    # Allow running only one target via env var.
    # Values: "cna", "rn", or empty for both.
    run_target = os.environ.get("WEEK5_THRESHOLD_TARGET", "").strip().lower()

    all_dfs = []

    if run_target in ("", "cna"):
        df_cna = summarize_thresholds_for_target(
            target_name="cna",
            dtw_matrix_path=os.path.join(OUTPUT_DIR, DTW_MATRIX_CNA),
            facilities=facilities,
            cut_depths=CUT_DEPTHS,
        )
        all_dfs.append(df_cna)
        plot_threshold_curves(df_cna, out_dir, "cna")

    if run_target in ("", "rn"):
        df_rn = summarize_thresholds_for_target(
            target_name="rn",
            dtw_matrix_path=os.path.join(OUTPUT_DIR, DTW_MATRIX_RN),
            facilities=facilities,
            cut_depths=CUT_DEPTHS,
        )
        all_dfs.append(df_rn)
        plot_threshold_curves(df_rn, out_dir, "rn")

    summary_df = pd.concat(all_dfs, axis=0).sort_values(["target", "t"]).reset_index(drop=True)
    csv_path = os.path.join(out_dir, "threshold_summary.csv")
    summary_df.to_csv(csv_path, index=False)

    # Print compact recommendation per target.
    for target in summary_df["target"].unique():
        best = summary_df[summary_df["target"] == target].sort_values("score_rank").head(1).iloc[0]
        print(
            f"[Recommendation] target={target}: best t={best['t']} "
            f"(#clusters={best['num_clusters']}, #singletons={best['num_singletons']}, singleton_fraction={best['singleton_fraction']:.3f})"
        )

    print(f"\nDone. Outputs in: {out_dir}")
    print(f"- threshold_summary.csv")


if __name__ == "__main__":
    main()

