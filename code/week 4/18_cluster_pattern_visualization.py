"""
Plot cluster patterns from florida_dtw_cluster_pattern_*.csv.
One figure per target (CNA, RN): mean_value vs WorkDate, one line per cluster.
Saves to visualizations/week4/.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
VIZ_DIR = os.path.join(ROOT, "visualizations")
OUTPUT_DIR = os.path.join(VIZ_DIR, "week4")
os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]


def plot_pattern(csv_path, out_path, title, ylabel):
    df = pd.read_csv(csv_path)
    df["WorkDate"] = pd.to_datetime(df["WorkDate"])
    clusters = sorted(df["cluster"].unique())

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, c in enumerate(clusters):
        sub = df[df["cluster"] == c].sort_values("WorkDate")
        color = COLORS[i % len(COLORS)]
        ax.plot(sub["WorkDate"], sub["mean_value"], label=f"Cluster {c}", color=color, linewidth=1.5)
        ax.fill_between(
            sub["WorkDate"],
            sub["mean_value"] - sub["std_value"],
            sub["mean_value"] + sub["std_value"],
            color=color,
            alpha=0.15,
        )
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    cna_csv = os.path.join(OUTPUT_DIR, "florida_dtw_cluster_pattern_cna.csv")
    rn_csv = os.path.join(OUTPUT_DIR, "florida_dtw_cluster_pattern_rn.csv")
    if not os.path.isfile(cna_csv) or not os.path.isfile(rn_csv):
        print("Run 17_cluster_pattern_from_csv.py first to create pattern CSVs.")
        return

    plot_pattern(
        cna_csv,
        os.path.join(OUTPUT_DIR, "florida_dtw_cluster_pattern_cna.png"),
        "Florida CNA hours by DTW cluster (mean ± 1 SD)",
        "Mean CNA hours",
    )
    plot_pattern(
        rn_csv,
        os.path.join(OUTPUT_DIR, "florida_dtw_cluster_pattern_rn.png"),
        "Florida RN hours per resident by DTW cluster (mean ± 1 SD)",
        "Mean RN hours per resident",
    )
    print("Done.")


if __name__ == "__main__":
    main()
