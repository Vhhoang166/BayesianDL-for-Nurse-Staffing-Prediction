"""
Bottom-up (unsupervised) time-series clustering and GIS mapping for Florida nursing homes.
- Load FL facilities; build daily series per facility for CNA hours and RN hours.
- Z-score normalize each series; compute pairwise DTW with fastdtw.
- Hierarchical clustering on DTW distance matrix; cut dendrogram for 3–5 clusters.
- Map facilities on Florida with folium, colored by cluster (lat/lon from county centroids).

Outputs (same set for each target) in visualizations/week4/ (or VIZ_DIR):
  CNA: florida_dtw_dendrogram_cna.png, florida_dtw_cluster_assignment_cna.csv, florida_dtw_clusters_map_cna.html
  RN:  florida_dtw_dendrogram_rn.png,  florida_dtw_cluster_assignment_rn.csv,  florida_dtw_clusters_map_rn.html

Run: python 16_florida_dtw_clustering_gis.py
  pip install fastdtw folium  # recommended for speed and interactive map
  Set FL_CLUSTER_MAX_FAC=200 for a quicker test (default: all facilities).
"""
import os
import json
import warnings
warnings.filterwarnings("ignore")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, "visualizations")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform

try:
    from fastdtw import fastdtw
    from scipy.spatial.distance import euclidean
    HAS_FASTDTW = True
except ImportError:
    HAS_FASTDTW = False

# Optional: folium for interactive map
try:
    import folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

# --- Config ---
FL_DATA = os.path.join(DATA_DIR, "pbj_data_florida_with_rating_q2_2025.csv")
if not os.path.isfile(FL_DATA):
    FL_DATA = os.path.join(DATA_DIR, "pbj_data_florida_q2_2025.csv")
DATE_COL = "WorkDate"
PROVNUM_COL = "PROVNUM"
TARGET_CNA = "Hrs_CNA"
TARGET_RN = "Hrs_RN"
# RN: use hours or minutes per resident when census available
MAX_SERIES_LEN = 120  # subsample long series for DTW speed
N_CLUSTERS = 5  # cut tree to get 3, 4, or 5 clusters
OUTPUT_DIR = os.environ.get("VIZ_DIR", os.path.join(VIZ_DIR, "week4"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Approximate Florida county centroids (lat, lon) for mapping when exact coords unavailable
FL_COUNTY_CENTROIDS = {
    "Alachua": (29.67, -82.36), "Baker": (30.33, -82.29), "Bay": (30.24, -85.63),
    "Bradford": (29.95, -82.17), "Brevard": (28.26, -80.72), "Broward": (26.12, -80.15),
    "Calhoun": (30.41, -85.20), "Charlotte": (26.90, -82.10), "Citrus": (28.85, -82.52),
    "Clay": (29.98, -81.86), "Collier": (26.10, -81.50), "Columbia": (30.22, -82.62),
    "DeSoto": (27.19, -81.66), "Dixie": (29.58, -83.16), "Duval": (30.33, -81.66),
    "Escambia": (30.61, -87.34), "Flagler": (29.47, -81.30), "Franklin": (29.83, -84.83),
    "Gadsden": (30.58, -84.61), "Gilchrist": (29.73, -82.80), "Glades": (26.96, -81.19),
    "Gulf": (29.95, -85.25), "Hamilton": (30.50, -82.95), "Hardee": (27.49, -81.81),
    "Hendry": (26.55, -81.17), "Hernando": (28.55, -82.42), "Highlands": (27.34, -81.34),
    "Hillsborough": (28.00, -82.35), "Holmes": (30.87, -85.81), "Indian River": (27.69, -80.58),
    "Jackson": (30.80, -85.21), "Jefferson": (30.42, -83.89), "Lafayette": (29.99, -83.18),
    "Lake": (28.76, -81.71), "Lee": (26.58, -81.95), "Leon": (30.46, -84.28),
    "Levy": (29.28, -82.79), "Liberty": (30.24, -84.88), "Madison": (30.44, -83.47),
    "Manatee": (27.50, -82.40), "Marion": (29.21, -82.06), "Martin": (27.08, -80.40),
    "Miami-Dade": (25.77, -80.19), "Monroe": (25.15, -81.05), "Nassau": (30.61, -81.80),
    "Okaloosa": (30.66, -86.59), "Okeechobee": (27.39, -80.89), "Orange": (28.51, -81.35),
    "Osceola": (28.06, -81.15), "Palm Beach": (26.65, -80.45), "Pasco": (28.31, -82.44),
    "Pinellas": (27.91, -82.74), "Polk": (28.00, -81.99), "Putnam": (29.61, -81.75),
    "St. Johns": (29.90, -81.41), "St. Lucie": (27.38, -80.44), "Santa Rosa": (30.70, -87.02),
    "Sarasota": (27.19, -82.34), "Seminole": (28.72, -81.24), "Sumter": (28.70, -82.08),
    "Suwannee": (30.19, -82.99), "Taylor": (30.00, -83.62), "Union": (30.04, -82.37),
    "Volusia": (29.06, -81.15), "Wakulla": (30.14, -84.38), "Walton": (30.61, -86.17),
    "Washington": (30.61, -85.67),
}
FL_DEFAULT_CENTROID = (28.5, -82.0)


def zscore(series):
    s = np.asarray(series, dtype=float).ravel()
    if s.std() == 0 or np.isnan(s).any():
        return np.zeros_like(s)
    return (s - s.mean()) / s.std()


def dtw_dist_fastdtw(x, y, max_len=MAX_SERIES_LEN):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(x) > max_len:
        x = x[np.linspace(0, len(x) - 1, max_len, dtype=int)]
    if len(y) > max_len:
        y = y[np.linspace(0, len(y) - 1, max_len, dtype=int)]
    # fastdtw expects 2D (n_samples, n_features); 1D -> (n, 1)
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)
    d, _ = fastdtw(x, y, dist=euclidean)
    return d


def dtw_dist_naive(x, y, max_len=MAX_SERIES_LEN):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(x) > max_len:
        x = x[np.linspace(0, len(x) - 1, max_len, dtype=int)]
    if len(y) > max_len:
        y = y[np.linspace(0, len(y) - 1, max_len, dtype=int)]
    n, m = len(x), len(y)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = abs(x[i - 1] - y[j - 1])
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m]


def build_series_per_facility(df, target="cna"):
    """Return dict PROVNUM -> 1D array of daily values (sorted by date). target: 'cna' | 'rn'."""
    df = df.sort_values(DATE_COL)
    if target == "cna":
        col = TARGET_CNA
    else:  # rn
        col = TARGET_RN
        if "MDScensus" in df.columns:
            df = df.copy()
            df["_rn_per_res"] = df[TARGET_RN] / (df["MDScensus"].replace(0, np.nan))
            col = "_rn_per_res"
    out = {}
    for prov, g in df.groupby(PROVNUM_COL):
        if col not in g.columns:
            continue
        vals = g[col].values.astype(float)
        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        if len(vals) < 7:
            continue
        out[prov] = vals
    return out


def compute_dtw_matrix(prov_list, series_dict, normalized=True):
    n = len(prov_list)
    dtw_fn = dtw_dist_fastdtw if HAS_FASTDTW else dtw_dist_naive
    if normalized:
        series_dict = {p: zscore(series_dict[p]) for p in prov_list}
    D = np.zeros((n, n))
    total_pairs = (n * (n - 1)) // 2
    pairs_done = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = dtw_fn(series_dict[prov_list[i]], series_dict[prov_list[j]])
            D[i, j] = D[j, i] = d
            pairs_done += 1
            if pairs_done % 10000 == 0:
                print(f"  ... Computed {pairs_done:,} / {total_pairs:,} DTW pairs")
    return D


def _run_one_target(df, facilities, series_dict, target_name, title_label):
    """Run DTW + clustering + dendrogram + CSV + map for one target. Saves files with suffix _<target_name>."""
    print(f"\n--- Target: {title_label} ---")
    print(f"Computing DTW matrix (Z-score normalized {title_label})...")
    D = compute_dtw_matrix(facilities, series_dict, normalized=True)
    cond = squareform(D, checks=False)
    print("Hierarchical clustering (average linkage)...")
    Z = linkage(cond, method="average")

    # Dendrogram
    fig, ax = plt.subplots(figsize=(14, 7))
    dendrogram(Z, labels=[str(p) for p in facilities], ax=ax, leaf_rotation=90, leaf_font_size=6)
    ax.set_title(f"Florida facilities — Hierarchical clustering (DTW on {title_label}, Z-score)\nCut tree for 3–{N_CLUSTERS} clusters")
    ax.set_xlabel("Facility PROVNUM")
    plt.tight_layout()
    dend_path = os.path.join(OUTPUT_DIR, f"florida_dtw_dendrogram_{target_name}.png")
    plt.savefig(dend_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {dend_path}")

    clusters = fcluster(Z, t=N_CLUSTERS, criterion="maxclust")
    assign = pd.DataFrame({"PROVNUM": facilities, "cluster": clusters})
    csv_path = os.path.join(OUTPUT_DIR, f"florida_dtw_cluster_assignment_{target_name}.csv")
    assign.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path} (clusters 1..{N_CLUSTERS})")

    # Facility metadata for map
    agg_cols = {"PROVNAME": "first", "CITY": "first"}
    if "COUNTY_NAME" in df.columns:
        agg_cols["COUNTY_NAME"] = "first"
    meta = df.groupby(PROVNUM_COL).agg(agg_cols).reindex(facilities).dropna(how="all")
    meta = meta.join(assign.set_index("PROVNUM")).reset_index()
    if "COUNTY_NAME" not in meta.columns:
        meta["COUNTY_NAME"] = ""

    rng = np.random.RandomState(42)
    def get_lat_lon(row):
        c = row.get("COUNTY_NAME", "")
        if pd.isna(c) or c == "":
            base_coords = FL_DEFAULT_CENTROID
        else:
            c = str(c).strip()
            base_coords = FL_COUNTY_CENTROIDS.get(c, FL_COUNTY_CENTROIDS.get(c.title(), FL_DEFAULT_CENTROID))
        jitter_lat = rng.uniform(-0.04, 0.04)
        jitter_lon = rng.uniform(-0.04, 0.04)
        return (base_coords[0] + jitter_lat, base_coords[1] + jitter_lon)

    coords = meta.apply(get_lat_lon, axis=1)
    meta["lat"] = [c[0] for c in coords]
    meta["lon"] = [c[1] for c in coords]

    if HAS_FOLIUM:
        m = folium.Map(location=[28.5, -82.0], zoom_start=6, tiles="CartoDB positron")
        colors = ["red", "blue", "green", "purple", "orange", "darkred", "cadetblue"][:N_CLUSTERS]
        for _, r in meta.iterrows():
            c = int(r["cluster"]) - 1
            color = colors[c] if c < len(colors) else "gray"
            folium.CircleMarker(
                location=[r["lat"], r["lon"]],
                radius=6,
                color=color,
                fill=True,
                fillColor=color,
                popup=f"{r['PROVNAME']} (PROVNUM {r['PROVNUM']}) Cluster {r['cluster']}",
            ).add_to(m)
        map_path = os.path.join(OUTPUT_DIR, f"florida_dtw_clusters_map_{target_name}.html")
        m.save(map_path)
        print(f"Saved: {map_path}")
    else:
        fig, ax = plt.subplots(figsize=(10, 10))
        for c in range(1, N_CLUSTERS + 1):
            sub = meta[meta["cluster"] == c]
            ax.scatter(sub["lon"], sub["lat"], label=f"Cluster {c}", alpha=0.6, s=20)
        ax.legend()
        ax.set_title(f"Florida facilities by DTW cluster ({title_label})")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect("equal")
        map_path = os.path.join(OUTPUT_DIR, f"florida_dtw_clusters_map_{target_name}.png")
        plt.savefig(map_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {map_path} (install folium for interactive HTML)")


def main():
    print("=" * 60)
    print("Florida DTW clustering + GIS map (CNA, RN)")
    print("=" * 60)
    if not os.path.isfile(FL_DATA):
        print(f"Data not found: {FL_DATA}")
        return
    df = pd.read_csv(FL_DATA, low_memory=False)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    df = df[df["STATE"] == "FL"] if "STATE" in df.columns else df
    print(f"Loaded {len(df):,} rows, {df[PROVNUM_COL].nunique()} facilities")

    series_cna = build_series_per_facility(df, target="cna")
    series_rn = build_series_per_facility(df, target="rn")
    min_len = 14
    fac_cna = {p for p in series_cna if len(series_cna[p]) >= min_len}
    fac_rn = {p for p in series_rn if len(series_rn[p]) >= min_len}
    facilities = sorted(fac_cna & fac_rn)
    print(f"Facilities with enough data (CNA and RN): {len(facilities)}")
    if len(facilities) < 10:
        print("Too few facilities; abort.")
        return

    max_fac = os.environ.get("FL_CLUSTER_MAX_FAC", None)
    if max_fac is not None:
        max_fac = int(max_fac)
        if len(facilities) > max_fac:
            rng = np.random.RandomState(42)
            facilities = list(rng.choice(facilities, max_fac, replace=False))
            print(f"Subsampled to {len(facilities)} facilities for speed")

    target_config = [
        ("cna", series_cna, "CNA hours"),
        ("rn", series_rn, "RN hours"),
    ]
    for target_name, series_dict, title_label in target_config:
        _run_one_target(df, facilities, series_dict, target_name, title_label)

    print("\nDone.")


if __name__ == "__main__":
    main()
