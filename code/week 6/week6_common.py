"""
Shared config and helpers for Week 6 multi-metric clustering.
Used by the Week 6 scripts.
"""
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, "visualizations")
REPORTS_DIR = os.path.join(ROOT, "reports and documents")

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(ROOT, ".cache", "matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform

try:
    from fastdtw import fastdtw
    from scipy.spatial.distance import euclidean
    HAS_FASTDTW = True
except ImportError:
    HAS_FASTDTW = False
try:
    import folium
    HAS_FOLIUM = True
    try:
        from folium.plugins import MarkerCluster, Search  # noqa: F401
        HAS_FOLIUM_PLUGINS = True
    except Exception:
        HAS_FOLIUM_PLUGINS = False
except ImportError:
    HAS_FOLIUM = False
    HAS_FOLIUM_PLUGINS = False

FL_DATA = os.path.join(DATA_DIR, "pbj_data_florida_with_rating_q2_2025.csv")
if not os.path.isfile(FL_DATA):
    FL_DATA = os.path.join(DATA_DIR, "pbj_data_florida_q2_2025.csv")

DATE_COL = "WorkDate"
PROVNUM_COL = "PROVNUM"
HRS_CNA = "Hrs_CNA"
HRS_RN = "Hrs_RN"
CENSUS_COL = "MDScensus"

MAX_SERIES_LEN = 120
MIN_DAYS = 14
OUTPUT_DIR = os.path.join(VIZ_DIR, "week6")
MULTIMETRIC_DIR = OUTPUT_DIR
MAX_FACILITIES = os.environ.get("FL_CLUSTER_MAX_FAC", None)

FACILITIES_CSV = "week6_facilities.csv"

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

os.makedirs(OUTPUT_DIR, exist_ok=True)


def zscore(series):
    s = np.asarray(series, dtype=float).ravel()
    if s.std() == 0 or np.isnan(s).any():
        return np.zeros_like(s)
    return (s - s.mean()) / s.std()


def resample_series(series, max_len=MAX_SERIES_LEN):
    s = np.asarray(series, dtype=float).ravel()
    if len(s) > max_len:
        s = s[np.linspace(0, len(s) - 1, max_len, dtype=int)]
    return s


def dtw_dist(x, y, max_len=MAX_SERIES_LEN):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(x) > max_len:
        x = x[np.linspace(0, len(x) - 1, max_len, dtype=int)]
    if len(y) > max_len:
        y = y[np.linspace(0, len(y) - 1, max_len, dtype=int)]
    if HAS_FASTDTW:
        d, _ = fastdtw(x.reshape(-1, 1), y.reshape(-1, 1), dist=euclidean)
        return d
    n, m = len(x), len(y)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = abs(x[i - 1] - y[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m]


def euclidean_dist(x, y, max_len=MAX_SERIES_LEN):
    x = resample_series(x, max_len=max_len)
    y = resample_series(y, max_len=max_len)
    n = min(len(x), len(y))
    if n == 0:
        return 0.0
    return float(np.linalg.norm(x[:n] - y[:n]))


def correlation_dist(x, y, max_len=MAX_SERIES_LEN):
    x = resample_series(x, max_len=max_len)
    y = resample_series(y, max_len=max_len)
    n = min(len(x), len(y))
    if n < 2:
        return 1.0
    x = x[:n]
    y = y[:n]
    if np.std(x) == 0 or np.std(y) == 0:
        return 1.0
    corr = np.corrcoef(x, y)[0, 1]
    if np.isnan(corr):
        return 1.0
    return float(1.0 - corr)


def level_diff_dist(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(x) == 0 or len(y) == 0:
        return 0.0
    return float(abs(np.mean(x) - np.mean(y)))


def build_min_per_resident_series(df, target):
    df = df.sort_values(DATE_COL).copy()
    census = df[CENSUS_COL].replace(0, np.nan)
    hrs = pd.to_numeric(df[HRS_CNA if target == "cna" else HRS_RN], errors="coerce").fillna(0)
    df["_min_per_res"] = hrs * 60 / census
    out = {}
    for prov, g in df.groupby(PROVNUM_COL):
        vals = g["_min_per_res"].values.astype(float)
        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        if len(vals) < 7 or np.all(vals == 0):
            continue
        out[prov] = vals
    return out


def compute_metric_matrix(prov_list, series_dict, metric_name):
    if metric_name.endswith("_z"):
        work = {p: zscore(series_dict[p]) for p in prov_list}
    else:
        work = {p: np.asarray(series_dict[p], dtype=float).ravel() for p in prov_list}

    n = len(prov_list)
    D = np.zeros((n, n))
    total = (n * (n - 1)) // 2
    done = 0
    for i in range(n):
        xi = work[prov_list[i]]
        for j in range(i + 1, n):
            yj = work[prov_list[j]]
            if metric_name in ("dtw_z", "dtw_raw"):
                d = dtw_dist(xi, yj)
            elif metric_name in ("euclidean_z", "euclidean_raw"):
                d = euclidean_dist(xi, yj)
            elif metric_name in ("corr_z", "corr_raw"):
                d = correlation_dist(xi, yj)
            elif metric_name == "level_diff":
                d = level_diff_dist(xi, yj)
            else:
                raise ValueError(f"Unsupported metric_name: {metric_name}")
            D[i, j] = D[j, i] = d
            done += 1
            if done % 10000 == 0:
                print(f"  {metric_name} {done:,} / {total:,}")
    return D


def normalize_distance_matrix(D):
    D = np.asarray(D, dtype=float)
    out = D.copy()
    if out.size == 0:
        return out
    idx = np.triu_indices(out.shape[0], k=1)
    vals = out[idx]
    if len(vals) == 0:
        return out
    vmin = np.min(vals)
    vmax = np.max(vals)
    if np.isclose(vmax, vmin):
        out[:] = 0.0
        return out
    out = (out - vmin) / (vmax - vmin)
    np.fill_diagonal(out, 0.0)
    return out


def combine_distance_matrices(weighted_matrices):
    if not weighted_matrices:
        raise ValueError("weighted_matrices must not be empty")
    combo = None
    total_weight = 0.0
    for weight, mat in weighted_matrices:
        norm_mat = normalize_distance_matrix(mat)
        combo = weight * norm_mat if combo is None else combo + weight * norm_mat
        total_weight += weight
    combo = combo / max(total_weight, 1e-12)
    np.fill_diagonal(combo, 0.0)
    return combo


def cluster_size_stats_from_labels(clusters):
    s = pd.Series(clusters).value_counts().sort_index()
    num_clusters = int(s.shape[0])
    num_singletons = int((s == 1).sum())
    largest = int(s.max()) if num_clusters > 0 else 0
    median = float(s.median()) if num_clusters > 0 else 0.0
    mean = float(s.mean()) if num_clusters > 0 else 0.0
    std = float(s.std(ddof=0)) if num_clusters > 0 else 0.0
    singleton_fraction = float(num_singletons / num_clusters) if num_clusters > 0 else 0.0
    size_cv = float(std / mean) if mean > 0 else np.nan
    return {
        "num_clusters": num_clusters,
        "num_singletons": num_singletons,
        "singleton_fraction": singleton_fraction,
        "largest_cluster_size": largest,
        "median_cluster_size": median,
        "mean_cluster_size": mean,
        "std_cluster_size": std,
        "cluster_size_cv": size_cv,
    }


def plot_baseline_all_facilities(series_dict, out_path, target_label, ylabel):
    fig, ax = plt.subplots(figsize=(14, 5))
    for _, vals in series_dict.items():
        ax.plot(np.arange(len(vals)), vals, color="steelblue", alpha=0.12, linewidth=0.8)
    ax.set_xlabel("Day index")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Baseline: All Florida NHs — {target_label} (minutes per resident)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def get_lat_lon(meta, rng):
    def _get(row):
        c = row.get("COUNTY_NAME", "")
        if pd.isna(c) or c == "":
            base = FL_DEFAULT_CENTROID
        else:
            c = str(c).strip()
            base = FL_COUNTY_CENTROIDS.get(c, FL_COUNTY_CENTROIDS.get(c.title(), FL_DEFAULT_CENTROID))
        return (base[0] + rng.uniform(-0.04, 0.04), base[1] + rng.uniform(-0.04, 0.04))
    return meta.apply(_get, axis=1)


def _build_facility_stats(series_dict):
    rows = []
    for prov, vals in series_dict.items():
        arr = np.asarray(vals, dtype=float).ravel()
        if arr.size == 0:
            continue
        rows.append(
            {
                "PROVNUM": prov,
                "series_days": int(arr.size),
                "mean_min_per_resident": float(np.mean(arr)),
                "median_min_per_resident": float(np.median(arr)),
                "std_min_per_resident": float(np.std(arr, ddof=0)),
                "min_min_per_resident": float(np.min(arr)),
                "max_min_per_resident": float(np.max(arr)),
                "range_min_per_resident": float(np.max(arr) - np.min(arr)),
                "zero_day_fraction": float(np.mean(arr <= 0)),
            }
        )
    return pd.DataFrame(rows)


def _write_cluster_summary_outputs(scenario_dir, assign_df, df_meta, series_dict):
    fac_stats = _build_facility_stats(series_dict)
    if fac_stats.empty:
        return

    merged = assign_df.merge(fac_stats, on="PROVNUM", how="left").merge(df_meta, on="PROVNUM", how="left")
    merged.to_csv(os.path.join(scenario_dir, "facility_cluster_stats.csv"), index=False)

    cluster_summary = (
        merged.groupby("cluster", as_index=False)
        .agg(
            n_facilities=("PROVNUM", "size"),
            mean_of_facility_means=("mean_min_per_resident", "mean"),
            median_of_facility_means=("mean_min_per_resident", "median"),
            std_of_facility_means=("mean_min_per_resident", "std"),
            mean_daily_volatility=("std_min_per_resident", "mean"),
            median_daily_volatility=("std_min_per_resident", "median"),
            mean_zero_day_fraction=("zero_day_fraction", "mean"),
            min_facility_mean=("mean_min_per_resident", "min"),
            max_facility_mean=("mean_min_per_resident", "max"),
        )
        .sort_values(["n_facilities", "cluster"], ascending=[False, True])
    )
    cluster_summary.to_csv(os.path.join(scenario_dir, "cluster_summary.csv"), index=False)

    if "overall_rating" in merged.columns:
        rating_df = merged.copy()
        rating_df["overall_rating"] = pd.to_numeric(rating_df["overall_rating"], errors="coerce")
        rating_coverage = pd.DataFrame(
            [
                {
                    "scenario_name": os.path.basename(scenario_dir),
                    "facilities_total": int(merged["PROVNUM"].nunique()),
                    "facilities_with_rating": int(rating_df.dropna(subset=["overall_rating"])["PROVNUM"].nunique()),
                    "facilities_missing_rating": int(rating_df[rating_df["overall_rating"].isna()]["PROVNUM"].nunique()),
                }
            ]
        )
        rating_coverage["rating_coverage_fraction"] = (
            rating_coverage["facilities_with_rating"] / rating_coverage["facilities_total"].clip(lower=1)
        )
        rating_coverage.to_csv(os.path.join(scenario_dir, "rating_coverage_summary.csv"), index=False)

        rating_valid = rating_df.dropna(subset=["overall_rating"]).copy()
        if not rating_valid.empty:
            rating_summary = (
                rating_valid.groupby("cluster", as_index=False)
                .agg(
                    n_with_rating=("overall_rating", "size"),
                    mean_overall_rating=("overall_rating", "mean"),
                    median_overall_rating=("overall_rating", "median"),
                    min_overall_rating=("overall_rating", "min"),
                    max_overall_rating=("overall_rating", "max"),
                )
                .sort_values("cluster")
            )
            rating_summary.to_csv(os.path.join(scenario_dir, "cluster_rating_summary.csv"), index=False)

            rating_dist = (
                rating_valid.assign(overall_rating=rating_valid["overall_rating"].round().astype(int))
                .pivot_table(index="cluster", columns="overall_rating", values="PROVNUM", aggfunc="count", fill_value=0)
                .reset_index()
            )
            rating_dist.columns = [
                "cluster" if c == "cluster" else f"rating_{int(c)}_count" for c in rating_dist.columns
            ]
            rating_dist.to_csv(os.path.join(scenario_dir, "cluster_rating_distribution.csv"), index=False)


def run_scenario(scenario_name, t, facilities, series_dict, assign_df, df_meta, dates_per_fac, ylabel="min/resident"):
    scenario_dir = os.path.join(OUTPUT_DIR, scenario_name)
    os.makedirs(scenario_dir, exist_ok=True)
    n_clusters = assign_df["cluster"].nunique()
    print(f"  {scenario_name}: {n_clusters} clusters")
    assign_df.to_csv(os.path.join(scenario_dir, "cluster_assignment.csv"), index=False)
    _write_cluster_summary_outputs(scenario_dir, assign_df, df_meta, series_dict)

    temporal_dir = os.path.join(scenario_dir, "temporal")
    os.makedirs(temporal_dir, exist_ok=True)
    for c in sorted(assign_df["cluster"].unique()):
        provnums = assign_df[assign_df["cluster"] == c]["PROVNUM"].tolist()
        fig, ax = plt.subplots(figsize=(10, 4))
        for prov in provnums:
            if prov not in series_dict:
                continue
            vals = series_dict[prov]
            d = dates_per_fac.get(prov)
            n = min(len(d), len(vals)) if d is not None else len(vals)
            if n <= 0:
                continue
            x = d[:n] if d is not None else np.arange(len(vals))
            y = vals[:n] if d is not None else vals
            ax.plot(x, y, alpha=0.4, linewidth=1)
        ax.set_xlabel("Date" if dates_per_fac else "Day index")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{scenario_name} — Cluster {c} ({len(provnums)} facilities)")
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=25)
        plt.tight_layout()
        plt.savefig(os.path.join(temporal_dir, f"cluster_{c:03d}_n{len(provnums):03d}.png"), dpi=120, bbox_inches="tight")
        plt.close()

    meta = df_meta.merge(assign_df, on="PROVNUM", how="inner")
    rng = np.random.RandomState(42)
    coords = get_lat_lon(meta, rng)
    meta["lat"] = [c[0] for c in coords]
    meta["lon"] = [c[1] for c in coords]
    if HAS_FOLIUM:
        m = folium.Map(location=[28.5, -82.0], zoom_start=6, tiles="CartoDB positron")
        cmap = plt.cm.get_cmap("turbo", max(n_clusters, 2))
        for _, r in meta.iterrows():
            cid = int(r["cluster"])
            idx = (cid - 1) / max(n_clusters - 1, 1)
            color = matplotlib.colors.rgb2hex(cmap(idx)[:3])
            popup_name = r.get("PROVNAME", "") if hasattr(r, "get") else ""
            if popup_name is None or str(popup_name).strip() == "":
                popup_name = str(r.get("PROVNUM", ""))
            folium.CircleMarker(
                location=[r["lat"], r["lon"]],
                radius=5,
                color=color,
                fill=True,
                fillColor=color,
                popup=f"{popup_name} — Cluster {cid}",
            ).add_to(m)
        folium.LayerControl(collapsed=True).add_to(m)
        m.save(os.path.join(scenario_dir, "map_clusters.html"))
    else:
        fig, ax = plt.subplots(figsize=(10, 10))
        for c in sorted(meta["cluster"].unique()):
            sub = meta[meta["cluster"] == c]
            ax.scatter(sub["lon"], sub["lat"], label=f"C{c}", alpha=0.6, s=15)
        ax.legend(ncol=2, fontsize=7)
        ax.set_title(f"{scenario_name} — Clusters on map")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect("equal")
        plt.savefig(os.path.join(scenario_dir, "map_clusters.png"), dpi=150, bbox_inches="tight")
        plt.close()
