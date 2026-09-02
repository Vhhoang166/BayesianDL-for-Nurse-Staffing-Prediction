"""
Shared config and helpers for Week 5 DTW clustering (CNA / RN separate).
Used by the Week 5 DTW-only scripts.
"""
import os

# Project root: code/week 5/ -> go up twice to repo root
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, "visualizations")
REPORTS_DIR = os.path.join(ROOT, "reports and documents")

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
        # Optional plugins used for cleaner interactive maps.
        from folium.plugins import MarkerCluster, Search  # noqa: F401
        HAS_FOLIUM_PLUGINS = True
    except Exception:
        HAS_FOLIUM_PLUGINS = False
except ImportError:
    HAS_FOLIUM = False
    HAS_FOLIUM_PLUGINS = False

# =============================================================================
# CONFIG
# =============================================================================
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
OUTPUT_DIR = os.path.join(VIZ_DIR, "week5")
MAX_FACILITIES = os.environ.get("FL_CLUSTER_MAX_FAC", None)

# Cut the dendrogram at these distances (criterion='distance'). Change to test clustering.
CUT_DEPTHS = [40,45,50,55,60]

# Saved DTW outputs (row/col index = order in facilities CSV)
FACILITIES_CSV = "week5_facilities.csv"
DTW_MATRIX_CNA = "week5_dtw_matrix_cna.npy"
DTW_MATRIX_RN = "week5_dtw_matrix_rn.npy"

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


# =============================================================================
# HELPERS
# =============================================================================

def zscore(series):
    """Normalize series to mean=0, std=1."""
    s = np.asarray(series, dtype=float).ravel()
    if s.std() == 0 or np.isnan(s).any():
        return np.zeros_like(s)
    return (s - s.mean()) / s.std()


def dtw_dist(x, y, max_len=MAX_SERIES_LEN):
    """DTW distance between two 1D series."""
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


def build_min_per_resident_series(df, target):
    """One time series per facility: minutes per resident per day. target: 'cna' or 'rn'."""
    df = df.sort_values(DATE_COL).copy()
    census = df[CENSUS_COL].replace(0, np.nan)
    if target == "cna":
        hrs = pd.to_numeric(df[HRS_CNA], errors="coerce").fillna(0)
    else:
        hrs = pd.to_numeric(df[HRS_RN], errors="coerce").fillna(0)
    df["_min_per_res"] = hrs * 60 / census
    out = {}
    for prov, g in df.groupby(PROVNUM_COL):
        vals = g["_min_per_res"].values.astype(float)
        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        if len(vals) < 7 or np.all(vals == 0):
            continue
        out[prov] = vals
    return out


def compute_dtw_matrix(prov_list, series_dict, normalized=True):
    """Pairwise DTW distances; row/col index = order in prov_list."""
    if normalized:
        series_dict = {p: zscore(series_dict[p]) for p in prov_list}
    n = len(prov_list)
    D = np.zeros((n, n))
    total = (n * (n - 1)) // 2
    done = 0
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = dtw_dist(series_dict[prov_list[i]], series_dict[prov_list[j]])
            done += 1
            if done % 10000 == 0:
                print(f"  DTW {done:,} / {total:,}")
    return D




def plot_baseline_all_facilities(series_dict, out_path, target_label, ylabel):
    """One plot: all facilities' time series overlaid."""
    fig, ax = plt.subplots(figsize=(14, 5))
    for prov, vals in series_dict.items():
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
    """(lat, lon) from county name + jitter."""
    def _get(row):
        c = row.get("COUNTY_NAME", "")
        if pd.isna(c) or c == "":
            base = FL_DEFAULT_CENTROID
        else:
            c = str(c).strip()
            base = FL_COUNTY_CENTROIDS.get(c, FL_COUNTY_CENTROIDS.get(c.title(), FL_DEFAULT_CENTROID))
        return (base[0] + rng.uniform(-0.04, 0.04), base[1] + rng.uniform(-0.04, 0.04))
    return meta.apply(_get, axis=1)


def run_scenario(scenario_name, t, facilities, series_dict, assign_df, df_meta, dates_per_fac, ylabel="min/resident"):
    """Save cluster_assignment.csv, temporal/*.png per cluster, and map."""
    scenario_dir = os.path.join(OUTPUT_DIR, scenario_name)
    os.makedirs(scenario_dir, exist_ok=True)
    n_clusters = assign_df["cluster"].nunique()
    print(f"  {scenario_name}: {n_clusters} clusters")

    assign_df.to_csv(os.path.join(scenario_dir, "cluster_assignment.csv"), index=False)

    temporal_dir = os.path.join(scenario_dir, "temporal")
    os.makedirs(temporal_dir, exist_ok=True)
    for c in sorted(assign_df["cluster"].unique()):
        provnums = assign_df[assign_df["cluster"] == c]["PROVNUM"].tolist()
        cluster_size = len(provnums)
        fig, ax = plt.subplots(figsize=(10, 4))

        # Collect series for this cluster so we can overlay individual facility curves.
        series_points = []  # list of (x, y) arrays aligned to facility-specific dates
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
            series_points.append((x, y))

        # Plot all individual facility curves (faded) to show spread.
        for x, y in series_points:
            ax.plot(x, y, alpha=0.4, linewidth=1)

        ax.set_xlabel("Date" if dates_per_fac else "Day index")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{scenario_name} — Cluster {c} ({cluster_size} facilities)")
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=25)
        plt.tight_layout()
        # Include the number of facilities in the filename for easier manual inspection.
        plt.savefig(
            os.path.join(temporal_dir, f"cluster_{c:03d}_n{cluster_size:03d}.png"),
            dpi=120,
            bbox_inches="tight",
        )
        plt.close()
    print(f"  Saved temporal: {temporal_dir}")

    meta = df_meta.merge(assign_df, on="PROVNUM", how="inner")
    rng = np.random.RandomState(42)
    coords = get_lat_lon(meta, rng)
    meta["lat"] = [c[0] for c in coords]
    meta["lon"] = [c[1] for c in coords]
    if HAS_FOLIUM:
        m = folium.Map(location=[28.5, -82.0], zoom_start=6, tiles="CartoDB positron")
        cmap = plt.cm.get_cmap("turbo", max(n_clusters, 2))

        # Create one layer per cluster so users can filter clusters on/off.
        cluster_ids = sorted(meta["cluster"].unique())
        groups = {}
        marker_clusters = {}
        for cid in cluster_ids:
            groups[cid] = folium.FeatureGroup(name=f"Cluster {cid}", show=False)
            marker_clusters[cid] = None
            if HAS_FOLIUM_PLUGINS:
                try:
                    marker_clusters[cid] = MarkerCluster()
                except Exception:
                    marker_clusters[cid] = None

        for _, r in meta.iterrows():
            cid = int(r["cluster"])
            idx = (cid - 1) / max(n_clusters - 1, 1)
            color = matplotlib.colors.rgb2hex(cmap(idx)[:3])
            popup_name = r.get("PROVNAME", "") if hasattr(r, "get") else ""
            if popup_name is None or str(popup_name).strip() == "":
                popup_name = str(r.get("PROVNUM", ""))
            marker = folium.CircleMarker(
                location=[r["lat"], r["lon"]],
                radius=5,
                color=color,
                fill=True,
                fillColor=color,
                popup=f"{popup_name} — Cluster {cid}",
            )
            if marker_clusters.get(cid) is not None:
                marker.add_to(marker_clusters[cid])
            else:
                marker.add_to(groups[cid])

        # Add layers to the map (markers are nested inside each cluster layer).
        for cid in cluster_ids:
            if marker_clusters.get(cid) is not None:
                marker_clusters[cid].add_to(groups[cid])
            groups[cid].add_to(m)

        # Layer control: checkbox per cluster.
        folium.LayerControl(collapsed=True).add_to(m)

        # Optional: Search by facility name/ID.
        if HAS_FOLIUM_PLUGINS:
            try:
                from folium.plugins import Search
                features = []
                for _, r in meta.iterrows():
                    provnum = str(r.get("PROVNUM", ""))
                    provname = str(r.get("PROVNAME", provnum))
                    features.append(
                        {
                            "type": "Feature",
                            "geometry": {
                                "type": "Point",
                                "coordinates": [float(r["lon"]), float(r["lat"])],
                            },
                            "properties": {
                                "PROVNUM": provnum,
                                "PROVNAME": provname,
                            },
                        }
                    )
                geojson = {"type": "FeatureCollection", "features": features}
                geojson_layer = folium.GeoJson(geojson)
                # Ensure the layer is actually attached to the map (some folium versions
                # behave inconsistently if the layer is only referenced by Search()).
                geojson_layer.add_to(m)

                # Search by facility name and facility ID.
                Search(
                    layer=geojson_layer,
                    search_label="PROVNAME",
                    placeholder="Search PROVNAME",
                    collapsed=True,
                ).add_to(m)
                Search(
                    layer=geojson_layer,
                    search_label="PROVNUM",
                    placeholder="Search PROVNUM",
                    collapsed=True,
                ).add_to(m)
            except Exception:
                # If Search isn't supported for the installed folium version, skip it silently.
                pass

        m.save(os.path.join(scenario_dir, "map_clusters.html"))
        print(f"  Saved map: {scenario_dir}/map_clusters.html")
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
        print(f"  Saved map: {scenario_dir}/map_clusters.png")
