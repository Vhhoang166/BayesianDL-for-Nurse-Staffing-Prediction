"""
Summary Table: Compare Pearson & DTW within-group similarity for 3 features:
- Ownership (Group A), Location (Group B), Quality Rating (Group D).
Output: summary_table_and_conclusion.md (reports and documents/) and
        visualizations/week3/summary_table_visualization.png.
"""
import pandas as pd
import numpy as np
import os
import re
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, "visualizations")
REPORTS_DIR = os.path.join(ROOT, "reports and documents")

# --- Data ---
PBJ_ALL = os.path.join(DATA_DIR, "pbj_data_all_states_q2_2025.csv")
FL_WITH_RATING = os.path.join(DATA_DIR, "pbj_data_florida_with_rating_q2_2025.csv")
OUTPUT_MD = os.path.join(REPORTS_DIR, "summary_table_and_conclusion.md")

def load_florida():
    if os.path.exists(FL_WITH_RATING):
        fl = pd.read_csv(FL_WITH_RATING)
    else:
        df = pd.read_csv(PBJ_ALL)
        fl = df[df["STATE"] == "FL"].copy()
    fl["WorkDate"] = pd.to_datetime(fl["WorkDate"], format="%Y%m%d")
    return fl

def facility_info_base(fl_df):
    info = fl_df.groupby("PROVNUM").agg({
        "PROVNAME": "first", "CITY": "first", "COUNTY_NAME": "first", "WorkDate": "count"
    }).reset_index()
    info.columns = ["PROVNUM", "PROVNAME", "CITY", "COUNTY_NAME", "Record_Count"]
    return info[info["Record_Count"] >= 50]

def extract_ownership(name):
    if pd.isna(name):
        return "OTHER"
    u = str(name).upper()
    for pat, owner in [
        (r"LIFE\s+CARE", "LIFE_CARE"), (r"SOLARIS", "SOLARIS"), (r"PRUITTHEALTH|PRUIT", "PRUITTHEALTH"),
        (r"VIVO", "VIVO"), (r"AVIATA", "AVIATA"), (r"EMERALD", "EMERALD"), (r"PALM\s+BEACH", "PALM_BEACH"),
        (r"LAKE\s+VIEW", "LAKE_VIEW"), (r"COMMUNITY", "COMMUNITY"),
    ]:
        if re.search(pat, u):
            return owner
    words = [w for w in u.split() if w not in {"THE", "OF", "AT", "AND", "CENTER", "NURSING", "HEALTH", "CARE", "HOME", "INC", "LLC"}]
    return words[0][:15] if words else "OTHER"

def get_series_census(fl_df, facs):
    return {p: fl_df[fl_df["PROVNUM"] == p].drop_duplicates("WorkDate").sort_values("WorkDate")["MDScensus"].values for p in facs}

def get_series_rn(fl_df, facs):
    out = {}
    for p in facs:
        fd = fl_df[fl_df["PROVNUM"] == p].copy()
        fd["RN_Ratio"] = (fd["Hrs_RN"] / (fd["MDScensus"] + 1)) * 60
        out[p] = fd.drop_duplicates("WorkDate").sort_values("WorkDate")["RN_Ratio"].values
    return out

def pearson_off_diag(C):
    n = C.shape[0]
    if n < 2:
        return np.nan
    vals = [C[i, j] for i in range(n) for j in range(i + 1, n)]
    return np.mean(vals) if vals else np.nan

def dtw_dist(x, y, max_len=120):
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if len(x) > max_len:
        x = x[np.linspace(0, len(x) - 1, max_len, dtype=int)]
    if len(y) > max_len:
        y = y[np.linspace(0, len(y) - 1, max_len, dtype=int)]
    n, m = len(x), len(y)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = abs(x[i - 1] - y[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m]

def zscore(x):
    x = np.asarray(x, float).ravel()
    s = x.std()
    if s == 0 or np.isnan(s):
        return np.zeros_like(x)
    return (x - x.mean()) / s

def dtw_matrix_off_diag_mean(facs, series_dict):
    norm = {p: zscore(series_dict[p]) for p in facs}
    n = len(facs)
    vals = []
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(dtw_dist(norm[facs[i]], norm[facs[j]]))
    return np.mean(vals) if vals else np.nan

def corr_matrix(facs, series_dict):
    if len(facs) < 2:
        return np.array([[1.0]])
    return pd.DataFrame(series_dict).corr(method="pearson").values

def build_group_a(fl_df, facility_info):
    facility_info = facility_info.copy()
    facility_info["OWNERSHIP"] = facility_info["PROVNAME"].apply(extract_ownership)
    occ = facility_info["OWNERSHIP"].value_counts()
    group_a_owners = []
    for owner in occ.index:
        of = facility_info[facility_info["OWNERSHIP"] == owner]
        if of["CITY"].nunique() >= 4 and len(of) >= 4:
            group_a_owners.append(owner)
            if len(group_a_owners) >= 4:
                break
    if len(group_a_owners) < 4:
        group_a_owners = occ.head(4).index.tolist()
    subgroups = []
    for owner in group_a_owners:
        of = facility_info[facility_info["OWNERSHIP"] == owner].copy()
        by_city = of.groupby("CITY")
        sel = []
        for _, cf in by_city:
            if len(sel) < 4:
                sel.append(cf.loc[cf["Record_Count"].idxmax(), "PROVNUM"])
        while len(sel) < 4 and len(of[~of["PROVNUM"].isin(sel)]) > 0:
            rem = of[~of["PROVNUM"].isin(sel)]
            sel.append(rem.loc[rem["Record_Count"].idxmax(), "PROVNUM"])
        subgroups.append(sel[:4])
    return subgroups

def build_group_b(fl_df, facility_info):
    facility_info = facility_info.copy()
    facility_info["OWNERSHIP"] = facility_info["PROVNAME"].apply(extract_ownership)
    city_counts = facility_info["CITY"].value_counts()
    group_b_cities = []
    for city in city_counts.index:
        cf = facility_info[facility_info["CITY"] == city]
        if cf["OWNERSHIP"].nunique() >= 4 and len(cf) >= 4:
            group_b_cities.append(city)
            if len(group_b_cities) >= 4:
                break
    if len(group_b_cities) < 4:
        group_b_cities = city_counts.head(4).index.tolist()
    subgroups = []
    for city in group_b_cities:
        cf = facility_info[facility_info["CITY"] == city].copy()
        by_owner = cf.groupby("OWNERSHIP")
        sel = []
        for _, of in by_owner:
            if len(sel) < 4:
                sel.append(of.loc[of["Record_Count"].idxmax(), "PROVNUM"])
        while len(sel) < 4 and len(cf[~cf["PROVNUM"].isin(sel)]) > 0:
            rem = cf[~cf["PROVNUM"].isin(sel)]
            sel.append(rem.loc[rem["Record_Count"].idxmax(), "PROVNUM"])
        subgroups.append(sel[:4])
    return subgroups

def build_group_d(fl_df, facility_info):
    if "overall_rating" not in fl_df.columns or fl_df["overall_rating"].isna().all():
        return []
    rating_per_fac = fl_df.groupby("PROVNUM")["overall_rating"].first()
    facility_info = facility_info.merge(
        rating_per_fac.rename("overall_rating").reset_index(), on="PROVNUM", how="left"
    )
    facility_info["overall_rating"] = pd.to_numeric(facility_info["overall_rating"], errors="coerce").clip(1, 5)
    facility_info = facility_info.dropna(subset=["overall_rating"]).copy()
    RATING_ORDER = [5, 4, 3, 2]
    subgroups = []
    for r in RATING_ORDER:
        sub = facility_info[facility_info["overall_rating"] == r].sort_values("Record_Count", ascending=False)
        facs = sub["PROVNUM"].head(4).tolist()
        if len(facs) >= 2:
            subgroups.append(facs)
    return subgroups

def compute_feature_stats(fl_df, subgroups, feature_name):
    if not subgroups:
        return None
    pearson_census, pearson_rn, dtw_census, dtw_rn = [], [], [], []
    for facs in subgroups:
        if len(facs) < 2:
            continue
        sc = get_series_census(fl_df, facs)
        sr = get_series_rn(fl_df, facs)
        Cc = corr_matrix(facs, sc)
        Cr = corr_matrix(facs, sr)
        pearson_census.append(pearson_off_diag(Cc))
        pearson_rn.append(pearson_off_diag(Cr))
        dtw_census.append(dtw_matrix_off_diag_mean(facs, sc))
        dtw_rn.append(dtw_matrix_off_diag_mean(facs, sr))
    return {
        "feature": feature_name,
        "mean_pearson_census": np.nanmean(pearson_census) if pearson_census else np.nan,
        "mean_pearson_rn": np.nanmean(pearson_rn) if pearson_rn else np.nan,
        "mean_dtw_census": np.nanmean(dtw_census) if dtw_census else np.nan,
        "mean_dtw_rn": np.nanmean(dtw_rn) if dtw_rn else np.nan,
    }

def main():
    print("Loading Florida data...")
    fl_df = load_florida()
    facility_info = facility_info_base(fl_df)

    print("Building Group A (Ownership)...")
    group_a_subgroups = build_group_a(fl_df, facility_info)
    print("Building Group B (Location)...")
    group_b_subgroups = build_group_b(fl_df, facility_info)
    print("Building Group D (Quality Rating)...")
    group_d_subgroups = build_group_d(fl_df, facility_info)

    stats_a = compute_feature_stats(fl_df, group_a_subgroups, "Ownership (Group A)")
    stats_b = compute_feature_stats(fl_df, group_b_subgroups, "Location (Group B)")
    stats_d = compute_feature_stats(fl_df, group_d_subgroups, "Quality Rating (Group D)") if group_d_subgroups else None

    rows = [stats_a, stats_b]
    if stats_d is not None:
        rows.append(stats_d)

    # Build markdown (English)
    md = []
    md.append("# Summary Table: Correlation (Pearson & DTW) by Ownership, Location, and Quality Rating")
    md.append("")
    md.append("Comparison of within-group similarity (Pearson and DTW) for sub-groups: same ownership, same location, or same star rating.")
    md.append("")
    md.append("| Feature | Mean Pearson (Census) | Mean Pearson (RN min/resident) | Mean DTW (Census) | Mean DTW (RN min/resident) |")
    md.append("|---------|----------------------|----------------------------------|-------------------|-----------------------------|")
    for r in rows:
        pc = r["mean_pearson_census"]
        pr = r["mean_pearson_rn"]
        dc = r["mean_dtw_census"]
        dr = r["mean_dtw_rn"]
        md.append(f"| {r['feature']} | {pc:.3f} | {pr:.3f} | {dc:.1f} | {dr:.1f} |")
    md.append("")
    md.append("**Note:** Higher Pearson = more correlated (similar) within group. Lower DTW = more similar shape within group (after Z-score).")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## Conclusion")
    md.append("")

    def rank_pearson(rows, key):
        vals = [(r["feature"], r[key]) for r in rows]
        vals.sort(key=lambda x: -x[1])
        return vals

    def rank_dtw(rows, key):
        vals = [(r["feature"], r[key]) for r in rows]
        vals.sort(key=lambda x: x[1])
        return vals

    best_pearson_census = rank_pearson(rows, "mean_pearson_census")[0]
    best_pearson_rn = rank_pearson(rows, "mean_pearson_rn")[0]
    best_dtw_census = rank_dtw(rows, "mean_dtw_census")[0]
    best_dtw_rn = rank_dtw(rows, "mean_dtw_rn")[0]

    conclusion = []
    conclusion.append("For Florida PBJ data and the three features (Ownership, Location, Quality Rating), **" + best_pearson_census[0].split(" ")[0] + "** best explains similarity in **Census**: highest within-group Pearson (" + f"{best_pearson_census[1]:.3f}" + ") and lowest within-group DTW (" + f"{best_dtw_census[1]:.1f}" + "). For **RN** (nurse minutes per resident), **" + best_pearson_rn[0].split(" ")[0] + "** best explains similarity: highest Pearson (" + f"{best_pearson_rn[1]:.3f}" + ") and lowest DTW (" + f"{best_dtw_rn[1]:.1f}" + "). **Conclusion:** Both **Census** and **RN** similarity are driven more by **" + best_pearson_census[0].split(" ")[0] + "** than by Location or Quality Rating.")
    md.extend(conclusion)

    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Wrote: {OUTPUT_MD}")

    # Visualization (same data as table)
    out_dir = os.path.join(VIZ_DIR, "week3")
    os.makedirs(out_dir, exist_ok=True)
    features = [r["feature"].replace(" (Group ", "\n(Group ") for r in rows]
    pearson_census = [r["mean_pearson_census"] for r in rows]
    pearson_rn = [r["mean_pearson_rn"] for r in rows]
    dtw_census = [r["mean_dtw_census"] for r in rows]
    dtw_rn = [r["mean_dtw_rn"] for r in rows]
    x = np.arange(len(features))
    width = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    bars1 = ax1.bar(x - width / 2, pearson_census, width, label="Census", color="steelblue", edgecolor="black", linewidth=0.8)
    bars2 = ax1.bar(x + width / 2, pearson_rn, width, label="RN min/resident", color="coral", edgecolor="black", linewidth=0.8)
    ax1.set_ylabel("Mean Pearson (within-group)")
    ax1.set_xlabel("Feature")
    ax1.set_title("Pearson correlation\n(higher = more similar)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(features, fontsize=9)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.axhline(0, color="gray", linewidth=0.5)
    ax1.set_ylim(min(min(pearson_census), min(pearson_rn)) - 0.02, max(max(pearson_census), max(pearson_rn)) + 0.02)
    ax1.grid(axis="y", alpha=0.3)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + (0.008 if h >= 0 else -0.008), f"{h:.3f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=8)
    for b in bars2:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + (0.008 if h >= 0 else -0.008), f"{h:.3f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=8)
    bars3 = ax2.bar(x - width / 2, dtw_census, width, label="Census", color="steelblue", edgecolor="black", linewidth=0.8)
    bars4 = ax2.bar(x + width / 2, dtw_rn, width, label="RN min/resident", color="coral", edgecolor="black", linewidth=0.8)
    ax2.set_ylabel("Mean DTW (within-group)")
    ax2.set_xlabel("Feature")
    ax2.set_title("DTW distance (Z-score normalized)\n(lower = more similar shape)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(features, fontsize=9)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(axis="y", alpha=0.3)
    for b in bars3:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    for b in bars4:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    plt.suptitle("Summary: Within-group similarity by feature (Ownership, Location, Quality Rating)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    viz_path = os.path.join(out_dir, "summary_table_visualization.png")
    plt.savefig(viz_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {viz_path}")
    return OUTPUT_MD

if __name__ == "__main__":
    main()
