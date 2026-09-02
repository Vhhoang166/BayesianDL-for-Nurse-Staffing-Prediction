"""
Week 6 - Step 4: Profile final exploratory clusters.

This script turns the selected Week 6 clustering outputs into interpretation-ready
tables and a short narrative report. It is exploratory only and does not train
predictive, deep learning, or transfer learning models.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from week6_common import DATA_DIR, OUTPUT_DIR, PROVNUM_COL


PROVIDER_COLUMNS = {
    "CMS Certification Number (CCN)": "PROVNUM",
    "Ownership Type": "ownership_type",
    "Number of Certified Beds": "certified_beds",
    "Chain Name": "chain_name",
    "Number of Facilities in Chain": "chain_facility_count",
    "Overall Rating": "cms_overall_rating",
    "Health Inspection Rating": "health_inspection_rating",
    "Staffing Rating": "staffing_rating",
    "QM Rating": "qm_rating",
    "Rating Cycle 1 Total Number of Health Deficiencies": "cycle1_total_health_deficiencies",
    "Total Weighted Health Survey Score": "total_weighted_health_survey_score",
    "Number of Fines": "number_of_fines",
    "Total Amount of Fines in Dollars": "total_fines_dollars",
    "Total Number of Penalties": "total_number_of_penalties",
    "County/Parish": "cms_county",
}


FALLBACK_FORMULAS = {
    "dtw_z": "dtw_z",
    "euclidean_z": "euclidean_z",
    "corr_z": "corr_z",
    "euclidean_raw": "euclidean_raw",
    "level_diff": "level_diff",
}


def normalize_provnum(value):
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return text.zfill(6) if text.isdigit() else text


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def format_threshold_label(t: float) -> str:
    if np.isclose(t, round(t)):
        return str(int(round(t)))
    return f"{t:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def load_metric_formulas():
    manifest_path = Path(OUTPUT_DIR) / "matrices" / "metric_combinations.csv"
    formulas = FALLBACK_FORMULAS.copy()
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        for row in manifest.itertuples(index=False):
            formulas[str(row.combo_metric)] = str(row.formula)
    return formulas


def scenario_from_row(row, key, title, formulas):
    metric = str(row.metric)
    target = str(row.target)
    linkage = str(row.linkage)
    return {
        "key": key,
        "target": target.upper(),
        "title": title,
        "folder": f"compare_{target}_{metric}_{linkage}_t{format_threshold_label(float(row.t))}",
        "metric": metric,
        "formula": formulas.get(metric, metric),
    }


def load_final_scenarios():
    best_path = Path(OUTPUT_DIR) / "comparison" / "best_configurations.csv"
    if not best_path.exists():
        raise FileNotFoundError(f"Missing comparison results: {best_path}")

    formulas = load_metric_formulas()
    best = pd.read_csv(best_path).sort_values("objective")
    cna_best = best[best["target"] == "cna"].iloc[0]
    rn_best = best[best["target"] == "rn"].iloc[0]

    cna_dtw = best[
        (best["target"] == "cna")
        & (best["metric"] == "dtw_z")
        & (best["linkage"] == "complete")
    ]
    cna_alt = cna_dtw.iloc[0] if not cna_dtw.empty else cna_best

    return [
        scenario_from_row(cna_best, "cna_primary", "CNA primary recommendation", formulas),
        scenario_from_row(cna_alt, "cna_alternative", "CNA smaller-cluster sensitivity", formulas),
        scenario_from_row(rn_best, "rn_primary", "RN primary recommendation", formulas),
    ]


def load_provider_metadata():
    rating_path = Path(DATA_DIR) / "star_rating_q2_2025.csv"
    if not rating_path.exists():
        return pd.DataFrame(columns=["PROVNUM"])

    raw = pd.read_csv(rating_path, low_memory=False, dtype=str)
    keep = [c for c in PROVIDER_COLUMNS if c in raw.columns]
    meta = raw[keep].rename(columns=PROVIDER_COLUMNS).copy()
    meta["PROVNUM"] = meta["PROVNUM"].map(normalize_provnum)

    numeric_cols = [
        "certified_beds",
        "chain_facility_count",
        "cms_overall_rating",
        "health_inspection_rating",
        "staffing_rating",
        "qm_rating",
        "cycle1_total_health_deficiencies",
        "total_weighted_health_survey_score",
        "number_of_fines",
        "total_fines_dollars",
        "total_number_of_penalties",
    ]
    for col in numeric_cols:
        if col in meta.columns:
            meta[col] = numeric(meta[col])
    return meta.drop_duplicates("PROVNUM")


def top_value(series):
    s = series.dropna().astype(str)
    s = s[s.str.strip() != ""]
    if s.empty:
        return ""
    return s.value_counts().idxmax()


def level_label(value, low, high, target):
    if value <= low:
        return f"lower {target} level"
    if value >= high:
        return f"higher {target} level"
    return f"moderate {target} level"


def volatility_label(value, high):
    return "high volatility" if value >= high else "stable-to-moderate volatility"


def make_cluster_label(row, level_low, level_high, vol_high, target):
    parts = [
        level_label(row["mean_of_facility_means"], level_low, level_high, target),
        volatility_label(row["mean_daily_volatility"], vol_high),
    ]
    if row.get("mean_zero_day_fraction", 0) >= 0.01:
        parts.append("zero-day signal")
    return " / ".join(parts)


def level_tightness_label(row):
    mean_level = float(row.get("mean_of_facility_means", 0.0))
    mean_range = float(row.get("mean_range", 0.0))
    if mean_level <= 0:
        return "unknown level tightness"
    ratio = mean_range / mean_level
    if ratio <= 0.35:
        return "tight level range"
    if ratio <= 0.75:
        return "moderate level range"
    return "wide level range"


def summarize_scenario(config, provider_meta, out_dir):
    scenario_dir = Path(OUTPUT_DIR) / config["folder"]
    fac_path = scenario_dir / "facility_cluster_stats.csv"
    cluster_path = scenario_dir / "cluster_summary.csv"
    rating_path = scenario_dir / "cluster_rating_summary.csv"
    if not fac_path.exists() or not cluster_path.exists():
        raise FileNotFoundError(f"Missing scenario summaries for {config['folder']}")

    fac = pd.read_csv(fac_path, dtype={PROVNUM_COL: str}, low_memory=False)
    fac[PROVNUM_COL] = fac[PROVNUM_COL].map(normalize_provnum)
    enriched = fac.merge(provider_meta, on=PROVNUM_COL, how="left")
    for col in PROVIDER_COLUMNS.values():
        if col not in enriched.columns:
            enriched[col] = np.nan
    enriched.to_csv(out_dir / f"{config['key']}_enriched_facility_stats.csv", index=False)

    cluster = pd.read_csv(cluster_path)
    rating = pd.read_csv(rating_path) if rating_path.exists() else pd.DataFrame()

    extra = (
        enriched.groupby("cluster", as_index=False)
        .agg(
            top_county=("COUNTY_NAME", top_value),
            top_ownership_type=("ownership_type", top_value),
            mean_certified_beds=("certified_beds", "mean"),
            median_certified_beds=("certified_beds", "median"),
            mean_staffing_rating=("staffing_rating", "mean"),
            mean_health_inspection_rating=("health_inspection_rating", "mean"),
            mean_health_deficiencies=("cycle1_total_health_deficiencies", "mean"),
            mean_weighted_health_score=("total_weighted_health_survey_score", "mean"),
            mean_total_penalties=("total_number_of_penalties", "mean"),
            facilities_with_provider_metadata=("ownership_type", lambda s: int(s.notna().sum())),
        )
    )

    profile = cluster.merge(extra, on="cluster", how="left")
    if not rating.empty:
        profile = profile.merge(rating, on="cluster", how="left")

    level_low = profile["mean_of_facility_means"].quantile(0.33)
    level_high = profile["mean_of_facility_means"].quantile(0.67)
    vol_high = profile["mean_daily_volatility"].quantile(0.75)
    profile["cluster_label"] = profile.apply(
        lambda row: make_cluster_label(row, level_low, level_high, vol_high, config["target"]),
        axis=1,
    )

    profile["mean_range"] = profile["max_facility_mean"] - profile["min_facility_mean"]
    profile["level_tightness"] = profile.apply(level_tightness_label, axis=1)
    profile["review_flag"] = np.where(
        (profile["mean_zero_day_fraction"] >= 0.01)
        | (profile["mean_range"] >= profile["mean_range"].quantile(0.85))
        | (profile["mean_daily_volatility"] >= vol_high),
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
        "level_tightness",
        "top_county",
        "top_ownership_type",
        "mean_certified_beds",
        "mean_overall_rating",
        "mean_staffing_rating",
        "mean_health_inspection_rating",
        "mean_health_deficiencies",
        "mean_total_penalties",
    ]
    cols = [c for c in cols if c in profile.columns]
    profile = profile[cols].sort_values(["n_facilities", "cluster"], ascending=[False, True])
    profile.to_csv(out_dir / f"{config['key']}_cluster_profile_table.csv", index=False)

    review = profile[profile["review_flag"] == "review"].copy()
    review.to_csv(out_dir / f"{config['key']}_clusters_for_manual_review.csv", index=False)
    return profile


def write_narrative(profiles, out_dir):
    lines = [
        "# Week 6 Final Cluster Profile Narrative",
        "",
        "This file summarizes the final exploratory cluster profiles generated after the Week 6 clustering rerun.",
        "It is descriptive only; it does not train or evaluate predictive, deep learning, or transfer learning models.",
        "These outputs prepare a cleaner later modeling stage by first making the clusters understandable.",
        "",
    ]

    for config, profile in profiles:
        lines.extend(
            [
                f"## {config['title']}",
                "",
                f"- Scenario folder: `{config['folder']}`",
                f"- Metric: `{config['metric']}`",
                f"- Formula: `{config['formula']}`",
                f"- Number of clusters profiled: `{len(profile)}`",
                f"- Clusters flagged for manual review: `{int((profile['review_flag'] == 'review').sum())}`",
                "",
                "Largest clusters:",
                "",
            ]
        )
        for row in profile.head(8).itertuples(index=False):
            rating = getattr(row, "mean_overall_rating", np.nan)
            rating_text = "rating unavailable" if pd.isna(rating) else f"mean rating {rating:.2f}"
            county = getattr(row, "top_county", "")
            county_text = f", most common county {county}" if county else ""
            lines.append(
                f"- Cluster {int(row.cluster)}: {row.cluster_label}; n={int(row.n_facilities)}, "
                f"mean level={row.mean_of_facility_means:.2f}, volatility={row.mean_daily_volatility:.2f}, "
                f"level range={row.mean_range:.2f}, {rating_text}{county_text}."
            )
        lines.append("")
        review = profile[profile["review_flag"] == "review"].head(8)
        if not review.empty:
            lines.append("Manual-review priorities:")
            lines.append("")
            for row in review.itertuples(index=False):
                lines.append(
                    f"- Cluster {int(row.cluster)}: {row.cluster_label}; n={int(row.n_facilities)}, "
                    f"zero-day fraction={row.mean_zero_day_fraction:.3f}, "
                    f"range={row.max_facility_mean - row.min_facility_mean:.2f}."
                )
            lines.append("")

    lines.extend(
        [
            "## CNA reporting recommendation",
            "",
            "Use the current best objective result as the main exploratory result after rerun.",
            "Because the objective now includes cluster count, size balance, and within-cluster level tightness, the selected result should better match the requirement that facilities in the same cluster have similar staffing levels.",
            "Keep the `dtw_z + complete` CNA result as a sensitivity result because it isolates shape-based clustering.",
            "",
            "## What this fixes",
            "",
            "- Adds cluster-by-cluster narratives for the final CNA and RN scenarios.",
            "- Adds a presentation-ready cluster profile table for the final scenarios.",
            "- Flags clusters with high volatility, wide ranges, or nontrivial zero-day fractions.",
            "- Adds comparison with available CMS descriptive variables beyond `overall_rating` when the rating file is present.",
            "",
            "## What still needs human interpretation",
            "",
            "- The generated labels are rule-based draft labels, not final manuscript names.",
            "- Clusters flagged for review should be checked against their temporal PNGs.",
            "- The advisor should confirm whether to present the CNA sensitivity result in the main text or appendix.",
        ]
    )
    (out_dir / "final_cluster_profile_narrative.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    out_dir = Path(OUTPUT_DIR) / "final_cluster_profiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    provider_meta = load_provider_metadata()
    provider_meta.to_csv(out_dir / "provider_metadata_used.csv", index=False)

    profiles = []
    for config in load_final_scenarios():
        profile = summarize_scenario(config, provider_meta, out_dir)
        profiles.append((config, profile))

    write_narrative(profiles, out_dir)
    print(f"Saved final cluster profiles to: {out_dir}")


if __name__ == "__main__":
    main()
