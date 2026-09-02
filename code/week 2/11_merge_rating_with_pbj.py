"""
Merge CMS Nursing Home Star Rating (1-5) with PBJ data from the same website (data.cms.gov).
Keeps all PBJ columns (Census, RN staffing, WorkDate, etc.) and adds overall_rating for grouping.

Data source: same website (data.cms.gov), same time period as PBJ.
- PBJ: Payroll Based Journal dataset (Census, Hrs_RN, etc.)
- Rating: Nursing Home Compare / Provider Data (overall_rating 1-5)

User must download the rating CSV from data.cms.gov and save as dataset/cms_nursing_home_ratings.csv.
See reports and documents/DATA_RATING_NOTE.md for details.
"""
import pandas as pd
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")

# Paths
RATING_FILE = os.path.join(DATA_DIR, "cms_nursing_home_ratings.csv")
PBJ_MERGED = os.path.join(DATA_DIR, "pbj_data_all_states_q2_2025.csv")
OUTPUT_FLORIDA_WITH_RATING = os.path.join(DATA_DIR, "pbj_data_florida_with_rating_q2_2025.csv")

# Rating file: expected column names (try these when reading)
# data.cms.gov often uses "Federal Provider Number" or "CCN" for PROVNUM, "Overall Rating" for 1-5
RATING_ID_COLUMNS = ["Federal Provider Number", "Federal_Provider_Number", "CCN", "PROVNUM", "provnum"]
RATING_VALUE_COLUMNS = ["Overall Rating", "Overall_Rating", "overall_rating", "Overall rating"]


def find_rating_id_column(df):
    for c in RATING_ID_COLUMNS:
        if c in df.columns:
            return c
    return None


def find_rating_value_column(df):
    for c in RATING_VALUE_COLUMNS:
        if c in df.columns:
            return c
    return None


def main():
    print("=" * 60)
    print("Merge Star Rating with PBJ (same website, same time)")
    print("Census and RN staffing remain from PBJ data.")
    print("=" * 60)

    # Load PBJ data (same source: data.cms.gov PBJ dataset)
    if not os.path.exists(PBJ_MERGED):
        print(f"Missing {PBJ_MERGED}. Run 02_merge_and_visualize.py first.")
        return

    pbj = pd.read_csv(PBJ_MERGED)
    pbj["WorkDate"] = pd.to_datetime(pbj["WorkDate"], format="%Y%m%d")
    fl = pbj[pbj["STATE"] == "FL"].copy()
    print(f"Florida PBJ rows: {len(fl):,} (Census, RN, etc. from data.cms.gov PBJ)")

    if not os.path.exists(RATING_FILE):
        print(f"\nRating file not found: {RATING_FILE}")
        print("1. Go to data.cms.gov → Provider Data Catalog → Nursing homes")
        print("2. Download the file that has overall star rating (1-5) and provider ID (CCN/Federal Provider Number)")
        print("3. Save it in this folder as:", RATING_FILE)
        print("4. Re-run this script.")
        # Write Florida PBJ without rating so downstream can still use it; rating will be NaN
        fl["overall_rating"] = pd.NA
        fl.to_csv(OUTPUT_FLORIDA_WITH_RATING, index=False)
        print(f"\nWrote {OUTPUT_FLORIDA_WITH_RATING} with no rating column (all NaN). Add {RATING_FILE} and re-run to merge.")
        return

    ratings = pd.read_csv(RATING_FILE)
    id_col = find_rating_id_column(ratings)
    val_col = find_rating_value_column(ratings)

    if id_col is None or val_col is None:
        print("Rating file must contain:")
        print("  - A provider ID column (one of):", RATING_ID_COLUMNS)
        print("  - A rating column (one of):", RATING_VALUE_COLUMNS)
        print("Columns in your file:", list(ratings.columns))
        return

    # Normalize to PROVNUM and overall_rating
    rating_lookup = ratings[[id_col, val_col]].copy()
    rating_lookup = rating_lookup.rename(columns={id_col: "PROVNUM", val_col: "overall_rating"})
    # Ensure PROVNUM type matches (string or int)
    rating_lookup["PROVNUM"] = rating_lookup["PROVNUM"].astype(fl["PROVNUM"].dtype)
    rating_lookup = rating_lookup.drop_duplicates(subset=["PROVNUM"])

    # Merge: keep all PBJ columns, add overall_rating
    fl = fl.merge(rating_lookup, on="PROVNUM", how="left")
    fl.to_csv(OUTPUT_FLORIDA_WITH_RATING, index=False)

    n_with_rating = fl["overall_rating"].notna().sum()
    n_total = len(fl)
    print(f"Merged. Output: {OUTPUT_FLORIDA_WITH_RATING}")
    print(f"Rows with rating: {n_with_rating:,} / {n_total:,}")
    print("Census and RN staffing columns unchanged (from PBJ).")


if __name__ == "__main__":
    main()
