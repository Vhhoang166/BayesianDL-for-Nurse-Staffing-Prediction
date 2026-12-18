"""
Merge star_rating_q2_2025.csv with PBJ Florida dataset.
Output: same PBJ Florida columns + 1 new column (overall_rating).
Saves to dataset/pbj_data_florida_with_rating_q2_2025.csv.
"""
import pandas as pd
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
PBJ_FLORIDA = os.path.join(DATA_DIR, "pbj_data_florida_q2_2025.csv")
STAR_RATING_FILE = os.path.join(DATA_DIR, "star_rating_q2_2025.csv")
OUTPUT = os.path.join(DATA_DIR, "pbj_data_florida_with_rating_q2_2025.csv")

def main():
    if not os.path.exists(PBJ_FLORIDA):
        print(f"Missing {PBJ_FLORIDA}.")
        return
    if not os.path.exists(STAR_RATING_FILE):
        print(f"Missing {STAR_RATING_FILE}.")
        return

    fl = pd.read_csv(PBJ_FLORIDA)
    print(f"Florida PBJ rows: {len(fl):,}")

    ratings = pd.read_csv(STAR_RATING_FILE)
    # star_rating.csv uses "CMS Certification Number (CCN)" and "Overall Rating"
    id_col = "CMS Certification Number (CCN)"
    val_col = "Overall Rating"
    if id_col not in ratings.columns or val_col not in ratings.columns:
        print(f"Expected columns in {STAR_RATING_FILE}: '{id_col}', '{val_col}'")
        print("Found:", list(ratings.columns)[:10], "...")
        return

    rating_lookup = ratings[[id_col, val_col]].copy()
    rating_lookup = rating_lookup.rename(columns={id_col: "PROVNUM", val_col: "overall_rating"})
    rating_lookup["PROVNUM"] = rating_lookup["PROVNUM"].astype(fl["PROVNUM"].dtype)
    rating_lookup = rating_lookup.drop_duplicates(subset=["PROVNUM"])

    fl_merged = fl.merge(rating_lookup, on="PROVNUM", how="left")
    fl_merged.to_csv(OUTPUT, index=False)

    n_with = fl_merged["overall_rating"].notna().sum()
    print(f"Output: {OUTPUT}")
    print(f"Rows with rating: {n_with:,} / {len(fl_merged):,}")

if __name__ == "__main__":
    main()
