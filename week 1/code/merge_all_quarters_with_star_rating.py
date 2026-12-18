"""
Merge PBJ data (2024 Q1–Q4 and Q1 2025) with star rating and create one Florida-with-rating file per quarter.
- Input: dataset/PBJ_Daily_Nurse_Staffing_Q1_2024.csv ... (and optionally Q2_2025).
- Star rating: tries star_rating_Qx_YYYY.csv per quarter; falls back to star_rating_q2_2025.csv if missing.
- Output: dataset/pbj_data_florida_with_rating_q1_2024.csv, ...
"""
import pandas as pd
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")

# Quarters to process: (quarter_label, pbj_filename_suffix)
QUARTERS = [
    ("q1_2024", "PBJ_Daily_Nurse_Staffing_Q1_2024.csv"),
    ("q2_2024", "PBJ_Daily_Nurse_Staffing_Q2_2024.csv"),
    ("q3_2024", "PBJ_Daily_Nurse_Staffing_Q3_2024.csv"),
    ("q4_2024", "PBJ_Daily_Nurse_Staffing_Q4_2024.csv"),
    ("q1_2025", "PBJ_Daily_Nurse_Staffing_Q1_2025.csv"),
    ("q2_2025", "pbj_data_florida_q2_2025.csv"),  # different naming for existing Q2 2025
]

# Fallback star rating if quarter-specific file not found
DEFAULT_STAR_RATING = "star_rating_q2_2025.csv"

RATING_ID_COL = "CMS Certification Number (CCN)"
RATING_VAL_COL = "Overall Rating"


def get_rating_file_for_quarter(q_label):
    """Quarter-specific rating file: star_rating_q1_2024.csv, etc."""
    return os.path.join(DATA_DIR, f"star_rating_{q_label}.csv")


def load_rating_lookup(rating_path, provnum_dtype):
    ratings = pd.read_csv(rating_path)
    if RATING_ID_COL not in ratings.columns or RATING_VAL_COL not in ratings.columns:
        raise ValueError(f"Rating file must have '{RATING_ID_COL}' and '{RATING_VAL_COL}'. Found: {list(ratings.columns)[:8]}")
    lookup = ratings[[RATING_ID_COL, RATING_VAL_COL]].copy()
    lookup = lookup.rename(columns={RATING_ID_COL: "PROVNUM", RATING_VAL_COL: "overall_rating"})
    lookup["PROVNUM"] = lookup["PROVNUM"].astype(provnum_dtype)
    return lookup.drop_duplicates(subset=["PROVNUM"])


def main():
    for q_label, pbj_name in QUARTERS:
        pbj_file = os.path.join(DATA_DIR, pbj_name)
        if not os.path.exists(pbj_file):
            print(f"Skip {q_label}: missing {pbj_file}")
            continue

        df = pd.read_csv(pbj_file)
        if "STATE" not in df.columns:
            print(f"Skip {q_label}: no STATE column in {pbj_file}")
            continue

        fl = df[df["STATE"] == "FL"].copy()
        if len(fl) == 0:
            print(f"Skip {q_label}: no Florida rows in {pbj_file}")
            continue

        # Resolve star rating file
        rating_file = get_rating_file_for_quarter(q_label)
        if not os.path.exists(rating_file):
            rating_file = DEFAULT_STAR_RATING
        if not os.path.exists(rating_file):
            print(f"Skip {q_label}: no rating file (tried {get_rating_file_for_quarter(q_label)} and {DEFAULT_STAR_RATING})")
            continue

        try:
            rating_lookup = load_rating_lookup(rating_file, fl["PROVNUM"].dtype)
        except Exception as e:
            print(f"Skip {q_label}: {e}")
            continue

        fl_merged = fl.merge(rating_lookup, on="PROVNUM", how="left")
        out_file = os.path.join(DATA_DIR, f"pbj_data_florida_with_rating_{q_label}.csv")
        fl_merged.to_csv(out_file, index=False)
        n_with = fl_merged["overall_rating"].notna().sum()
        print(f"{q_label}: {out_file}  ({n_with:,} / {len(fl_merged):,} rows with rating, from {rating_file})")


if __name__ == "__main__":
    main()
