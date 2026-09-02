# Star Rating and PBJ Data (Same Website, Same Time)

## Does the current Florida data have rating?

**No.** The current Florida (and all-state) PBJ files (`pbj_data_florida_q2_2025.csv`, `pbj_data_all_states_q2_2025.csv`) do **not** include the 1–5 star quality rating. They come from **data.cms.gov** (Payroll Based Journal dataset) and contain only:

- Facility ID: `PROVNUM`
- Date: `WorkDate`
- Demand: `MDScensus`
- Staffing: `Hrs_RN`, `Hrs_LPN`, `Hrs_CNA`, etc.
- Location: `STATE`, `CITY`, `COUNTY_NAME`, etc.

There is **no** `overall_rating` or star-rating column in the PBJ dataset.

---

## Adding rating from the same website (data.cms.gov)

To group by **quality rating** (1–5 stars) while keeping **Census and RN staffing from PBJ**:

1. **Same website**  
   Use the **Nursing Home Compare** (or Provider Data Catalog) dataset on **data.cms.gov** (same site as the PBJ data).

2. **Same time**  
   Use the rating file that matches your PBJ period (e.g. **Q2 2025**). CMS often publishes ratings by quarter.

3. **Merge, don’t replace**  
   Join the rating dataset to your existing PBJ data by facility ID (e.g. `PROVNUM` or CCN).  
   After the merge:
   - **Census** and **RN staffing** (and all other PBJ columns) stay exactly as in the PBJ data.
   - You only **add** a column such as `overall_rating` (1–5) for grouping.

### Steps

1. Go to **data.cms.gov** → Provider Data Catalog → **Nursing homes** (or “Nursing homes including rehab services”).
2. Download the file that contains **overall star rating** (1–5) and a **provider/facility identifier** (e.g. CCN / Federal Provider Number).  
   Save it in this project (e.g. `cms_nursing_home_ratings.csv`).
3. Run the merge script (see below). It will:
   - Read your PBJ data (Census, RN, dates, PROVNUM, etc.).
   - Read the ratings file.
   - Match by PROVNUM (or the column you configure).
   - Produce a merged file (e.g. `pbj_data_florida_with_rating.csv`) that still has **Census and RN from PBJ**, plus **overall_rating** for grouping.

---

## Merge script

The script **`11_merge_rating_with_pbj.py`**:

- Reads **PBJ data** (e.g. Florida or all states) so that **Census and RN staffing** are unchanged.
- Reads a ratings CSV (e.g. `cms_nursing_home_ratings.csv`) from the same source (data.cms.gov), same time period.
- Merges on **PROVNUM** (or equivalent ID).
- Writes a new CSV (e.g. `pbj_data_florida_with_rating_q2_2025.csv`) with all PBJ columns plus `overall_rating`.

If the ratings file is missing, the script prints instructions to download it from data.cms.gov and does not overwrite your PBJ Census/RN data.
