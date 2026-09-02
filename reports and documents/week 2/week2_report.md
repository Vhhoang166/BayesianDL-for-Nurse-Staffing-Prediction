# Report 2: Florida Nursing Home Time Series Analysis
## Demand vs Staffing Volatility Analysis

---

## Table of Contents

1. [Overview](#overview)
2. [Analysis Objectives](#analysis-objectives)
3. [Methodology](#methodology)
4. [Visualizations Created](#visualizations-created)
5. [Key Findings](#key-findings)
6. [Statistical Summary](#statistical-summary)
7. [Interpretation Guide](#interpretation-guide)
8. [How to Run](#how-to-run)

---

## Overview

This report documents a detailed time series analysis of 32 randomly selected Florida nursing homes, examining the volatility and patterns of both demand (census) and staffing supply (CNA, RN, LPN hours). The analysis focuses on identifying:

- **Regime changes**: Sudden shifts in census or staffing levels
- **Sudden drops**: Sharp decreases in staffing or census
- **Unexplained volatility**: High day-to-day variation that cannot be explained by normal patterns
- **Demand vs Supply Volatility**: Comparison of how "nasty" (volatile) demand is compared to staffing

**Key Insight**: This analysis helps understand whether staffing volatility is driven by demand-side changes (census) or supply-side factors (staffing decisions, availability, etc.).

---

## Analysis Objectives

The primary goal is to compare the volatility of:
1. **Demand (Census)**: Patient census counts over time
2. **Supply (Staffing Hours)**: CNA, RN, and LPN staffing hours
3. **Staffing-to-Resident Ratios**: Efficiency metrics (hours per patient)

By examining raw, unsmoothed time series data, we can identify:
- Which facilities experience high volatility
- Whether volatility is driven by demand or supply factors
- Patterns of regime changes or sudden drops
- Facilities requiring special attention for staffing planning

---

## Methodology

### Data Selection

- **State**: Florida (FL)
- **Total Facilities Available**: 687 facilities
- **Selected Facilities**: 32 facilities (randomly selected with seed=42 for reproducibility)
- **Time Period**: April 1 - June 30, 2025 (Q2)
- **Records per Facility**: ~91 daily records

### Selection Process

1. Filter all Florida facilities from merged dataset
2. Randomly select 32 facilities using random seed (42) for reproducibility
3. Sort facilities by PROVNUM for consistent ordering
4. Group facilities into 8 groups of 4 facilities each

### Metrics Calculated

For each facility, the following metrics are calculated:

**Census Metrics**:
- Mean census
- Standard deviation of census
- Coefficient of Variation (CV) = std / mean

**Staffing Hours Metrics**:
- Mean CNA, RN, LPN hours
- Standard deviation of each
- Coefficient of Variation (CV) for each

**Staffing-to-Resident Ratio Metrics**:
- Mean CNA, RN, LPN ratios (hours per patient)
- Standard deviation of each ratio
- Coefficient of Variation (CV) for each ratio

**Coefficient of Variation (CV)** is used as the primary volatility metric because it:
- Normalizes variation by mean (allows comparison across facilities of different sizes)
- Provides a unitless measure of relative variability
- Values < 0.1 indicate low volatility, > 0.2 indicate high volatility

---

## Visualizations Created

### Grouped Facility Visualizations (8 files)

**Files**: `18_florida_facilities_group_01.png` through `18_florida_facilities_group_08.png`

Each file contains 4 facilities, with 3 time series plots per facility:

1. **Census Time Series** (Top row)
   - Raw daily census counts
   - Red dashed line: Mean census
   - Title includes facility name, location, and census CV

2. **Staffing Hours Time Series** (Middle row)
   - CNA hours (green line with circles)
   - RN hours (red line with squares)
   - LPN hours (blue line with triangles)
   - Title includes CV for each staffing type

3. **Staffing-to-Resident Ratio** (Bottom row)
   - CNA ratio (green line with circles)
   - RN ratio (red line with squares)
   - LPN ratio (blue line with triangles)
   - Title includes CV for each ratio

**Key Features**:
- **No smoothing**: Raw data only, no averaging or smoothing applied
- **Facility information**: Each plot includes facility name, city, and county
- **Volatility metrics**: CV values displayed for quick comparison
- **Date range**: Full Q2 2025 period (April-June)

### Summary Visualization (1 file)

**File**: `19_florida_volatility_summary.png`

A 4-panel summary analysis:

1. **Demand vs Supply Volatility Scatter Plot** (Top left)
   - X-axis: Census CV (demand volatility)
   - Y-axis: Staffing Hours CV (supply volatility)
   - Three scatter series: CNA (green), RN (red), LPN (blue)
   - Diagonal line (y=x) shows equal volatility
   - Points above the line: Staffing more volatile than demand
   - Points below the line: Demand more volatile than staffing

2. **Staffing-to-Resident Ratio Volatility by Facility** (Top right)
   - Bar chart showing CV for CNA, RN, LPN ratios
   - Grouped bars for each facility
   - Allows comparison of ratio volatility across facilities

3. **Volatility Distribution Comparison** (Bottom left)
   - Box plots comparing CV distributions
   - Four groups: Census (demand), CNA, RN, LPN
   - Shows median, quartiles, and outliers
   - Reveals which metric has highest overall volatility

4. **Census Time Series Overlay** (Bottom right)
   - First 5 facilities overlaid on same plot
   - Shows different census patterns and volatility levels
   - Helps visualize regime changes and sudden drops

---

## Key Findings

### 1. Demand (Census) Volatility

**Overall Statistics**:
- **Mean CV**: 0.0391 (very low volatility)
- **Median CV**: 0.0317 (highly stable)
- **Standard Deviation**: 0.0186
- **Range**: 0.0183 to 0.0934

**Interpretation**:
- All 32 facilities have **low census volatility** (CV < 0.1)
- Census is highly predictable and stable
- No facilities show high demand-side volatility
- **Key Insight**: Demand is generally stable, so staffing volatility is likely driven by supply-side factors

### 2. Staffing Hours Volatility

**CNA Hours**:
- **Mean CV**: 0.0700
- **Median CV**: 0.0606
- **Range**: Moderate variation across facilities

**RN Hours**:
- **Mean CV**: 0.3558 (highest volatility)
- **Median CV**: 0.2842
- **Range**: High variation, some facilities very volatile

**LPN Hours**:
- **Mean CV**: 0.1957
- **Median CV**: 0.1736
- **Range**: Moderate to high variation

**Key Observations**:
- **RN has highest volatility** (CV ~0.36), followed by LPN (CV ~0.20), then CNA (CV ~0.07)
- RN volatility is **9x higher** than census volatility
- CNA volatility is **1.8x higher** than census volatility
- **Key Insight**: Staffing volatility is much higher than demand volatility, especially for RN

### 3. Staffing-to-Resident Ratio Volatility

**CNA Ratio**:
- **Mean CV**: 0.0670
- **Median CV**: 0.0571

**RN Ratio**:
- **Mean CV**: 0.3576 (highest)
- **Median CV**: 0.2856

**LPN Ratio**:
- **Mean CV**: 0.1975
- **Median CV**: 0.1702

**Key Observations**:
- Ratio volatility mirrors staffing hours volatility
- RN ratios show highest variation
- **Key Insight**: Even after normalizing by census, RN staffing shows high day-to-day variation

### 4. Facilities with High Volatility

**High CNA Volatility (CV > 0.1)**:
- 4 facilities identified:
  - PROVNUM 105523: CV = 0.1015
  - PROVNUM 105817: CV = 0.1679
  - PROVNUM 106067: CV = 0.1323
  - PROVNUM 106068: CV = 0.1227

**High Census Volatility**:
- **None**: All facilities have CV < 0.1

**Key Insight**: High staffing volatility is not driven by demand volatility, suggesting supply-side factors (staffing decisions, availability, scheduling) are the primary drivers.

### 5. Demand vs Supply Comparison

**Scatter Plot Analysis**:
- Most points are **above the y=x line**, indicating staffing is more volatile than demand
- RN points are furthest from the line (highest staffing volatility relative to demand)
- CNA points are closest to the line (most aligned with demand volatility)
- **Key Insight**: Staffing volatility exceeds demand volatility, especially for RN

---

## Statistical Summary

### Census (Demand) Volatility
- **Mean CV**: 0.0391
- **Median CV**: 0.0317
- **Std CV**: 0.0186
- **Min CV**: 0.0183 (Facility 105311)
- **Max CV**: 0.0934 (Facility 105523)

### Staffing Hours Volatility
- **CNA**: Mean CV 0.0700, Median 0.0606
- **RN**: Mean CV 0.3558, Median 0.2842
- **LPN**: Mean CV 0.1957, Median 0.1736

### Staffing-to-Resident Ratio Volatility
- **CNA Ratio**: Mean CV 0.0670, Median 0.0571
- **RN Ratio**: Mean CV 0.3576, Median 0.2856
- **LPN Ratio**: Mean CV 0.1975, Median 0.1702

### Volatility Ranking (from lowest to highest)
1. **Census (Demand)**: CV = 0.039 (lowest)
2. **CNA Hours**: CV = 0.070 (low)
3. **CNA Ratio**: CV = 0.067 (low)
4. **LPN Hours**: CV = 0.196 (moderate)
5. **LPN Ratio**: CV = 0.198 (moderate)
6. **RN Hours**: CV = 0.356 (high)
7. **RN Ratio**: CV = 0.358 (high)

---

## Interpretation Guide

### How to Read the Grouped Visualizations

1. **Census Time Series**:
   - **Stable pattern**: Flat line with small variations → Predictable demand
   - **Regime change**: Sudden shift up or down → Facility size change, new unit opened/closed
   - **Sudden drop**: Sharp decrease → Possible data issue or major event
   - **High volatility**: Large day-to-day swings → Unusual, may indicate data quality issues

2. **Staffing Hours Time Series**:
   - **Smooth pattern**: Consistent staffing → Good scheduling
   - **High volatility**: Large swings → Possible scheduling issues, staff availability problems
   - **Weekend effect**: Lower staffing on weekends → Normal pattern
   - **Regime change**: Sudden shift → Policy change, new staffing model

3. **Staffing-to-Resident Ratio**:
   - **Stable ratio**: Flat line → Consistent staffing per patient
   - **Increasing ratio**: Upward trend → More hours per patient (may indicate quality improvement or census decline)
   - **Decreasing ratio**: Downward trend → Fewer hours per patient (may indicate efficiency gains or census increase)
   - **High volatility**: Large swings → Inconsistent staffing relative to census

### What to Look For

**Regime Changes**:
- Sudden, sustained shift in census or staffing level
- May indicate: Facility expansion/contraction, policy change, management change
- Look for: Step function pattern in time series

**Sudden Drops**:
- Sharp, temporary decrease in census or staffing
- May indicate: Data quality issue, major event (hurricane, emergency), reporting error
- Look for: Single-day or few-day drops that don't recover

**Unexplained Volatility**:
- High day-to-day variation without clear pattern
- May indicate: Poor scheduling, staff availability issues, data quality problems
- Look for: High CV values (> 0.2) with noisy time series

**Demand vs Supply Mismatch**:
- High staffing volatility despite stable census
- May indicate: Supply-side issues (scheduling, availability, management)
- Look for: High staffing CV with low census CV

### Red Flags

1. **Census CV > 0.1**: Unusually high demand volatility (none found in this sample)
2. **RN CV > 0.4**: Very high RN volatility (several facilities)
3. **Ratio CV > 0.3**: Inconsistent staffing per patient (several facilities)
4. **Sudden drops**: May indicate data quality or emergency situations
5. **Regime changes**: May require investigation of facility changes

---

## How to Run

### Prerequisites

- Python 3.8+
- Required packages: `pandas`, `numpy`, `matplotlib`, `seaborn`
- Merged data file: `pbj_data_all_states_q2_2025.csv` (generated by `02_merge_and_visualize.py`)

### Running the Analysis

```bash
python 08_florida_facility_analysis.py
```

### Output Files

The script generates:
- **8 grouped visualizations**: `visualizations/18_florida_facilities_group_01.png` through `18_florida_facilities_group_08.png`
- **1 summary visualization**: `visualizations/19_florida_volatility_summary.png`
- **Console output**: Statistical summary and facility list

### Expected Runtime

- **Time**: ~2-3 minutes
- **Output size**: ~15-20 MB total (all PNG files)

### Customization

To analyze different facilities or states:

1. **Change number of facilities**: Modify `num_facilities_to_select` (line 35)
2. **Change state**: Modify filter `df[df['STATE'] == 'FL']` (line 25)
3. **Change random seed**: Modify `random.seed(42)` (line 34) for different random selection
4. **Change facilities per group**: Modify `facilities_per_group` (line 55)

---

## Selected Facilities

The analysis examined 32 randomly selected Florida facilities:

1. COMMUNITY CONVALESCENT CENTER (Plant City, Hillsborough)
2. RIVERWOOD CENTER (Jacksonville, Duval)
3. THE BRISTOL CARE CENTER (Tampa, Hillsborough)
4. PINES OF SARASOTA (Sarasota, Sarasota)
5. NORTH HEALTHCARE AND REHABILITATION CENT (Saint Petersburg, Pinellas)
6. OAK HAVEN REHAB AND NURSING CENTER (Auburndale, Polk)
7. DAYTONA BEACH HEALTH AND REHABILITATION (Daytona Beach, Volusia)
8. CANTERBURY TOWERS INC (Tampa, Hillsborough)
9. LAKE MONTGOMERY HEALTH AND REHABILITATIO (Lake City, Columbia)
10. BIRCHWOOD HEALTH AND REHABILITATION CENT (Sarasota, Sarasota)
11. ABBEY DELRAY SOUTH (Delray Beach, Palm Beach)
12. LOURDES-NOREEN MCKEEN RESIDENCE FOR GERI (West Palm Beach, Palm Beach)
13. PALM BEACH NURSING CENTER (Lake Worth, Palm Beach)
14. RIVERWOOD HEALTHCARE & REHABILITATION CE (Starke, Bradford)
15. GANDY FL OPCO, LLC (Tampa, Hillsborough)
16. EMERALD NURSING AND REHABILITATION CENTE (Hollywood, Broward)
17. SEABRANCH HEALTH AND REHABILITATION CENT (Stuart, Martin)
18. NORTH PORT REHABILITATION AND NURSING CE (North Port, Sarasota)
19. LOTUS NURSING AND REHABILITATION CENTER (Orlando, Orange)
20. SPRINGS AT LAKE POINTE WOODS (Sarasota, Sarasota)
21. AVIATA AT ORANGE PARK (Orange Park, Clay)
22. SOLARIS HEALTHCARE LAKE CITY (Lake City, Columbia)
23. PORT ORANGE NURSING AND REHAB CENTER (Port Orange, Volusia)
24. PLYMOUTH HARBOR INCORPORATED (Sarasota, Sarasota)
25. LIFE CARE CENTER OF ORANGE PARK (Orange Park, Clay)
26. LIFE CARE CENTER OF PORT SAINT LUCIE (Port Saint Lucie, St. Lucie)
27. VIVO HEALTHCARE ST PETERSBURG (Saint Petersburg, Pinellas)
28. NURSING CENTER AT LA POSADA, THE (Palm Beach Gardens, Palm Beach)
29. LAKEVIEW TERRACE REHAB AND HEALTH CARE C (Altoona, Lake)
30. FREEDOM POINTE HEALTH CENTER (The Villages, Lake)
31. PRUITTHEALTH - FLEMING ISLAND (Fleming Island, Clay)
32. THE PRESERVE (Fort Myers, Lee)

---

## Conclusions

### Main Findings

1. **Demand is Stable**: All 32 facilities show low census volatility (CV < 0.1), indicating predictable demand patterns.

2. **Staffing is More Volatile**: Staffing hours show significantly higher volatility than census, especially for RN (CV ~0.36 vs census CV ~0.04).

3. **Supply-Side Drivers**: Since demand is stable but staffing is volatile, the volatility is likely driven by supply-side factors:
   - Staffing scheduling decisions
   - Staff availability
   - Management practices
   - Resource allocation

4. **RN is Most Volatile**: RN hours show the highest volatility (CV ~0.36), followed by LPN (CV ~0.20), then CNA (CV ~0.07).

5. **Facilities Needing Attention**: 4 facilities show high CNA volatility (CV > 0.1), suggesting potential scheduling or management issues.

### Implications

- **Staffing Planning: Focus on supply-side factors** rather than demand-side factors when addressing volatility
- **RN Scheduling: Special attention needed** for RN staffing due to high volatility
- **Predictability: Demand is highly predictable**, making it easier to plan staffing if supply-side factors are managed
- **Quality Assurance: High volatility facilities** may need review of scheduling practices

### Recommendations

1. **Investigate High Volatility Facilities**: Review scheduling practices for facilities with CV > 0.1
2. **RN Staffing Strategy**: Develop specific strategies to reduce RN volatility
3. **Demand Forecasting**: Leverage stable demand patterns for better staffing planning
4. **Supply-Side Management**: Focus on improving scheduling, availability, and resource allocation

---

## References

- **Data Source**: CMS Payroll Based Journal (PBJ) Daily Nurse Staffing Data
- **Analysis Script**: `08_florida_facility_analysis.py`
- **Main Report**: See `report_1.md` for comprehensive project documentation

---

## Contact & Support

For questions about this analysis:
- Review the main project documentation: `report_1.md`
- Check the analysis script: `08_florida_facility_analysis.py`
- Examine the generated visualizations in the `visualizations/` directory


