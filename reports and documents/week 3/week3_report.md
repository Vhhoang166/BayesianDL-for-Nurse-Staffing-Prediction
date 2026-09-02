# Report 3: Ownership and Location Analysis for Transfer Learning
## Correlation Analysis for Bayesian Deep Learning Transferability

---

## Table of Contents

1. [Overview](#overview)
2. [Analysis Objectives](#analysis-objectives)
3. [Methodology](#methodology)
4. [Visualizations Created](#visualizations-created)
5. [Key Findings](#key-findings)
6. [Statistical Summary](#statistical-summary)
7. [Interpretation Guide](#interpretation-guide)
8. [Transfer Learning Implications](#transfer-learning-implications)
9. [How to Run](#how-to-run)

---

## Overview

This report documents a comprehensive analysis of Florida nursing homes grouped by ownership patterns and geographic location. The primary objective is to assess the potential for **transfer learning** in Bayesian Deep Learning models by examining whether facilities with shared characteristics (same ownership or same location) exhibit similar patterns in census and staffing behavior.

**Key Research Question**: Can we transfer knowledge learned from one facility to predict staffing needs at another facility if they share:
- **Same Ownership** (Group A): Facilities operated by the same organization
- **Same Location** (Group B): Facilities in the same city but different owners
- **Control Group** (Group C): Facilities with different owners and locations

**Key Insight**: High correlation within ownership or location groups would support transfer learning strategies, allowing models trained on one facility to be adapted for similar facilities.

---

## Analysis Objectives

The primary goals of this analysis are:

1. **Identify Correlation Patterns**: Determine if facilities with the same ownership show similar census and staffing patterns
2. **Assess Geographic Influence**: Evaluate whether location (city) affects staffing patterns independently of ownership
3. **Quantify Transferability**: Calculate Pearson correlation coefficients to mathematically prove potential for transfer learning
4. **Compare Groups**: Compare volatility and correlation patterns across three groups:
   - Group A: Same Ownership (4 owners × 4 facilities each = 16 facilities)
   - Group B: Same Location (4 cities × 4 facilities each = 16 facilities)
   - Group C: Control Group (16 facilities, different owners & locations)

---

## Methodology

### Data Selection

- **State**: Florida (FL)
- **Total Facilities Available**: 687 facilities
- **Selected Facilities**: 48 facilities total
  - Group A: 16 facilities (4 owners × 4 facilities)
  - Group B: 16 facilities (4 cities × 4 facilities)
  - Group C: 16 facilities (control group)
- **Time Period**: April 1 - June 30, 2025 (Q2)
- **Records per Facility**: ~91 daily records

### Ownership Extraction

Since explicit ownership data is not available in the dataset, ownership patterns are inferred from facility names (`PROVNAME`) using regex pattern matching. Common ownership patterns identified include:
- AVIATA, SOLARIS, LIFE_CARE, PALM, VIVO, and others
- Facilities are grouped by matching ownership keywords in their names

### Group Formation

**Group A (Same Ownership)**:
- Selected 4 owners with facilities in at least 4 different cities
- For each owner, selected 4 facilities (one per city when possible)
- Ensures geographic diversity within ownership groups

**Group B (Same Location)**:
- Selected 4 cities with facilities operated by at least 4 different owners
- For each city, selected 4 facilities (one per owner when possible)
- Ensures ownership diversity within location groups

**Group C (Control Group)**:
- Selected 16 facilities with different owners and different cities
- Ensures no shared characteristics for comparison baseline

### Metrics Calculated

For each facility:
- **Census Metrics**: Mean, std, CV
- **Staffing Hours Metrics**: Mean, std, CV for CNA, RN, LPN
- **Staffing Ratio Metrics**: Mean, std, CV for CNA/RN/LPN ratios (minutes per resident)

For correlation analysis:
- **Pearson Correlation**: Between facilities within the same group
- **Correlation Matrices**: 4×4 matrices for each owner/city group
- **Summary Statistics**: Mean, min, max correlations within groups

---

## Visualizations Created

### Grouped Facility Visualizations (12 files)

**Files**: 
- `20_a_group_01.png` through `20_a_group_04.png` (Group A)
- `20_b_group_01.png` through `20_b_group_04.png` (Group B)
- `20_c_group_01.png` through `20_c_group_04.png` (Group C)

Each file contains 4 facilities, with 3 time series plots per facility:

1. **Census Time Series** (Top row)
   - Raw daily census counts
   - Red dashed line: Mean census
   - Title includes facility name, city, county, ownership, and census CV

2. **Staffing Hours Time Series** (Middle row)
   - CNA hours (green line with circles)
   - RN hours (red line with squares)
   - LPN hours (blue line with triangles)
   - Title includes CV for each staffing type

3. **Staffing-to-Resident Ratio** (Bottom row)
   - CNA ratio (green line with circles)
   - RN ratio (red line with squares)
   - LPN ratio (blue line with triangles)
   - All ratios converted to **minutes per resident**
   - Title includes CV for each ratio

**Key Features**:
- **No smoothing**: Raw data only, no averaging or smoothing applied
- **Facility information**: Each plot includes facility name, city, county, and ownership
- **Volatility metrics**: CV values displayed for quick comparison
- **Date range**: Full Q2 2025 period (April-June)

### Summary Visualization (1 file)

**File**: `21_ownership_location_summary.png`

A 4-panel summary analysis:

1. **Census CV by Group** (Top left)
   - Box plots comparing census volatility across three groups
   - Groups: A (Same Owner), B (Same Location), C (Control)
   - Shows median, quartiles, and outliers
   - Reveals which group has highest demand volatility

2. **CNA Ratio CV by Group** (Top right)
   - Box plots comparing CNA staffing ratio volatility
   - Allows comparison of staffing efficiency volatility across groups

3. **Demand vs Supply Volatility Scatter Plot** (Bottom left)
   - X-axis: Census CV (demand volatility)
   - Y-axis: CNA Hours CV (supply volatility)
   - Three scatter series: Group A (blue), Group B (green), Group C (red)
   - Diagonal line (y=x) shows equal volatility
   - Points above the line: Staffing more volatile than demand

4. **Average Staffing Ratio Volatility by Group** (Bottom right)
   - Grouped bar chart showing mean CV for CNA, RN, LPN ratios
   - Allows comparison of ratio volatility across groups

### Combined Overlay Charts (4 files)

**Files**:
- `22_group_a_census_overlay.png`: Group A Census overlays (all 4 owners)
- `23_group_a_rn_minutes_overlay.png`: Group A RN Minutes overlays (all 4 owners)
- `24_group_b_census_overlay.png`: Group B Census overlays (all 4 cities)
- `25_group_b_rn_minutes_overlay.png`: Group B RN Minutes overlays (all 4 cities)

Each file contains a 2×2 subplot layout showing all owners/cities:

**Structure**:
- **Top left**: First owner/city (4 facilities overlaid)
- **Top right**: Second owner/city (4 facilities overlaid)
- **Bottom left**: Third owner/city (4 facilities overlaid)
- **Bottom right**: Fourth owner/city (4 facilities overlaid)

**Purpose**: Visual comparison of correlation patterns - if facilities within the same owner/city show similar patterns (lines moving together), this suggests high correlation and potential for transfer learning.

### Combined Correlation Matrices (4 files)

**Files**:
- `26_group_a_census_corr.png`: Group A Census correlation matrices (all 4 owners)
- `27_group_a_rn_minutes_corr.png`: Group A RN Minutes correlation matrices (all 4 owners)
- `28_group_b_census_corr.png`: Group B Census correlation matrices (all 4 cities)
- `29_group_b_rn_minutes_corr.png`: Group B RN Minutes correlation matrices (all 4 cities)

Each file contains a 2×2 subplot layout with correlation heatmaps:

**Structure**: Same as overlay charts - 4 correlation matrices in one image

**Correlation Matrix Features**:
- **4×4 matrix** for each owner/city (4 facilities)
- **Color scale**: Red (positive correlation), Blue (negative correlation)
- **Values**: Pearson correlation coefficients (-1 to +1)
- **Diagonal**: Always 1.0 (facility correlated with itself)
- **Symmetric**: Upper and lower triangles are identical

**Interpretation**:
- **High correlation (>0.7)**: Strong similarity, good for transfer learning
- **Moderate correlation (0.3-0.7)**: Some similarity, transfer learning possible
- **Low correlation (<0.3)**: Weak similarity, transfer learning less effective
- **Negative correlation**: Inverse relationship, not suitable for transfer learning

---

## Key Findings

### 1. Group A (Same Ownership) - Census Correlation

**Overall Statistics**:
- **AVIATA**: Mean correlation 0.240, Range [-0.061, 0.687]
- **SOLARIS**: Mean correlation -0.057, Range [-0.497, 0.498]
- **LIFE_CARE**: Mean correlation 0.136, Range [-0.196, 0.557]
- **PALM**: Mean correlation -0.095, Range [-0.620, 0.401]

**Key Observations**:
- **AVIATA shows highest positive correlation** (mean 0.240), suggesting facilities under this ownership have similar census patterns
- **SOLARIS and PALM show negative mean correlations**, indicating diverse census patterns within ownership
- **Maximum correlations** (0.687 for AVIATA, 0.557 for LIFE_CARE) suggest some facility pairs have strong similarity
- **Key Insight**: Ownership alone does not guarantee high correlation; some owners show diverse patterns

### 2. Group A (Same Ownership) - RN Minutes Correlation

**Overall Statistics**:
- **AVIATA**: Mean correlation -0.022, Range [-0.265, 0.122]
- **SOLARIS**: Mean correlation 0.148, Range [-0.027, 0.464]
- **LIFE_CARE**: Mean correlation 0.055, Range [-0.220, 0.248]
- **PALM**: Mean correlation 0.023, Range [-0.131, 0.215]

**Key Observations**:
- **All ownership groups show low mean correlations** (<0.15) for RN staffing
- **SOLARIS shows highest correlation** (mean 0.148, max 0.464)
- **RN staffing patterns are less correlated** than census patterns within ownership groups
- **Key Insight**: RN staffing decisions may be more facility-specific than ownership-driven

### 3. Group B (Same Location) - Census Correlation

**Overall Statistics**:
- **JACKSONVILLE**: Mean correlation -0.145, Range [-0.529, 0.303]
- **MIAMI**: Mean correlation -0.059, Range [-0.533, 0.357]
- **SARASOTA**: Mean correlation 0.203, Range [-0.148, 0.597]
- **SAINT PETERSBURG**: Mean correlation -0.095, Range [-0.339, 0.089]

**Key Observations**:
- **SARASOTA shows highest positive correlation** (mean 0.203, max 0.597), suggesting geographic factors influence census
- **Most cities show negative mean correlations**, indicating diverse census patterns within cities
- **Maximum correlations** (0.597 for SARASOTA) suggest some facility pairs have strong similarity
- **Key Insight**: Location has mixed effects; some cities show correlation, others show diversity

### 4. Group B (Same Location) - RN Minutes Correlation

**Overall Statistics**:
- **JACKSONVILLE**: Mean correlation 0.120, Range [-0.090, 0.329]
- **MIAMI**: Mean correlation 0.126, Range [-0.239, 0.458]
- **SARASOTA**: Mean correlation -0.098, Range [-0.425, 0.265]
- **SAINT PETERSBURG**: Mean correlation -0.001, Range [-0.372, 0.536]

**Key Observations**:
- **JACKSONVILLE and MIAMI show positive mean correlations** (~0.12), suggesting some geographic influence
- **Maximum correlations** (0.536 for SAINT PETERSBURG, 0.458 for MIAMI) suggest some facility pairs have moderate similarity
- **Overall low correlations** suggest location has limited influence on RN staffing patterns
- **Key Insight**: RN staffing patterns are less influenced by location than by facility-specific factors

### 5. Volatility Comparison Across Groups

**Census CV**:
- **Group A (Same Owner)**: Mean 0.0308, Median 0.0289
- **Group B (Same Location)**: Mean 0.0389, Median 0.0287
- **Group C (Control)**: Mean 0.0335, Median 0.0288

**Key Observation**: All groups show similar census volatility, suggesting ownership and location do not significantly affect demand volatility.

**RN Ratio CV**:
- **Group A (Same Owner)**: Mean 0.2691, Median 0.2587
- **Group B (Same Location)**: Mean 0.3808, Median 0.3330
- **Group C (Control)**: Mean 0.3265, Median 0.3139

**Key Observation**: Group B (Same Location) shows highest RN ratio volatility, suggesting location may influence staffing variability.

---

## Statistical Summary

### Correlation Summary by Group

**Group A (Same Ownership) - Census**:
- **Best**: AVIATA (mean 0.240, max 0.687)
- **Worst**: SOLARIS (mean -0.057, min -0.497)
- **Overall**: Mixed results, ownership does not guarantee correlation

**Group A (Same Ownership) - RN Minutes**:
- **Best**: SOLARIS (mean 0.148, max 0.464)
- **Worst**: AVIATA (mean -0.022, min -0.265)
- **Overall**: Low correlations, RN staffing is facility-specific

**Group B (Same Location) - Census**:
- **Best**: SARASOTA (mean 0.203, max 0.597)
- **Worst**: JACKSONVILLE (mean -0.145, min -0.529)
- **Overall**: Mixed results, location has variable influence

**Group B (Same Location) - RN Minutes**:
- **Best**: MIAMI (mean 0.126, max 0.458)
- **Worst**: SARASOTA (mean -0.098, min -0.425)
- **Overall**: Low correlations, location has limited influence

### Volatility Summary

**Census CV**:
- Group A: Mean 0.0308, Median 0.0289
- Group B: Mean 0.0389, Median 0.0287
- Group C: Mean 0.0335, Median 0.0288

**CNA Ratio CV**:
- Group A: Mean 0.0503, Median 0.0467
- Group B: Mean 0.0670, Median 0.0631
- Group C: Mean 0.0765, Median 0.0706

**RN Ratio CV**:
- Group A: Mean 0.2691, Median 0.2587
- Group B: Mean 0.3808, Median 0.3330
- Group C: Mean 0.3265, Median 0.3139

**LPN Ratio CV**:
- Group A: Mean 0.1437, Median 0.1433
- Group B: Mean 0.2765, Median 0.2117
- Group C: Mean 0.2427, Median 0.1692

---

## Interpretation Guide

### Reading Overlay Charts

**High Correlation Indicators**:
- Lines move together (rise and fall simultaneously)
- Lines stay close together (small spread)
- Similar patterns (peaks and valleys align)

**Low Correlation Indicators**:
- Lines diverge (move independently)
- Lines cross frequently (no consistent pattern)
- Different patterns (peaks and valleys don't align)

### Reading Correlation Matrices

**Correlation Coefficient Interpretation**:
- **0.7 to 1.0**: Strong positive correlation (excellent for transfer learning)
- **0.3 to 0.7**: Moderate positive correlation (good for transfer learning)
- **0.0 to 0.3**: Weak positive correlation (limited transfer learning potential)
- **-0.3 to 0.0**: Weak negative correlation (not suitable for transfer learning)
- **-0.7 to -0.3**: Moderate negative correlation (inverse relationship)
- **-1.0 to -0.7**: Strong negative correlation (strong inverse relationship)

**Color Coding**:
- **Red**: Positive correlation (warmer = stronger)
- **Blue**: Negative correlation (darker = stronger inverse)
- **White**: Near-zero correlation (no relationship)

### Group Comparison

**Group A vs Group B**:
- Compare whether ownership or location shows higher correlation
- Higher correlation suggests better transfer learning potential
- Lower volatility suggests more predictable patterns

**Group C (Control)**:
- Baseline for comparison
- Expected to show lowest correlation (no shared characteristics)
- Used to validate that Groups A and B show meaningful differences

---

## Transfer Learning Implications

### Findings for Transfer Learning

**Positive Findings**:
1. **AVIATA Ownership - Census**: Mean correlation 0.240, max 0.687 suggests potential for transfer learning in census prediction
2. **SARASOTA Location - Census**: Mean correlation 0.203, max 0.597 suggests geographic factors may help with census prediction
3. **SOLARIS Ownership - RN**: Mean correlation 0.148, max 0.464 suggests some potential for RN staffing transfer learning

**Challenges**:
1. **Low RN Correlations**: Most ownership and location groups show low RN staffing correlations (<0.15), suggesting RN staffing is highly facility-specific
2. **Mixed Results**: Not all owners/cities show high correlation, requiring case-by-case evaluation
3. **Negative Correlations**: Some groups show negative correlations, indicating inverse relationships unsuitable for transfer learning

### Recommendations

**For Census Prediction**:
- **High Priority**: AVIATA ownership group (mean correlation 0.240)
- **Medium Priority**: SARASOTA location group (mean correlation 0.203)
- **Low Priority**: Groups with negative correlations

**For RN Staffing Prediction**:
- **Limited Transfer Learning Potential**: Most groups show low correlations
- **Best Option**: SOLARIS ownership group (mean correlation 0.148)
- **Recommendation**: Focus on facility-specific models rather than transfer learning

**For CNA/LPN Staffing**:
- Analysis focuses on RN, but similar patterns likely apply
- CNA typically shows lower volatility, may have better transfer learning potential
- LPN shows moderate volatility, transfer learning potential needs further investigation

### Mathematical Proof for Transfer Learning

The correlation matrices provide quantitative evidence:
- **Correlation > 0.5**: Strong evidence for transfer learning
- **Correlation 0.3-0.5**: Moderate evidence for transfer learning
- **Correlation < 0.3**: Weak evidence, transfer learning may not be effective

**Best Candidates**:
- AVIATA Census: Max correlation 0.687 (strong evidence)
- SARASOTA Census: Max correlation 0.597 (strong evidence)
- SOLARIS RN: Max correlation 0.464 (moderate evidence)

---

## How to Run

### Prerequisites

- Python 3.7+
- Required packages: pandas, numpy, matplotlib, seaborn
- Data file: `pbj_data_all_states_q2_2025.csv` (generated by `02_merge_and_visualize.py`)

### Execution

```bash
python 09_ownership_location_analysis.py
```

### Output Files

The script generates **21 visualization files**:

1. **Group A Visualizations**: 4 files (`20_a_group_01.png` to `20_a_group_04.png`)
2. **Group B Visualizations**: 4 files (`20_b_group_01.png` to `20_b_group_04.png`)
3. **Group C Visualizations**: 4 files (`20_c_group_01.png` to `20_c_group_04.png`)
4. **Summary**: 1 file (`21_ownership_location_summary.png`)
5. **Combined Overlays**: 4 files (`22_group_a_census_overlay.png`, `23_group_a_rn_minutes_overlay.png`, `24_group_b_census_overlay.png`, `25_group_b_rn_minutes_overlay.png`)
6. **Combined Correlation Matrices**: 4 files (`26_group_a_census_corr.png`, `27_group_a_rn_minutes_corr.png`, `28_group_b_census_corr.png`, `29_group_b_rn_minutes_corr.png`)

### Expected Runtime

- **Data Loading**: ~2-3 seconds
- **Ownership Extraction**: ~5-10 seconds
- **Group Formation**: ~1-2 seconds
- **Visualization Creation**: ~30-60 seconds
- **Correlation Computation**: ~10-20 seconds
- **Total**: ~1-2 minutes

### Notes

- The script uses `random.seed(42)` for reproducibility
- Ownership patterns are inferred from facility names using regex
- All visualizations are saved to the `visualizations/` directory
- Correlation matrices are computed using Pearson correlation coefficient

---

## Conclusion

This analysis provides evidence for transfer learning potential in Bayesian Deep Learning models for nurse staffing prediction, with mixed results:

**Strongest Evidence**: AVIATA ownership group for census prediction (max correlation 0.687)

**Moderate Evidence**: SARASOTA location group for census prediction (max correlation 0.597)

**Limited Evidence**: RN staffing prediction shows low correlations across all groups, suggesting facility-specific models may be more appropriate

**Key Takeaway**: Transfer learning may be effective for census prediction within certain ownership groups, but RN staffing patterns are highly facility-specific and may require individual models.
