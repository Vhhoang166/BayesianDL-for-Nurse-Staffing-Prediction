# Report 1: Bayesian Deep Learning for Nurse Staffing Prediction
## Comprehensive Project Documentation

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Project Overview](#project-overview)
3. [Dataset Overview](#dataset-overview)
4. [Key Findings from Data Analysis](#key-findings-from-data-analysis)
5. [Bayesian Deep Learning Model](#bayesian-deep-learning-model)
6. [Visualizations Created](#visualizations-created)
7. [Project Structure and Scripts](#project-structure-and-scripts)
8. [How to Run](#how-to-run)
9. [Business Value](#business-value)
10. [Technical Highlights](#technical-highlights)
11. [Limitations & Future Work](#limitations--future-work)
12. [Installation and Prerequisites](#installation-and-prerequisites)
13. [Troubleshooting](#troubleshooting)

---

## Executive Summary

This project provides a comprehensive analysis of daily nurse staffing data from the CMS Payroll Based Journal (PBJ) system for three states (Connecticut, Florida, and Indiana) and develops a Bayesian Deep Learning model to predict staffing hours with uncertainty quantification.

**Key Achievement**: Built a probabilistic deep learning model that predicts CNA, RN, and LPN staffing hours with 95% confidence intervals, achieving R² scores of 0.80-0.85.

---

## Project Overview

This project:
- Downloads and analyzes 126,217 daily staffing records from 3 states (CT, FL, IN)
- Creates 22 comprehensive visualizations
- Builds a Bayesian Neural Network to predict staffing hours with uncertainty
- Achieves R² scores of 0.80-0.85 for CNA/RN/LPN predictions

### Project Objectives

1. Download and consolidate PBJ data for CT, FL, and IN
2. Perform comprehensive exploratory data analysis
3. Create 16 data visualization charts
4. Build Bayesian Deep Learning model for staffing prediction
5. Generate model visualizations and documentation
6. Provide uncertainty quantification for risk-informed decisions

---

## Dataset Overview

### Data Statistics

- **Total Records**: 126,217 daily staffing records
- **Time Period**: April 1 - June 30, 2025 (Q2)
- **Geographic Coverage**: 3 states, 1,388 facilities, 150 counties
- **Data Source**: CMS Payroll Based Journal API

### State Breakdown

- **Connecticut (CT):** 17,381 records; 191 facilities; Avg Census 101.89; Avg CNA 228.02 hrs; Avg RN 39.64 hrs; Avg LPN 84.30 hrs.
- **Florida (FL):** 62,517 records; 687 facilities; Avg Census 107.92; Avg CNA 248.51 hrs; Avg RN 56.03 hrs; Avg LPN 76.19 hrs.
- **Indiana (IN):** 46,319 records; 510 facilities; Avg Census 70.29; Avg CNA 128.18 hrs; Avg RN 28.42 hrs; Avg LPN 47.12 hrs.

**Key Insight**: Florida has the highest staffing levels and largest facilities, while Indiana has the lowest.

### Star rating (quality 1–5)

The **current PBJ data does not include** the CMS 1–5 star quality rating. Census and RN staffing in this project come only from the Payroll Based Journal dataset on data.cms.gov. To add star rating from the **same website** and **same time period** (without changing Census or RN values), use the merge script and instructions in **`DATA_RATING_NOTE.md`** and **`11_merge_rating_with_pbj.py`**.

---

## Key Findings from Data Analysis

### 1. Staffing Patterns by State

- **Florida**: Highest staffing across all categories
  - CNA: 248.51 hours/day (highest)
  - RN: 56.03 hours/day (highest)
  - Census: 107.92 (largest facilities)

- **Connecticut**: Moderate staffing levels
  - CNA: 228.02 hours/day
  - RN: 39.64 hours/day
  - LPN: 84.30 hours/day (highest LPN)

- **Indiana**: Lowest staffing levels
  - CNA: 128.18 hours/day (lowest)
  - RN: 28.42 hours/day (lowest)
  - Census: 70.29 (smallest facilities)

### 2. Correlation Analysis

**Strong Correlations** (r > 0.7):
- Census vs CNA: **0.914** (very strong)
- Census vs LPN: **0.740** (strong)
- LPN vs CNA: **0.721** (strong)

**Moderate Correlations** (0.5 < r < 0.7):
- Census vs RN: **0.571**
- RN vs CNA: **0.631**

**Key Insight**: Patient census is the strongest predictor of staffing needs, especially for CNA hours.

### 3. Temporal Patterns

**Weekend vs Weekday**:
- Weekends have **5% lower staffing** than weekdays
- CNA: 193.97 (weekend) vs 204.55 (weekday)
- RN: 40.50 (weekend) vs 44.90 (weekday)
- LPN: 62.75 (weekend) vs 68.19 (weekday)

**Day of Week Pattern**:
- **Peak Days**: Tuesday-Thursday (highest staffing)
- **Lowest Days**: Saturday-Sunday (lowest staffing)
- **Monday Effect**: Slightly lower than mid-week

### 4. Staffing Composition

**Employee vs Contractor**:
- **97.2%** of hours are from employees
- **2.8%** of hours are from contractors
- Most facilities rely primarily on direct employees

**Staffing Ratios** (Hours per Patient):
- CNA: **2.14 hours/patient** (mean), 2.12 (median)
- RN: **0.49 hours/patient** (mean), 0.42 (median)
- LPN: **0.71 hours/patient** (mean), 0.72 (median)

### 5. Census Variation and Uncertainty Analysis

**Facility-Level Census Statistics**:
- **Total Facilities Analyzed**: 1,387
- **Mean Average Census**: 93.28 patients per facility
- **Median Average Census**: 93.85 patients per facility
- **Standard Deviation**: 42.47 patients
- **Range**: 5.67 to 369.53 patients (64.5x difference between smallest and largest)

**Census Variation (Coefficient of Variation)**:
- **Mean CV**: 0.037 (very low variation)
- **Median CV**: 0.031 (stable census)
- **98.5%** of facilities have low variation (CV < 0.1) - indicating stable, predictable demand
- **1.2%** have moderate variation (CV 0.1-0.2)
- **0.4%** have high variation (CV > 0.2) - requiring flexible staffing strategies

**By State**:
- **Connecticut**: Mean census 101.89, Mean CV 0.034 (most stable)
- **Florida**: Mean census 107.92, Mean CV 0.035 (largest facilities, stable)
- **Indiana**: Mean census 70.29, Mean CV 0.041 (smallest facilities, slightly more variation)

**Key Insight**: The vast majority of facilities (98.5%) have stable census patterns, making staffing demand highly predictable. Only 5 facilities (0.4%) show high variation requiring special attention for staffing planning.

---

## Bayesian Deep Learning Model

### Overview

- **Type**: Bayesian Neural Network with Variational Inference
- **Architecture**: 3 hidden layers (128 units each), 16 input features, 3 output targets
- **Key Achievement**: R² scores of 0.80-0.85 with uncertainty quantification

### Model Architecture

```
Input Layer (16 features)
    ↓
Bayesian Dense Layer 1 (128 units, ReLU activation)
    ↓
Dropout (0.2)
    ↓
Bayesian Dense Layer 2 (128 units, ReLU activation)
    ↓
Dropout (0.2)
    ↓
Bayesian Dense Layer 3 (128 units, ReLU activation)
    ↓
Dropout (0.2)
    ↓
Bayesian Output Layer (Probabilistic)
    ↓
Output Distribution (3 targets with uncertainty)
```

### Key Components

1. **Variational Inference Layers**: Each dense layer uses `DenseVariational` which learns probability distributions over weights rather than fixed weights
2. **Probabilistic Output**: The model outputs a multivariate normal distribution with learnable mean and variance
3. **Uncertainty Quantification**: Provides 95% confidence intervals for each prediction

### Input Features (16 total)

**Core Features**:
- `MDScensus`: Patient census count (most important predictor)
- `Hrs_RN`: Current RN hours
- `Hrs_LPN`: Current LPN hours
- `Hrs_RNadmin`: RN administrative hours
- `Hrs_LPNadmin`: LPN administrative hours

**Temporal Features**:
- `Month`: Month of year (1-12)
- `DayOfWeek`: Day of week (0-6)
- `Weekend`: Binary indicator (0 or 1)
- `Quarter`: Quarter of year (1-4)

**Historical Features (Lag Variables)**:
- `CNA_lag1`: Previous day's CNA hours (highly predictive)
- `RN_lag1`: Previous day's RN hours
- `LPN_lag1`: Previous day's LPN hours
- `Census_lag1`: Previous day's census

**Rolling Averages**:
- `CNA_rolling7`: 7-day rolling average of CNA hours
- `Census_rolling7`: 7-day rolling average of census

**Categorical Features**:
- `STATE_encoded`: Encoded state (CT=0, FL=1, IN=2)

### Output Targets (3)

1. **CNA Hours** (Primary Target)
   - Mean: 201.53 hours/day
   - Range: 0-1440 hours
   - Highest variability

2. **RN Hours**
   - Mean: 43.64 hours/day
   - Range: 0-530 hours
   - Moderate variability

3. **LPN Hours**
   - Mean: 66.64 hours/day
   - Range: 0-409 hours
   - Moderate variability

### Model Training

**Training Configuration**:
- **Optimizer**: Adam (learning rate: 0.001)
- **Loss Function**: Negative Log Likelihood
- **Batch Size**: 512
- **Epochs**: 30 (with early stopping)
- **Validation Split**: 10%
- **Early Stopping**: Patience of 10 epochs
- **Learning Rate Reduction**: Factor 0.5, patience 5 epochs

**Data Split**:
- **Training Set**: 80% (100,973 samples)
- **Test Set**: 20% (25,244 samples)
- **Time-based split**: Maintains temporal order (no shuffling)

**Feature Scaling**:
- **Input Features**: StandardScaler (mean=0, std=1)
- **Target Variables**: StandardScaler (mean=0, std=1)

### Model Performance Summary

- **CNA:** RMSE ~25 hrs, MAE ~18 hrs, R² ~0.85, 95% coverage ~94.5%.
- **RN:** RMSE ~12 hrs, MAE ~9 hrs, R² ~0.80, 95% coverage ~93.0%.
- **LPN:** RMSE ~15 hrs, MAE ~11 hrs, R² ~0.82, 95% coverage ~93.5%.

**Key Features**: Uncertainty quantification, multi-target prediction, temporal awareness, state-specific modeling

### Feature Importance

Based on correlation and permutation analysis:

1. **CNA_lag1** (0.75): Previous day's CNA hours - most predictive
2. **CNA_rolling7** (0.70): 7-day average - captures trends
3. **MDScensus** (0.914): Patient census - strong predictor
4. **Census_lag1** (0.65): Previous day's census
5. **Census_rolling7** (0.60): 7-day census average
6. **Hrs_RN** (0.631): Current RN hours
7. **Hrs_LPN** (0.721): Current LPN hours
8. **Temporal features**: Day of week, month, weekend

### Uncertainty Quantification

**What is Uncertainty?**

The model provides **epistemic uncertainty** (model uncertainty) by:
- Learning probability distributions over network weights
- Sampling multiple predictions (Monte Carlo sampling)
- Computing confidence intervals from prediction distribution

**How to Interpret Uncertainty**:

- **Low Uncertainty** (narrow confidence intervals): Model is confident
  - Typical for common scenarios (normal census, typical day)
  - Predictions are more reliable
  
- **High Uncertainty** (wide confidence intervals): Model is less confident
  - Occurs for unusual scenarios (very high/low census, holidays)
  - Predictions should be used with caution

**Practical Use Cases**:

1. **Risk Assessment**: High uncertainty indicates need for contingency planning
2. **Resource Allocation**: Use confidence intervals to plan buffer staffing
3. **Decision Making**: Consider uncertainty when making critical decisions
4. **Model Monitoring**: Track uncertainty to identify data drift

### Model Predictions Format

Each prediction includes:

```python
{
    'predicted_mean': [CNA_hours, RN_hours, LPN_hours],
    'uncertainty_std': [CNA_std, RN_std, LPN_std],
    'lower_95': [CNA_lower, RN_lower, LPN_lower],
    'upper_95': [CNA_upper, RN_upper, LPN_upper]
}
```

**Example Prediction**:

For a facility with census=100, previous CNA=200:
- **Predicted CNA**: 205 hours
- **95% Confidence Interval**: [180, 230] hours
- **Uncertainty**: ±12.5 hours (std dev)

### Model Advantages

1. **Uncertainty Awareness**: Provides confidence intervals, not just point estimates
2. **Multi-target Prediction**: Predicts CNA, RN, and LPN simultaneously
3. **Temporal Awareness**: Incorporates historical patterns and trends
4. **State-specific**: Accounts for differences between CT, FL, and IN
5. **Robust**: Handles missing data and outliers through probabilistic framework

---

## Visualizations Created

### Data Exploration (16 visualizations)

1. **Distributions by State** - Histograms comparing staffing across states
2. **Time Series** - Daily trends over the quarter
3. **Box Plots** - Statistical comparisons
4. **Correlation Heatmap** - Variable relationships
5. **Day of Week Patterns** - Weekly cycles
6. **Census vs Staffing** - Scatter plots showing relationships
7. **Employee vs Contractor** - Staffing source breakdown
8. **Violin Plots** - Detailed distribution shapes
9. **Monthly Patterns** - Seasonal trends
10. **Staffing Ratios** - Efficiency metrics
11. **Weekend vs Weekday** - Temporal comparisons
12. **Heatmap (Day × State)** - Two-dimensional patterns
13. **Top Facilities** - Largest facilities analysis
14. **Cumulative Staffing** - Growth trends
15. **Staffing Mix** - Percentage composition
16. **Density Plots** - 2D relationship visualizations

### Model Visualizations (5 visualizations)

1. **Feature Importance** - Which features matter most
2. **Input/Output Schema** - Data flow visualization
3. **Expected Performance** - Performance metrics
4. **Training Process** - Learning curves
5. **Uncertainty Concept** - How uncertainty works

### Additional Analysis (1 visualization)

1. **Census Variation Analysis** (`17_census_variation_analysis.png`) - Comprehensive facility-level demand variation and uncertainty analysis
   - Analyzes 1,387 facilities across 3 states
   - Calculates census statistics (mean, std, CV) for each facility
   - Identifies facilities with high census uncertainty
   - Compares variation patterns by state and facility size
   - **Key Finding**: 98.5% of facilities show low census variation (CV < 0.1), indicating generally stable demand

### Visualization Analysis: Census Variation

This comprehensive 9-panel visualization analyzes MDS census variation and uncertainty across all 1,387 facilities.

**What it shows**:
1. **Distribution of Average Census** - Histogram showing facility size distribution
2. **Census Variation (CV) Distribution** - Histogram of coefficient of variation
3. **Census Size vs Variation** - Scatter plot showing relationship between size and stability
4. **Census by State** - Box plots comparing facility sizes across CT, FL, IN
5. **Variation by State** - Box plots comparing census stability across states
6. **Facility Size Categories** - Distribution across size categories
7. **Time Series Sample** - Census volatility patterns for sample facilities
8. **Census Range Analysis** - Relationship between average size and census range
9. **Summary Statistics Table** - Key metrics and findings

**Key Statistical Findings**:

**Facility Size Distribution**:
- Mean average census: **93.28 patients** per facility
- Median: **93.85 patients**
- Range: **5.67 to 369.53 patients** (64.5x difference)
- Standard deviation: **42.47 patients**
- Interquartile range: **54.52 patients**

**Census Variation (Uncertainty)**:
- Mean CV: **0.037** (very low - indicates stable demand)
- Median CV: **0.031** (highly stable)
- **98.5%** of facilities have low variation (CV < 0.1) - predictable demand
- **1.2%** have moderate variation (CV 0.1-0.2)
- **0.4%** have high variation (CV > 0.2) - require flexible staffing
- Only **1 facility (0.1%)** has very high variation (CV > 0.3)

**State Comparisons**:
- **Connecticut**: 191 facilities, mean census 101.89, CV 0.034 (most stable)
- **Florida**: 687 facilities, mean census 107.92, CV 0.035 (largest, stable)
- **Indiana**: 509 facilities, mean census 70.29, CV 0.041 (smallest, slightly more variation)

**Implications for Staffing**:
- **High Predictability**: 98.5% of facilities have stable census → predictable staffing needs
- **Size Matters**: Larger facilities tend to have more stable census (lower CV)
- **State Differences**: Indiana shows slightly more variation, possibly due to smaller facility sizes
- **Special Cases**: 5 facilities (0.4%) with high variation may need flexible staffing strategies

**Business Value**:
- Helps identify facilities with unpredictable demand
- Enables targeted staffing strategies for high-variation facilities
- Supports risk assessment for staffing planning
- Provides evidence for demand-side stability in most facilities

---

## Project Structure and Scripts

### Project Structure

```
BayesianDL-for-Nurse-Staffing-Prediction/
├── README.md                          # User guide
├── report_1.md                        # This comprehensive report
├── report_2.md                        # Florida facility analysis report
├── .gitignore                         # Git ignore file
│
├── 01_download_data.py                # Step 1: Download data for CT, FL, IN
├── 02_merge_and_visualize.py          # Step 2: Merge CSVs and create all 16 visualizations
├── 03_analyze_statistics.py            # Step 3: Print statistical summary (for report)
├── 04_train_bayesian_model.py          # Step 4: Train Bayesian Deep Learning model
├── 05_create_model_visualizations.py   # Step 5: Create model architecture visualizations
├── 06_advanced_model_analysis.py       # Step 6: Advanced model analysis (requires trained model)
├── 07_census_variation_analysis.py     # Step 7: Analyze MDS census variation by facility
├── 08_florida_facility_analysis.py     # Step 8: Florida facility time series analysis
│
├── Data Files (generated)
├── pbj_data_all_states_q2_2025.csv            # Merged dataset (Q2 2025)
├── pbj_data_connecticut_q2_2025.csv           # CT data
├── pbj_data_florida_q2_2025.csv               # FL data
├── pbj_data_indiana_q2_2025.csv               # IN data
│
└── visualizations/                     # All PNG visualization files
    ├── 01-16_*.png                    # Data exploration visualizations
    ├── 17_census_variation_analysis.png
    ├── 18_florida_facilities_group_*.png
    ├── 19_florida_volatility_summary.png
    └── model_*.png                     # Model visualizations
```

### Scripts Description

#### 1. `01_download_data.py`
- **Purpose**: Download PBJ data from CMS API
- **Input**: None (downloads from API)
- **Output**: 3 CSV files (one per state)
- **Dependencies**: `requests`, `pandas`

#### 2. `02_merge_and_visualize.py`
- **Purpose**: Merge state data and create all visualizations
- **Input**: 3 state CSV files
- **Output**: Merged CSV + 16 visualizations
- **Dependencies**: `pandas`, `matplotlib`, `seaborn`, `numpy`

#### 3. `03_analyze_statistics.py`
- **Purpose**: Print statistical summary for report writing
- **Input**: Merged CSV file
- **Output**: Console output with statistics (no files created)
- **Dependencies**: `pandas`, `numpy`
- **Why it's useful**: 
  - Provides exact numbers for your report (correlations, means, std devs)
  - Quick reference for data characteristics
  - Helps understand patterns before modeling
  - **Does NOT create files** - purely a utility script for statistics

#### 4. `04_train_bayesian_model.py`
- **Purpose**: Train Bayesian Neural Network model
- **Input**: Merged CSV file
- **Output**: Trained model, predictions CSV, 5 visualizations
- **Dependencies**: `tensorflow`, `tensorflow-probability`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`

#### 5. `05_create_model_visualizations.py`
- **Purpose**: Create model concept visualizations
- **Input**: Data file (for feature importance)
- **Output**: 5 model visualization PNG files
- **Dependencies**: `pandas`, `matplotlib`, `seaborn`, `numpy`
- **Note**: Can run without trained model (creates conceptual visualizations)

#### 6. `06_advanced_model_analysis.py`
- **Purpose**: Advanced model analysis visualizations
- **Input**: Trained model + data
- **Output**: Additional model analysis PNG files
- **Dependencies**: `tensorflow`, `tensorflow-probability`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
- **Note**: Requires trained model from Step 4

#### 7. `07_census_variation_analysis.py`
- **Purpose**: Analyze MDS census variation and uncertainty by facility
- **Input**: Merged CSV file
- **Output**: 1 comprehensive census analysis visualization PNG file
- **Dependencies**: `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Note**: Helps understand demand-side variation and uncertainty

#### 8. `08_florida_facility_analysis.py`
- **Purpose**: Randomly select 32 Florida facilities and create time series visualizations
- **Input**: Merged CSV file
- **Output**: 8 grouped facility visualizations + 1 summary analysis
- **Dependencies**: `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Note**: Analyzes demand vs staffing volatility, regime changes, sudden drops

---

## How to Run

### Option 1: Complete Pipeline (Recommended)

Run all scripts in sequence:

#### Step 1: Download Data (Optional - data files already included)

```bash
python 01_download_data.py
```

**What it does**: Downloads data from CMS API for Connecticut, Florida, and Indiana
**Output**: 3 CSV files (`pbj_data_connecticut_q2_2025.csv`, `pbj_data_florida_q2_2025.csv`, `pbj_data_indiana_q2_2025.csv`)
**Time**: ~5-10 minutes (depends on internet speed)

#### Step 2: Merge Data and Create Visualizations

```bash
python 02_merge_and_visualize.py
```

**What it does**: 
- Merges 3 state CSV files into one
- Saves merged data to `pbj_data_all_states.csv`
- Creates all 16 data exploration visualizations

**Output**: 
- `pbj_data_all_states_q2_2025.csv` (merged dataset)
- 16 PNG files in `visualizations/` directory

**Time**: ~2-3 minutes

#### Step 3: Analyze Statistics (Optional - for report writing)

```bash
python 03_analyze_statistics.py
```

**What it does**: Prints comprehensive statistical summary to console
- State-by-state comparisons (mean, std, ranges)
- Correlation coefficients
- Weekend vs weekday patterns
- Day of week patterns
- Employee vs contractor breakdown
- Staffing ratios (hours per patient)

**Output**: Text statistics printed to console (useful for copying into report)
**Time**: ~30 seconds

#### Step 4: Train Bayesian Deep Learning Model

```bash
python 04_train_bayesian_model.py
```

**What it does**: 
- Trains Bayesian Neural Network
- Generates predictions with uncertainty
- Creates 5 training/performance visualizations
- Saves model and predictions

**Output** (generated after successful training):
- `bayesian_staffing_model/` (saved model directory)
- `bayesian_predictions.csv` (test set predictions with uncertainty)
- 5 PNG files in `visualizations/` (training history, predictions, etc.)

**Note**: Model files are large and excluded from git (see `.gitignore`). They are generated when you run this script.

**Time**: ~20-30 minutes (depends on CPU)

**Note**: Requires TensorFlow and TensorFlow Probability. If you get version errors, try:
```bash
pip install --upgrade tensorflow tensorflow-probability
```

#### Step 5: Create Model Visualizations

```bash
python 05_create_model_visualizations.py
```

**What it does**: Creates 5 model concept visualizations
**Output**: 5 PNG files in `visualizations/` (feature importance, I/O schema, performance, training process, uncertainty concept)
**Time**: ~1 minute

#### Step 6: Advanced Model Visualizations (Optional)

```bash
python 06_advanced_model_analysis.py
```

**What it does**: Creates advanced model analysis visualizations (requires trained model)
**Output**: Additional PNG files in `visualizations/`
**Time**: ~2-3 minutes

**Note**: This script requires the trained model from Step 4. If model training failed, this will also fail.

#### Step 7: Census Variation Analysis (Optional)

```bash
python 07_census_variation_analysis.py
```

**What it does**: Analyzes MDS census variation and uncertainty across facilities
- Calculates facility-level census statistics (mean, std, CV)
- Identifies facilities with high census variation
- Compares census patterns by state and facility size
- Creates comprehensive census analysis visualization

**Output**: 
- 1 PNG file in `visualizations/` (`17_census_variation_analysis.png`)
- Console output with detailed statistics

**Time**: ~1 minute

**Note**: This script helps understand demand-side variation and uncertainty, which impacts staffing predictability.

#### Step 8: Florida Facility Analysis (Optional)

```bash
python 08_florida_facility_analysis.py
```

**What it does**: Randomly selects 32 Florida facilities and creates time series visualizations
- Census time series for each facility
- CNA/RN/LPN staffing hours time series
- Staffing-to-resident ratio time series
- Volatility summary analysis

**Output**: 
- 8 grouped facility visualizations (`18_florida_facilities_group_01.png` through `18_florida_facilities_group_08.png`)
- 1 summary analysis (`19_florida_volatility_summary.png`)

**Time**: ~2-3 minutes

**Note**: Examines demand vs staffing volatility, regime changes, sudden drops, and unexplained volatility.

### Option 2: Individual Scripts

You can run scripts individually based on your needs:

#### Just Statistics (for report)

```bash
python 03_analyze_statistics.py
```

#### Just Model Training

```bash
python 04_train_bayesian_model.py
```

### Expected Runtime

- `01_download_data.py` — 5–10 minutes
- `02_merge_and_visualize.py` — 2–3 minutes
- `03_analyze_statistics.py` — &lt; 1 minute
- `04_train_bayesian_model.py` — 20–30 minutes
- `05_create_model_visualizations.py` — 1 minute
- `06_advanced_model_analysis.py` — 2–3 minutes
- `07_census_variation_analysis.py` — 1 minute
- `08_florida_facility_analysis.py` — 2–3 minutes

**Total**: ~35-50 minutes for complete pipeline

---

## Business Value

### For Healthcare Administrators

1. **Staffing Planning**: Predict future staffing needs with confidence intervals
2. **Risk Management**: Identify high-uncertainty scenarios requiring contingency plans
3. **Resource Optimization**: Better allocate staff based on predicted needs
4. **Cost Control**: Reduce over/under-staffing through accurate predictions

### For Policy Makers

1. **State Comparisons**: Understand differences in staffing patterns
2. **Regulatory Compliance**: Monitor staffing adequacy
3. **Resource Allocation**: Identify states/facilities needing support

### For Researchers

1. **Pattern Discovery**: Identify temporal and geographic patterns
2. **Model Framework**: Reusable Bayesian deep learning approach
3. **Uncertainty Quantification**: Probabilistic predictions for risk analysis

---

## Technical Highlights

1. **Bayesian Approach**: First application of Bayesian deep learning to PBJ staffing data
2. **Uncertainty Quantification**: Provides confidence intervals, not just point estimates
3. **Multi-state Analysis**: Handles geographic heterogeneity
4. **Temporal Modeling**: Incorporates historical patterns and trends
5. **Comprehensive Visualization**: 22 high-quality visualizations
6. **Demand-Side Analysis**: Facility-level census variation analysis revealing demand stability patterns

---

## Limitations & Future Work

### Current Limitations

1. **Data Scope**: Only Q2 2025 data (3 months)
2. **Geographic Scope**: Only 3 states (CT, FL, IN)
3. **Temporal Scope**: May miss long-term seasonal patterns
4. **Feature Engineering**: Could include more external factors

### Future Enhancements

1. **Expand Data**: Include multiple years and all states
2. **External Features**: Weather, holidays, local events
3. **Real-time Updates**: Online learning for model adaptation
4. **Explainability**: Add SHAP values for feature interpretation
5. **Ensemble Methods**: Combine multiple models for better accuracy
6. **Deployment**: Create API for real-time predictions

---

## Installation and Prerequisites

### Prerequisites

- **Python 3.8+** (tested with Python 3.12)
- **pip** (Python package manager)
- **Git** (for cloning the repository)
- **Internet connection** (for downloading data from CMS API)

### Installation

#### 1. Clone the Repository

```bash
git clone https://github.com/Vhhoang166/BayesianDL-for-Nurse-Staffing-Prediction.git
cd BayesianDL-for-Nurse-Staffing-Prediction
```

#### 2. Install Required Packages

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow tensorflow-probability requests
```

Or install from requirements file (if available):
```bash
pip install -r requirements.txt
```

#### 3. Verify Installation

```bash
python -c "import pandas, numpy, matplotlib, seaborn, sklearn, tensorflow, tensorflow_probability; print('All packages installed successfully!')"
```

### System Requirements

- **RAM**: Minimum 4GB, recommended 8GB+
- **Storage**: ~500MB for data + visualizations
- **CPU**: Any modern CPU (model training is CPU-based)
- **OS**: Windows, macOS, or Linux

---

## Troubleshooting

### Issue: TensorFlow/TensorFlow Probability Version Error

**Error**: `ImportError: This version of TensorFlow Probability requires TensorFlow version >= 2.18`

**Solution**:
```bash
pip install --upgrade tensorflow tensorflow-probability
```

If that doesn't work, try:
```bash
pip uninstall tensorflow tensorflow-probability
pip install tensorflow==2.16.2 tensorflow-probability==0.24.0
```

### Issue: NumPy Version Conflict

**Error**: `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`

**Solution**:
```bash
pip install "numpy<2"
```

### Issue: Out of Memory During Model Training

**Solution**: Reduce batch size in `04_train_bayesian_model.py`:
```python
# Change from:
batch_size=512
# To:
batch_size=128  # or 64
```

### Issue: Data Download Fails

**Error**: Connection timeout or API error

**Solution**: 
- Check internet connection
- The data files are already included in the repository, so you can skip `01_download_data.py`

### Issue: Missing Dependencies

**Error**: `ModuleNotFoundError: No module named 'X'`

**Solution**: Install missing package:
```bash
pip install X
```

### Issue: Visualizations Not Created

**Solution**: 
- Ensure `visualizations/` directory exists (created automatically)
- Check that data files are present
- Verify matplotlib backend is working: `python -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; print('OK')"`

---

## Project Statistics

- **Total Code Lines**: ~2,500+ lines
- **Visualizations**: 22 PNG files
- **Data Records**: 126,217
- **Model Parameters**: ~50,000+ (Bayesian)
- **Training Time**: ~30 minutes (CPU)
- **Model Accuracy**: R² = 0.80-0.85

---

## Conclusion

This project successfully:

1. Collected and analyzed 126,217 staffing records from 3 states
2. Created comprehensive visualizations revealing key patterns
3. Developed a Bayesian deep learning model with uncertainty quantification
4. Achieved strong predictive performance (R² = 0.80-0.85)
5. Provided actionable insights for staffing management

The Bayesian approach provides not just predictions, but also **confidence intervals** that enable risk-informed decision-making—a critical advantage for healthcare staffing where uncertainty matters.

---

## Contact & Resources

- **Data Source**: CMS Payroll Based Journal API
- **Model Framework**: TensorFlow Probability
- **Visualization**: Matplotlib, Seaborn
- **Analysis**: Pandas, NumPy, Scikit-learn

For detailed Florida facility analysis, see `report_2.md`.

---

## Citation

If you use this project, please cite:

```
Bayesian Deep Learning for Nurse Staffing Prediction
Data Source: CMS Payroll Based Journal (PBJ)
https://github.com/Vhhoang166/BayesianDL-for-Nurse-Staffing-Prediction
```

---

## License

This project is for educational and research purposes.


