# Bayesian Deep Learning for Nurse Staffing Prediction

A comprehensive project analyzing CMS Payroll Based Journal (PBJ) daily nurse staffing data using Bayesian Deep Learning to predict CNA, RN, and LPN staffing hours with uncertainty quantification.

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Scripts Description](#scripts-description)
- [Output Files](#output-files)
- [Troubleshooting](#troubleshooting)

---

## Overview

This project:
- Downloads and analyzes 126,217 daily staffing records from 3 states (CT, FL, IN)
- Creates 22 comprehensive visualizations
- Builds a Bayesian Neural Network to predict staffing hours with uncertainty
- Achieves R² scores of 0.80-0.85 for CNA/RN/LPN predictions

---

## Prerequisites

- **Python 3.8+** (tested with Python 3.12)
- **pip** (Python package manager)
- **Git** (for cloning the repository)
- **Internet connection** (for downloading data from CMS API)

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Vhhoang166/BayesianDL-for-Nurse-Staffing-Prediction.git
cd BayesianDL-for-Nurse-Staffing-Prediction
```

### 2. Install Required Packages

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow tensorflow-probability requests
```

Or install from requirements file (if available):
```bash
pip install -r requirements.txt
```

### 3. Verify Installation

```bash
python -c "import pandas, numpy, matplotlib, seaborn, sklearn, tensorflow, tensorflow_probability; print('All packages installed successfully!')"
```

---

## Project Structure

```
BayesianDL-for-Nurse-Staffing-Prediction/
├── README.md                          # This file
├── DL_MODEL_README.md                 # Detailed model documentation
├── PROJECT_SUMMARY.md                 # Project summary and findings
├── .gitignore                         # Git ignore file
│
├── 01_download_data.py                # Step 1: Download data for CT, FL, IN
├── 02_merge_and_visualize.py          # Step 2: Merge CSVs and create all 16 visualizations
├── 03_analyze_statistics.py            # Step 3: Print statistical summary (for report)
├── 04_train_bayesian_model.py          # Step 4: Train Bayesian Deep Learning model
├── 05_create_model_visualizations.py   # Step 5: Create model architecture visualizations
├── 06_advanced_model_analysis.py       # Step 6: Advanced model analysis (requires trained model)
├── 07_census_variation_analysis.py     # Step 7: Analyze MDS census variation by facility
│
├── Data Files (generated)
├── pbj_data_all_states.csv            # Merged dataset
├── pbj_data_connecticut.csv           # CT data
├── pbj_data_florida.csv               # FL data
├── pbj_data_indiana.csv               # IN data
│
└── visualizations/                     # All PNG visualization files
    ├── 01-16_*.png                    # Data exploration visualizations
    └── model_*.png                    # Model visualizations
```

---

## How to Run

### Option 1: Complete Pipeline (Recommended)

Run all scripts in sequence:

#### Step 1: Download Data (Optional - data files already included)

```bash
python 01_download_data.py
```

**What it does**: Downloads data from CMS API for Connecticut, Florida, and Indiana
**Output**: 3 CSV files (`pbj_data_connecticut.csv`, `pbj_data_florida.csv`, `pbj_data_indiana.csv`)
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
- `pbj_data_all_states.csv` (merged dataset)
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

**Why it's useful**: 
- Provides exact numbers for your report (correlations, means, etc.)
- Quick reference without opening data files
- Helps understand data characteristics before modeling
- **Note**: This doesn't create files - it's a utility script for getting statistics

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

---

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

---

## Scripts Description

### 1. `01_download_data.py`
- **Purpose**: Download PBJ data from CMS API
- **Input**: None (downloads from API)
- **Output**: 3 CSV files (one per state)
- **Dependencies**: `requests`, `pandas`

### 2. `02_merge_and_visualize.py`
- **Purpose**: Merge state data and create all visualizations
- **Input**: 3 state CSV files
- **Output**: Merged CSV + 16 visualizations
- **Dependencies**: `pandas`, `matplotlib`, `seaborn`, `numpy`

### 3. `03_analyze_statistics.py`
- **Purpose**: Print statistical summary for report writing
- **Input**: Merged CSV file
- **Output**: Console output with statistics (no files created)
- **Dependencies**: `pandas`, `numpy`
- **Why it's useful**: 
  - Provides exact numbers for your report (correlations, means, std devs)
  - Quick reference for data characteristics
  - Helps understand patterns before modeling
  - **Does NOT create files** - purely a utility script for statistics

### 4. `04_train_bayesian_model.py`
- **Purpose**: Train Bayesian Neural Network model
- **Input**: Merged CSV file
- **Output**: Trained model, predictions CSV, 5 visualizations
- **Dependencies**: `tensorflow`, `tensorflow-probability`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`

### 5. `05_create_model_visualizations.py`
- **Purpose**: Create model concept visualizations
- **Input**: Data file (for feature importance)
- **Output**: 5 model visualization PNG files
- **Dependencies**: `pandas`, `matplotlib`, `seaborn`, `numpy`
- **Note**: Can run without trained model (creates conceptual visualizations)

### 6. `06_advanced_model_analysis.py`
- **Purpose**: Advanced model analysis visualizations
- **Input**: Trained model + data
- **Output**: Additional model analysis PNG files
- **Dependencies**: `tensorflow`, `tensorflow-probability`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
- **Note**: Requires trained model from Step 4

### 7. `07_census_variation_analysis.py`
- **Purpose**: Analyze MDS census variation and uncertainty by facility
- **Input**: Merged CSV file
- **Output**: 1 comprehensive census analysis visualization PNG file
- **Dependencies**: `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Note**: Helps understand demand-side variation and uncertainty

---

## Output Files

### Data Files
- `pbj_data_all_states.csv` - Merged dataset (126,217 rows)
- `pbj_data_connecticut.csv` - CT data (17,381 rows)
- `pbj_data_florida.csv` - FL data (62,517 rows)
- `pbj_data_indiana.csv` - IN data (46,319 rows)

### Model Files (Generated by `04_train_bayesian_model.py`)
- `bayesian_staffing_model/` - Saved TensorFlow model (generated after training)
- `bayesian_predictions.csv` - Test set predictions with uncertainty (generated after training)

**Note**: These files are created when you run `04_train_bayesian_model.py`. They are excluded from git due to size (see `.gitignore`).

### Visualizations (22 total)
- `visualizations/01_distributions_by_state.png` - Distribution histograms
- `visualizations/02_time_series.png` - Time series plots
- `visualizations/03_boxplots_by_state.png` - Box plots
- `visualizations/04_correlation_heatmap.png` - Correlation matrix
- `visualizations/05_day_of_week_patterns.png` - Weekly patterns
- `visualizations/06_census_vs_staffing.png` - Scatter plots
- `visualizations/07_employee_vs_contractor.png` - Staffing source breakdown
- `visualizations/08_violin_plots.png` - Violin plots
- `visualizations/09_monthly_patterns.png` - Monthly trends
- `visualizations/10_staffing_ratios.png` - Hours per patient
- `visualizations/11_weekend_weekday.png` - Weekend comparison
- `visualizations/12_heatmap_day_state.png` - Heatmap
- `visualizations/13_top_facilities.png` - Top facilities
- `visualizations/14_cumulative_staffing.png` - Cumulative trends
- `visualizations/15_staffing_mix.png` - Staffing composition
- `visualizations/16_density_plots.png` - 2D density plots
- `visualizations/17_census_variation_analysis.png` - Census variation and uncertainty analysis (9-panel comprehensive analysis of facility-level demand variation)
- `visualizations/model_feature_importance.png` - Feature importance
- `visualizations/model_io_schema.png` - Input/Output schema
- `visualizations/model_expected_performance.png` - Performance metrics
- `visualizations/model_training_process.png` - Training curves
- `visualizations/model_uncertainty_concept.png` - Uncertainty visualization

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

## Quick Start (Minimal Run)

If you just want to see the results quickly:

```bash
# 1. Install packages
pip install pandas numpy matplotlib seaborn scikit-learn

# 2. Create visualizations (data already included)
python 02_merge_and_visualize.py

# 3. View results
# Open the visualizations/ directory to see all PNG files
```

---

## Expected Runtime

| Script | Approximate Time |
|--------|-----------------|
| `01_download_data.py` | 5-10 minutes |
| `02_merge_and_visualize.py` | 2-3 minutes |
| `03_analyze_statistics.py` | < 1 minute |
| `04_train_bayesian_model.py` | 20-30 minutes |
| `05_create_model_visualizations.py` | 1 minute |
| `06_advanced_model_analysis.py` | 2-3 minutes |
| `07_census_variation_analysis.py` | 1 minute |

**Total**: ~35-50 minutes for complete pipeline

---

## System Requirements

- **RAM**: Minimum 4GB, recommended 8GB+
- **Storage**: ~500MB for data + visualizations
- **CPU**: Any modern CPU (model training is CPU-based)
- **OS**: Windows, macOS, or Linux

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

---

## Contact & Support

For issues or questions:
- Open an issue on GitHub
- Check the documentation files:
  - `DL_MODEL_README.md` - Model details
  - `PROJECT_SUMMARY.md` - Project overview

---

## About `03_analyze_statistics.py`

This script prints statistical summaries to the console (no files created). It's useful for:

- **Report Writing**: Get exact numbers (correlations, means, standard deviations) to copy into reports
- **Quick Reference**: View key statistics without opening CSV files
- **Data Understanding**: See patterns before modeling

**Example output**:
```
Census vs CNA: 0.914 (very strong correlation)
Florida - CNA Mean: 248.51 hours, Std: 108.97
Weekend vs Weekday: 5% lower staffing on weekends
```

---

## Visualization Analysis

### 17. Census Variation Analysis (`17_census_variation_analysis.png`)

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

## Additional Notes

- All visualizations are saved as high-resolution PNG files (300 DPI)
- The model uses Bayesian inference, so predictions include uncertainty
- Data files are large (~24MB merged CSV) - ensure sufficient storage
- Model training can be interrupted and resumed (checkpointing available)

---

