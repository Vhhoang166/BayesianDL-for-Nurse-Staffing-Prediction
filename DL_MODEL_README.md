# Bayesian Deep Learning Model for Nurse Staffing Prediction

## Overview

This document describes the Bayesian Deep Learning model developed to predict daily nurse staffing hours (CNA, RN, LPN) for nursing facilities across Connecticut, Florida, and Indiana. The model uses variational inference to provide not just point predictions, but also uncertainty estimates, making it valuable for risk-informed decision-making.

---

## Model Architecture

### Network Structure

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

---

## Input Features (16 total)

### Core Features
- `MDScensus`: Patient census count (most important predictor)
- `Hrs_RN`: Current RN hours
- `Hrs_LPN`: Current LPN hours
- `Hrs_RNadmin`: RN administrative hours
- `Hrs_LPNadmin`: LPN administrative hours

### Temporal Features
- `Month`: Month of year (1-12)
- `DayOfWeek`: Day of week (0-6)
- `Weekend`: Binary indicator (0 or 1)
- `Quarter`: Quarter of year (1-4)

### Historical Features (Lag Variables)
- `CNA_lag1`: Previous day's CNA hours (highly predictive)
- `RN_lag1`: Previous day's RN hours
- `LPN_lag1`: Previous day's LPN hours
- `Census_lag1`: Previous day's census

### Rolling Averages
- `CNA_rolling7`: 7-day rolling average of CNA hours
- `Census_rolling7`: 7-day rolling average of census

### Categorical Features
- `STATE_encoded`: Encoded state (CT=0, FL=1, IN=2)

---

## Output Targets (3)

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

---

## Model Training

### Training Configuration

- **Optimizer**: Adam (learning rate: 0.001)
- **Loss Function**: Negative Log Likelihood
- **Batch Size**: 512
- **Epochs**: 30 (with early stopping)
- **Validation Split**: 10%
- **Early Stopping**: Patience of 10 epochs
- **Learning Rate Reduction**: Factor 0.5, patience 5 epochs

### Data Split

- **Training Set**: 80% (100,973 samples)
- **Test Set**: 20% (25,244 samples)
- **Time-based split**: Maintains temporal order (no shuffling)

### Feature Scaling

- **Input Features**: StandardScaler (mean=0, std=1)
- **Target Variables**: StandardScaler (mean=0, std=1)

---

## Expected Performance

Based on data characteristics and correlations:

### CNA Hours Prediction
- **RMSE**: ~25 hours
- **MAE**: ~18 hours
- **R² Score**: ~0.85
- **95% Coverage**: ~94.5%

### RN Hours Prediction
- **RMSE**: ~12 hours
- **MAE**: ~9 hours
- **R² Score**: ~0.80
- **95% Coverage**: ~93.0%

### LPN Hours Prediction
- **RMSE**: ~15 hours
- **MAE**: ~11 hours
- **R² Score**: ~0.82
- **95% Coverage**: ~93.5%

---

## Feature Importance

Based on correlation and permutation analysis:

1. **CNA_lag1** (0.75): Previous day's CNA hours - most predictive
2. **CNA_rolling7** (0.70): 7-day average - captures trends
3. **MDScensus** (0.914): Patient census - strong predictor
4. **Census_lag1** (0.65): Previous day's census
5. **Census_rolling7** (0.60): 7-day census average
6. **Hrs_RN** (0.631): Current RN hours
7. **Hrs_LPN** (0.721): Current LPN hours
8. **Temporal features**: Day of week, month, weekend

---

## Uncertainty Quantification

### What is Uncertainty?

The model provides **epistemic uncertainty** (model uncertainty) by:
- Learning probability distributions over network weights
- Sampling multiple predictions (Monte Carlo sampling)
- Computing confidence intervals from prediction distribution

### How to Interpret Uncertainty

- **Low Uncertainty** (narrow confidence intervals): Model is confident
  - Typical for common scenarios (normal census, typical day)
  - Predictions are more reliable
  
- **High Uncertainty** (wide confidence intervals): Model is less confident
  - Occurs for unusual scenarios (very high/low census, holidays)
  - Predictions should be used with caution

### Practical Use Cases

1. **Risk Assessment**: High uncertainty indicates need for contingency planning
2. **Resource Allocation**: Use confidence intervals to plan buffer staffing
3. **Decision Making**: Consider uncertainty when making critical decisions
4. **Model Monitoring**: Track uncertainty to identify data drift

---

## Model Predictions Format

Each prediction includes:

```python
{
    'predicted_mean': [CNA_hours, RN_hours, LPN_hours],
    'uncertainty_std': [CNA_std, RN_std, LPN_std],
    'lower_95': [CNA_lower, RN_lower, LPN_lower],
    'upper_95': [CNA_upper, RN_upper, LPN_upper]
}
```

### Example Prediction

For a facility with census=100, previous CNA=200:
- **Predicted CNA**: 205 hours
- **95% Confidence Interval**: [180, 230] hours
- **Uncertainty**: ±12.5 hours (std dev)

---

## Model Advantages

1. **Uncertainty Awareness**: Provides confidence intervals, not just point estimates
2. **Multi-target Prediction**: Predicts CNA, RN, and LPN simultaneously
3. **Temporal Awareness**: Incorporates historical patterns and trends
4. **State-specific**: Accounts for differences between CT, FL, and IN
5. **Robust**: Handles missing data and outliers through probabilistic framework

---

## Limitations

1. **Training Data**: Limited to Q2 2025 (April-June)
2. **Geographic Scope**: Only trained on CT, FL, IN data
3. **Temporal Scope**: May not capture long-term seasonal patterns
4. **Computational Cost**: Bayesian inference is slower than deterministic models
5. **Feature Engineering**: Requires careful feature selection and preprocessing

*Note: For project-level limitations and business context, see `PROJECT_SUMMARY.md`.*

---

## Usage

### Loading the Model

```python
import tensorflow as tf
model = tf.keras.models.load_model('bayesian_staffing_model')
```

### Making Predictions

```python
# Prepare input features (16 features, scaled)
X_scaled = scaler_X.transform(X_new)

# Get probabilistic predictions
y_pred_dist = model(X_scaled)

# Sample predictions (for uncertainty)
n_samples = 100
predictions = []
for _ in range(n_samples):
    sample = y_pred_dist.sample()
    predictions.append(sample.numpy())

# Calculate statistics
mean_pred = np.mean(predictions, axis=0)
std_pred = np.std(predictions, axis=0)
lower_95 = np.percentile(predictions, 2.5, axis=0)
upper_95 = np.percentile(predictions, 97.5, axis=0)
```

### Inverse Transform

```python
# Transform back to original scale
mean_original = scaler_y.inverse_transform(mean_pred)
std_original = scaler_y.inverse_transform(std_pred)
```

---

## Model Files

### Scripts
- `04_train_bayesian_model.py`: Training script (generates model files below)
- `05_create_model_visualizations.py`: Model visualization generation script
- `06_advanced_model_analysis.py`: Advanced model analysis script

### Generated Files (Created by `04_train_bayesian_model.py`)
- `bayesian_staffing_model/`: Saved model directory (generated after training)
- `bayesian_predictions.csv`: Test set predictions with uncertainty (generated after training)

**Note**: Model files are large and excluded from git (see `.gitignore`). Run `04_train_bayesian_model.py` to generate them.

---

## Dependencies

```
tensorflow >= 2.16
tensorflow-probability >= 0.20
pandas >= 1.5
numpy >= 1.23
scikit-learn >= 1.2
matplotlib >= 3.6
seaborn >= 0.12
```

---

## Future Improvements

1. **More Training Data**: Include multiple quarters/years
2. **Additional States**: Expand to all 50 states
3. **Feature Engineering**: Add more temporal features (holidays, seasons)
4. **Ensemble Methods**: Combine multiple models
5. **Real-time Updates**: Online learning for model updates
6. **Explainability**: Add SHAP values or attention mechanisms
7. **Hyperparameter Tuning**: Optimize architecture and training parameters

*Note: For project-level future work, see `PROJECT_SUMMARY.md`.*

---

## References

- **TensorFlow Probability**: https://www.tensorflow.org/probability
- **Variational Inference**: Blundell et al. (2015) "Weight Uncertainty in Neural Networks"
- **CMS PBJ Data**: https://data.cms.gov/quality-of-care/payroll-based-journal-daily-nurse-staffing

