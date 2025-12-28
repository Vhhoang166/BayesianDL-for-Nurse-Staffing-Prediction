import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
import tensorflow_probability as tfp
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

tfd = tfp.distributions
tfpl = tfp.layers

print("="*80)
print("CREATING MODEL VISUALIZATIONS")
print("="*80)

# Load data and model
print("\n1. Loading data and model...")
df = pd.read_csv('pbj_data_all_states.csv')
df['WorkDate'] = pd.to_datetime(df['WorkDate'], format='%Y%m%d')
df['Year'] = df['WorkDate'].dt.year
df['Month'] = df['WorkDate'].dt.month
df['DayOfWeek'] = df['WorkDate'].dt.dayofweek
df['Weekend'] = (df['DayOfWeek'] >= 5).astype(int)
df['Quarter'] = df['WorkDate'].dt.quarter

# Create features (same as training)
df = df.sort_values(['PROVNUM', 'WorkDate'])
df['CNA_lag1'] = df.groupby('PROVNUM')['Hrs_CNA'].shift(1)
df['RN_lag1'] = df.groupby('PROVNUM')['Hrs_RN'].shift(1)
df['LPN_lag1'] = df.groupby('PROVNUM')['Hrs_LPN'].shift(1)
df['Census_lag1'] = df.groupby('PROVNUM')['MDScensus'].shift(1)
df['CNA_rolling7'] = df.groupby('PROVNUM')['Hrs_CNA'].transform(lambda x: x.rolling(7, min_periods=1).mean())
df['Census_rolling7'] = df.groupby('PROVNUM')['MDScensus'].transform(lambda x: x.rolling(7, min_periods=1).mean())

df['CNA_lag1'].fillna(df['CNA_lag1'].median(), inplace=True)
df['RN_lag1'].fillna(df['RN_lag1'].median(), inplace=True)
df['LPN_lag1'].fillna(df['LPN_lag1'].median(), inplace=True)
df['Census_lag1'].fillna(df['Census_lag1'].median(), inplace=True)

le_state = LabelEncoder()
df['STATE_encoded'] = le_state.fit_transform(df['STATE'])

feature_columns = [
    'MDScensus', 'Hrs_RN', 'Hrs_LPN', 'Month', 'DayOfWeek', 'Weekend',
    'Quarter', 'STATE_encoded', 'CNA_lag1', 'RN_lag1', 'LPN_lag1',
    'Census_lag1', 'CNA_rolling7', 'Census_rolling7', 'Hrs_RNadmin', 'Hrs_LPNadmin'
]

target_columns = ['Hrs_CNA', 'Hrs_RN', 'Hrs_LPN']
df_clean = df[feature_columns + target_columns].dropna()

X = df_clean[feature_columns].values
y = df_clean[target_columns].values

# Load scalers and model
try:
    model = tf.keras.models.load_model('bayesian_staffing_model')
    print("   Model loaded successfully")
except:
    print("   Warning: Model not found. Please train the model first.")
    exit(1)

# Load predictions if available
try:
    predictions_df = pd.read_csv('bayesian_predictions.csv')
    print("   Predictions loaded from file")
    has_predictions = True
except:
    print("   Generating new predictions...")
    has_predictions = False

# Create scalers (same as training)
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# Split for visualization
from sklearn.model_selection import train_test_split
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
X_test_scaled = scaler_X.transform(X_test)
y_test_scaled = scaler_y.transform(y_test)

if not has_predictions:
    # Generate predictions
    n_samples = 100
    y_pred_samples = []
    for _ in range(n_samples):
        y_pred_dist = model(X_test_scaled)
        y_pred_samples.append(y_pred_dist.sample().numpy())
    
    y_pred_samples = np.array(y_pred_samples)
    y_pred_mean = np.mean(y_pred_samples, axis=0)
    y_pred_std = np.std(y_pred_samples, axis=0)
    y_pred_lower = np.percentile(y_pred_samples, 2.5, axis=0)
    y_pred_upper = np.percentile(y_pred_samples, 97.5, axis=0)
    
    y_pred_mean_original = scaler_y.inverse_transform(y_pred_mean)
    y_pred_std_original = scaler_y.inverse_transform(y_pred_std)
    y_test_original = scaler_y.inverse_transform(y_test_scaled)
else:
    y_test_original = predictions_df[['Actual_CNA', 'Actual_RN', 'Actual_LPN']].values
    y_pred_mean_original = predictions_df[['Predicted_CNA', 'Predicted_RN', 'Predicted_LPN']].values
    y_pred_std_original = predictions_df[['CNA_Uncertainty', 'RN_Uncertainty', 'LPN_Uncertainty']].values
    y_pred_lower = predictions_df[['CNA_Lower_95', 'RN_Lower_95', 'LPN_Lower_95']].values
    y_pred_upper = predictions_df[['CNA_Upper_95', 'RN_Upper_95', 'LPN_Upper_95']].values

os.makedirs('visualizations', exist_ok=True)

# 1. Model Architecture Visualization
print("\n2. Creating model architecture visualization...")
fig, ax = plt.subplots(figsize=(14, 10))
ax.axis('off')

# Draw model architecture
layer_names = ['Input\n(16 features)', 'Bayesian Dense 1\n(128 units)', 
               'Dropout\n(0.2)', 'Bayesian Dense 2\n(128 units)', 
               'Dropout\n(0.2)', 'Bayesian Dense 3\n(128 units)', 
               'Dropout\n(0.2)', 'Bayesian Output\n(Probabilistic)', 
               'Output\n(3 targets\nwith uncertainty)']

n_layers = len(layer_names)
box_width = 2
box_height = 1.5
spacing = 0.5
start_x = 1
start_y = 5

colors = ['#e8f4f8', '#c8e6f5', '#a8d8ea', '#88c8df', '#68b8d4', 
          '#48a8c9', '#2898be', '#1e7aa3', '#156088']

for i, (name, color) in enumerate(zip(layer_names, colors)):
    x = start_x
    y = start_y - i * (box_height + spacing)
    
    # Draw box
    rect = plt.Rectangle((x, y), box_width, box_height, 
                        facecolor=color, edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    
    # Add text
    ax.text(x + box_width/2, y + box_height/2, name, 
           ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Draw arrow
    if i < len(layer_names) - 1:
        ax.arrow(x + box_width/2, y, 0, -spacing, 
                head_width=0.15, head_length=0.1, fc='black', ec='black')

# Add title and notes
ax.text(start_x + box_width/2, start_y + 1, 
       'Bayesian Neural Network Architecture', 
       ha='center', fontsize=16, fontweight='bold')

ax.text(start_x + box_width/2, start_y - (n_layers * (box_height + spacing)) - 0.5,
       'Variational Inference | Probabilistic Outputs | Uncertainty Quantification',
       ha='center', fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('visualizations/model_architecture.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: model_architecture.png")

# 2. Feature Importance (using permutation importance)
print("3. Creating feature importance visualization...")

# Sample subset for faster computation
sample_size = min(2000, len(X_test_scaled))
sample_indices = np.random.choice(len(X_test_scaled), sample_size, replace=False)

X_sample = X_test_scaled[sample_indices]
y_sample = y_test_scaled[sample_indices]

# Calculate baseline performance
baseline_pred = model(X_sample)
baseline_loss = tf.reduce_mean(tf.keras.losses.mean_squared_error(
    y_sample, baseline_pred.mean())).numpy()

# Permutation importance
feature_importance = []
print("   Computing feature importance (this may take a moment)...")
for i in range(len(feature_columns)):
    X_permuted = X_sample.copy()
    np.random.shuffle(X_permuted[:, i])
    permuted_pred = model(X_permuted)
    permuted_loss = tf.reduce_mean(tf.keras.losses.mean_squared_error(
        y_sample, permuted_pred.mean())).numpy()
    importance = permuted_loss - baseline_loss
    feature_importance.append(importance)

# Sort by importance
importance_df = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': feature_importance
}).sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(12, 10))
colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df)))
ax.barh(importance_df['Feature'], importance_df['Importance'], color=colors)
ax.set_xlabel('Importance (Increase in Loss)', fontweight='bold')
ax.set_title('Feature Importance (Permutation-based)', fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('visualizations/model_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: model_feature_importance.png")

# 3. Prediction Distribution Comparison
print("4. Creating prediction distribution comparison...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Prediction vs Actual Distribution Comparison', fontsize=16, fontweight='bold')

target_names = ['CNA', 'RN', 'LPN']
for idx, target_name in enumerate(target_names):
    actual = y_test_original[:, idx]
    predicted = y_pred_mean_original[:, idx]
    
    axes[idx].hist(actual, bins=50, alpha=0.6, label='Actual', color='blue', density=True)
    axes[idx].hist(predicted, bins=50, alpha=0.6, label='Predicted', color='red', density=True)
    axes[idx].set_xlabel('Hours', fontweight='bold')
    axes[idx].set_ylabel('Density', fontweight='bold')
    axes[idx].set_title(f'{target_name} Hours Distribution', fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/model_prediction_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: model_prediction_distributions.png")

# 4. Uncertainty Heatmap
print("5. Creating uncertainty heatmap...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Prediction Uncertainty Heatmap', fontsize=16, fontweight='bold')

# Sample for visualization
n_plot = min(200, len(y_test_original))
indices = np.random.choice(len(y_test_original), n_plot, replace=False)
indices = np.sort(indices)

for idx, target_name in enumerate(target_names):
    uncertainty = y_pred_std_original[indices, idx]
    predicted = y_pred_mean_original[indices, idx]
    
    scatter = axes[idx].scatter(range(n_plot), predicted, 
                              c=uncertainty, cmap='YlOrRd', s=50, alpha=0.7)
    axes[idx].set_xlabel('Sample Index', fontweight='bold')
    axes[idx].set_ylabel(f'Predicted {target_name} Hours', fontweight='bold')
    axes[idx].set_title(f'{target_name} Uncertainty', fontweight='bold')
    axes[idx].grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=axes[idx])
    cbar.set_label('Uncertainty (Std Dev)', fontweight='bold')

plt.tight_layout()
plt.savefig('visualizations/model_uncertainty_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: model_uncertainty_heatmap.png")

# 5. Performance Metrics by State
print("6. Creating performance metrics by state...")
# Get state information for test set
test_indices = np.arange(len(X_test))
test_df = df_clean.iloc[test_indices].copy()
test_df['STATE'] = df.iloc[df_clean.index[test_indices]]['STATE'].values

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Model Performance Metrics by State', fontsize=16, fontweight='bold')

metrics_by_state = {}
for state in ['CT', 'FL', 'IN']:
    state_mask = test_df['STATE'] == state
    if state_mask.sum() == 0:
        continue
    
    state_actual = y_test_original[state_mask]
    state_pred = y_pred_mean_original[state_mask]
    
    metrics = {}
    for idx, target_name in enumerate(target_names):
        mse = mean_squared_error(state_actual[:, idx], state_pred[:, idx])
        mae = mean_absolute_error(state_actual[:, idx], state_pred[:, idx])
        r2 = r2_score(state_actual[:, idx], state_pred[:, idx])
        metrics[target_name] = {'RMSE': np.sqrt(mse), 'MAE': mae, 'R2': r2}
    
    metrics_by_state[state] = metrics

# RMSE by state
rmse_data = {state: [metrics_by_state[state][t]['RMSE'] for t in target_names] 
             for state in metrics_by_state.keys()}
rmse_df = pd.DataFrame(rmse_data, index=target_names)
rmse_df.plot(kind='bar', ax=axes[0, 0], width=0.8)
axes[0, 0].set_title('RMSE by State', fontweight='bold')
axes[0, 0].set_ylabel('RMSE (Hours)', fontweight='bold')
axes[0, 0].legend(title='State')
axes[0, 0].grid(True, alpha=0.3, axis='y')
axes[0, 0].tick_params(axis='x', rotation=0)

# MAE by state
mae_data = {state: [metrics_by_state[state][t]['MAE'] for t in target_names] 
            for state in metrics_by_state.keys()}
mae_df = pd.DataFrame(mae_data, index=target_names)
mae_df.plot(kind='bar', ax=axes[0, 1], width=0.8)
axes[0, 1].set_title('MAE by State', fontweight='bold')
axes[0, 1].set_ylabel('MAE (Hours)', fontweight='bold')
axes[0, 1].legend(title='State')
axes[0, 1].grid(True, alpha=0.3, axis='y')
axes[0, 1].tick_params(axis='x', rotation=0)

# R² by state
r2_data = {state: [metrics_by_state[state][t]['R2'] for t in target_names] 
           for state in metrics_by_state.keys()}
r2_df = pd.DataFrame(r2_data, index=target_names)
r2_df.plot(kind='bar', ax=axes[1, 0], width=0.8)
axes[1, 0].set_title('R² Score by State', fontweight='bold')
axes[1, 0].set_ylabel('R² Score', fontweight='bold')
axes[1, 0].legend(title='State')
axes[1, 0].grid(True, alpha=0.3, axis='y')
axes[1, 0].tick_params(axis='x', rotation=0)

# Average uncertainty by state
uncertainty_by_state = {}
for state in ['CT', 'FL', 'IN']:
    state_mask = test_df['STATE'] == state
    if state_mask.sum() > 0:
        uncertainty_by_state[state] = [
            np.mean(y_pred_std_original[state_mask, idx]) for idx in range(3)
        ]
uncertainty_df = pd.DataFrame(uncertainty_by_state, index=target_names)
uncertainty_df.plot(kind='bar', ax=axes[1, 1], width=0.8)
axes[1, 1].set_title('Average Uncertainty by State', fontweight='bold')
axes[1, 1].set_ylabel('Mean Uncertainty (Std Dev)', fontweight='bold')
axes[1, 1].legend(title='State')
axes[1, 1].grid(True, alpha=0.3, axis='y')
axes[1, 1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('visualizations/model_performance_by_state.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: model_performance_by_state.png")

# 7. Prediction Intervals Coverage
print("7. Creating prediction interval coverage analysis...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Prediction Interval Coverage Analysis', fontsize=16, fontweight='bold')

for idx, target_name in enumerate(target_names):
    actual = y_test_original[:, idx]
    if has_predictions:
        lower = y_pred_lower[:, idx]
        upper = y_pred_upper[:, idx]
    else:
        # Generate samples for coverage analysis
        samples = []
        for _ in range(50):  # Reduced for speed
            sample = model(X_test_scaled).sample().numpy()
            samples.append(scaler_y.inverse_transform(sample)[:, idx])
        samples = np.array(samples)
        lower = np.percentile(samples, 2.5, axis=0)
        upper = np.percentile(samples, 97.5, axis=0)
    
    # Calculate coverage at different confidence levels
    confidence_levels = [50, 68, 80, 90, 95, 99]
    coverages = []
    
    # Generate samples once for efficiency
    if not has_predictions:
        samples_list = []
        for _ in range(100):
            sample = model(X_test_scaled).sample().numpy()
            samples_list.append(scaler_y.inverse_transform(sample)[:, idx])
        samples_array = np.array(samples_list)
    
    for conf in confidence_levels:
        alpha = (100 - conf) / 100
        if has_predictions:
            # Use existing predictions
            if conf == 95:
                lower_conf = lower
                upper_conf = upper
            else:
                # Approximate other confidence levels
                lower_conf = y_pred_mean_original[:, idx] - (2 - conf/50) * y_pred_std_original[:, idx]
                upper_conf = y_pred_mean_original[:, idx] + (2 - conf/50) * y_pred_std_original[:, idx]
        else:
            lower_conf = np.percentile(samples_array, alpha/2 * 100, axis=0)
            upper_conf = np.percentile(samples_array, (1 - alpha/2) * 100, axis=0)
        coverage = np.mean((actual >= lower_conf) & (actual <= upper_conf)) * 100
        coverages.append(coverage)
    
    axes[idx].plot(confidence_levels, coverages, 'o-', linewidth=2, markersize=8, label='Actual Coverage')
    axes[idx].plot(confidence_levels, confidence_levels, 'r--', linewidth=2, label='Ideal Coverage')
    axes[idx].set_xlabel('Confidence Level (%)', fontweight='bold')
    axes[idx].set_ylabel('Coverage (%)', fontweight='bold')
    axes[idx].set_title(f'{target_name} Prediction Intervals', fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/model_coverage_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: model_coverage_analysis.png")

# 8. Error Analysis by Magnitude
print("8. Creating error analysis by prediction magnitude...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Error Analysis: Prediction Magnitude vs Error', fontsize=16, fontweight='bold')

for idx, target_name in enumerate(target_names):
    actual = y_test_original[:, idx]
    predicted = y_pred_mean_original[:, idx]
    errors = np.abs(actual - predicted)
    
    # Bin by prediction magnitude
    bins = np.linspace(predicted.min(), predicted.max(), 10)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_errors = []
    bin_uncertainties = []
    
    for i in range(len(bins) - 1):
        mask = (predicted >= bins[i]) & (predicted < bins[i+1])
        if mask.sum() > 0:
            bin_errors.append(np.mean(errors[mask]))
            bin_uncertainties.append(np.mean(y_pred_std_original[mask, idx]))
        else:
            bin_errors.append(0)
            bin_uncertainties.append(0)
    
    axes[idx].plot(bin_centers, bin_errors, 'o-', linewidth=2, label='Mean Absolute Error', color='red')
    axes[idx].plot(bin_centers, bin_uncertainties, 's-', linewidth=2, label='Mean Uncertainty', color='blue')
    axes[idx].set_xlabel(f'Predicted {target_name} Hours', fontweight='bold')
    axes[idx].set_ylabel('Error / Uncertainty', fontweight='bold')
    axes[idx].set_title(f'{target_name} Error by Magnitude', fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/model_error_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: model_error_analysis.png")

# 9. Model Summary Dashboard
print("9. Creating model summary dashboard...")
fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# Overall metrics
ax1 = fig.add_subplot(gs[0, 0])
overall_metrics = {}
for idx, target_name in enumerate(target_names):
    mse = mean_squared_error(y_test_original[:, idx], y_pred_mean_original[:, idx])
    mae = mean_absolute_error(y_test_original[:, idx], y_pred_mean_original[:, idx])
    r2 = r2_score(y_test_original[:, idx], y_pred_mean_original[:, idx])
    overall_metrics[target_name] = {'RMSE': np.sqrt(mse), 'MAE': mae, 'R2': r2}

metrics_df = pd.DataFrame(overall_metrics).T
metrics_df.plot(kind='bar', ax=ax1, width=0.8)
ax1.set_title('Overall Model Performance', fontweight='bold', fontsize=12)
ax1.set_ylabel('Score', fontweight='bold')
ax1.legend(['RMSE', 'MAE', 'R²'])
ax1.tick_params(axis='x', rotation=45)
ax1.grid(True, alpha=0.3, axis='y')

# Uncertainty summary
ax2 = fig.add_subplot(gs[0, 1])
uncertainty_summary = pd.DataFrame({
    'Mean': [np.mean(y_pred_std_original[:, i]) for i in range(3)],
    'Median': [np.median(y_pred_std_original[:, i]) for i in range(3)],
    'Std': [np.std(y_pred_std_original[:, i]) for i in range(3)]
}, index=target_names)
uncertainty_summary.plot(kind='bar', ax=ax2, width=0.8)
ax2.set_title('Uncertainty Statistics', fontweight='bold', fontsize=12)
ax2.set_ylabel('Uncertainty (Std Dev)', fontweight='bold')
ax2.legend()
ax2.tick_params(axis='x', rotation=45)
ax2.grid(True, alpha=0.3, axis='y')

# Coverage
ax3 = fig.add_subplot(gs[0, 2])
coverages = []
for idx in range(3):
    actual = y_test_original[:, idx]
    if has_predictions:
        lower = y_pred_lower[:, idx]
        upper = y_pred_upper[:, idx]
    else:
        samples = []
        for _ in range(50):  # Reduced for speed
            sample = model(X_test_scaled).sample().numpy()
            samples.append(scaler_y.inverse_transform(sample)[:, idx])
        samples = np.array(samples)
        lower = np.percentile(samples, 2.5, axis=0)
        upper = np.percentile(samples, 97.5, axis=0)
    coverage = np.mean((actual >= lower) & (actual <= upper)) * 100
    coverages.append(coverage)

ax3.bar(target_names, coverages, color=['#3498db', '#e74c3c', '#2ecc71'])
ax3.axhline(95, color='red', linestyle='--', linewidth=2, label='Target (95%)')
ax3.set_title('95% Prediction Interval Coverage', fontweight='bold', fontsize=12)
ax3.set_ylabel('Coverage (%)', fontweight='bold')
ax3.set_ylim([0, 100])
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# Scatter plots
for idx, target_name in enumerate(target_names):
    ax = fig.add_subplot(gs[1, idx])
    y_true = y_test_original[:, idx]
    y_pred = y_pred_mean_original[:, idx]
    r2 = r2_score(y_true, y_pred)
    
    ax.scatter(y_true, y_pred, alpha=0.3, s=10)
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
           'r--', linewidth=2)
    ax.set_xlabel('Actual', fontweight='bold')
    ax.set_ylabel('Predicted', fontweight='bold')
    ax.set_title(f'{target_name}\nR² = {r2:.4f}', fontweight='bold')
    ax.grid(True, alpha=0.3)

# Residual plots
for idx, target_name in enumerate(target_names):
    ax = fig.add_subplot(gs[2, idx])
    y_true = y_test_original[:, idx]
    y_pred = y_pred_mean_original[:, idx]
    residuals = y_true - y_pred
    
    ax.scatter(y_pred, residuals, alpha=0.3, s=10, c=y_pred_std_original[:, idx], cmap='viridis')
    ax.axhline(0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Predicted', fontweight='bold')
    ax.set_ylabel('Residuals', fontweight='bold')
    ax.set_title(f'{target_name} Residuals', fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label('Uncertainty')

plt.suptitle('Bayesian Deep Learning Model - Summary Dashboard', 
             fontsize=18, fontweight='bold', y=0.995)
plt.savefig('visualizations/model_summary_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: model_summary_dashboard.png")

print("\n" + "="*80)
print("MODEL VISUALIZATIONS COMPLETE!")
print("="*80)
print("\nCreated 9 visualization files:")
print("  1. model_architecture.png")
print("  2. model_feature_importance.png")
print("  3. model_prediction_distributions.png")
print("  4. model_uncertainty_heatmap.png")
print("  5. model_performance_by_state.png")
print("  6. model_coverage_analysis.png")
print("  7. model_error_analysis.png")
print("  8. model_summary_dashboard.png")
print("  9. (plus existing training visualizations)")

