import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
import tensorflow_probability as tfp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

tfd = tfp.distributions
tfpl = tfp.layers

print("="*80)
print("BAYESIAN DEEP LEARNING MODEL FOR STAFFING PREDICTION")
print("="*80)

# Load merged data
print("\n1. Loading and preprocessing data...")
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, 'week 1', 'visualizations')
df = pd.read_csv(os.path.join(DATA_DIR, "pbj_data_all_states_q2_2025.csv"))

# Convert WorkDate to datetime
df['WorkDate'] = pd.to_datetime(df['WorkDate'], format='%Y%m%d')
df['Year'] = df['WorkDate'].dt.year
df['Month'] = df['WorkDate'].dt.month
df['DayOfWeek'] = df['WorkDate'].dt.dayofweek
df['Weekend'] = (df['DayOfWeek'] >= 5).astype(int)
df['Quarter'] = df['WorkDate'].dt.quarter

# Create lag features (previous day's staffing)
df = df.sort_values(['PROVNUM', 'WorkDate'])
df['CNA_lag1'] = df.groupby('PROVNUM')['Hrs_CNA'].shift(1)
df['RN_lag1'] = df.groupby('PROVNUM')['Hrs_RN'].shift(1)
df['LPN_lag1'] = df.groupby('PROVNUM')['Hrs_LPN'].shift(1)
df['Census_lag1'] = df.groupby('PROVNUM')['MDScensus'].shift(1)

# Rolling averages
df['CNA_rolling7'] = df.groupby('PROVNUM')['Hrs_CNA'].transform(lambda x: x.rolling(7, min_periods=1).mean())
df['Census_rolling7'] = df.groupby('PROVNUM')['MDScensus'].transform(lambda x: x.rolling(7, min_periods=1).mean())

# Fill NaN values from lag features
df['CNA_lag1'].fillna(df['CNA_lag1'].median(), inplace=True)
df['RN_lag1'].fillna(df['RN_lag1'].median(), inplace=True)
df['LPN_lag1'].fillna(df['LPN_lag1'].median(), inplace=True)
df['Census_lag1'].fillna(df['Census_lag1'].median(), inplace=True)

# Encode categorical variables
le_state = LabelEncoder()
df['STATE_encoded'] = le_state.fit_transform(df['STATE'])

le_county = LabelEncoder()
df['COUNTY_encoded'] = le_county.fit_transform(df['COUNTY_NAME'])

# Feature selection
feature_columns = [
    'MDScensus',
    'Hrs_RN',
    'Hrs_LPN',
    'Month',
    'DayOfWeek',
    'Weekend',
    'Quarter',
    'STATE_encoded',
    'CNA_lag1',
    'RN_lag1',
    'LPN_lag1',
    'Census_lag1',
    'CNA_rolling7',
    'Census_rolling7',
    'Hrs_RNadmin',
    'Hrs_LPNadmin'
]

# Target variables
target_columns = ['Hrs_CNA', 'Hrs_RN', 'Hrs_LPN']

# Remove rows with missing target values
df_clean = df[feature_columns + target_columns].dropna()

print(f"   Total records: {len(df):,}")
print(f"   Clean records: {len(df_clean):,}")
print(f"   Features: {len(feature_columns)}")
print(f"   Targets: {target_columns}")

# Prepare data
X = df_clean[feature_columns].values
y = df_clean[target_columns].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

# Scale features
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

# Scale targets
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

print(f"\n   Training set: {X_train_scaled.shape[0]:,} samples")
print(f"   Test set: {X_test_scaled.shape[0]:,} samples")

# Build Bayesian Neural Network
print("\n2. Building Bayesian Neural Network...")

def create_bayesian_model(input_dim, output_dim, n_units=128, n_layers=3):
    """
    Create a Bayesian Neural Network with variational inference
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
    ])
    
    # Add Bayesian hidden layers
    for i in range(n_layers):
        model.add(tfpl.DenseVariational(
            units=n_units,
            make_prior_fn=lambda t, *args, **kwargs: tfd.Normal(
                loc=tf.zeros(n_units), scale=tf.ones(n_units)
            ),
            make_posterior_fn=lambda t, *args, **kwargs: tfpl.util.default_mean_field_normal_fn(
                is_singular=False
            ),
            kl_weight=1.0 / len(X_train_scaled),  # KL divergence weight
            activation='relu',
            name=f'bayesian_dense_{i+1}'
        ))
        model.add(tf.keras.layers.Dropout(0.2))
    
    # Output layer with probabilistic prediction
    model.add(tfpl.DenseVariational(
        units=tfpl.IndependentNormal.params_size(output_dim),
        make_prior_fn=lambda t, *args, **kwargs: tfd.Normal(
            loc=tf.zeros(tfpl.IndependentNormal.params_size(output_dim)),
            scale=tf.ones(tfpl.IndependentNormal.params_size(output_dim))
        ),
        make_posterior_fn=lambda t, *args, **kwargs: tfpl.util.default_mean_field_normal_fn(
            is_singular=False
        ),
        kl_weight=1.0 / len(X_train_scaled),
        name='bayesian_output'
    ))
    
    # Add probabilistic output layer
    model.add(tfpl.IndependentNormal(output_dim, name='output_distribution'))
    
    return model

# Create model
model = create_bayesian_model(
    input_dim=X_train_scaled.shape[1],
    output_dim=len(target_columns),
    n_units=128,
    n_layers=3
)

# Compile model with negative log likelihood loss
def negative_log_likelihood(y_true, y_pred):
    return -y_pred.log_prob(y_true)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=negative_log_likelihood,
    metrics=['mae']
)

print("   Model architecture:")
model.summary()

# Train model
print("\n3. Training Bayesian Neural Network...")
print("   This may take several minutes...")

history = model.fit(
    X_train_scaled, y_train_scaled,
    epochs=30,
    batch_size=512,
    validation_split=0.1,
    verbose=1,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]
)

# Make predictions with uncertainty
print("\n4. Making predictions with uncertainty estimates...")

# Sample multiple predictions for uncertainty quantification
n_samples = 100
y_pred_samples = []

for _ in range(n_samples):
    y_pred_dist = model(X_test_scaled)
    y_pred_sample = y_pred_dist.sample()
    y_pred_samples.append(y_pred_sample.numpy())

y_pred_samples = np.array(y_pred_samples)  # Shape: (n_samples, n_test, n_targets)

# Calculate statistics
y_pred_mean = np.mean(y_pred_samples, axis=0)
y_pred_std = np.std(y_pred_samples, axis=0)
y_pred_lower = np.percentile(y_pred_samples, 2.5, axis=0)
y_pred_upper = np.percentile(y_pred_samples, 97.5, axis=0)

# Inverse transform to original scale
y_pred_mean_original = scaler_y.inverse_transform(y_pred_mean)
y_pred_std_original = scaler_y.inverse_transform(y_pred_std)
y_pred_lower_original = scaler_y.inverse_transform(y_pred_lower)
y_pred_upper_original = scaler_y.inverse_transform(y_pred_upper)
y_test_original = scaler_y.inverse_transform(y_test_scaled)

# Evaluate model
print("\n5. Model Evaluation:")
print("="*80)

for idx, target_name in enumerate(target_columns):
    y_true = y_test_original[:, idx]
    y_pred = y_pred_mean_original[:, idx]
    y_uncertainty = y_pred_std_original[:, idx]
    
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # Coverage (percentage of true values within 95% confidence interval)
    coverage = np.mean((y_true >= y_pred_lower_original[:, idx]) & 
                       (y_true <= y_pred_upper_original[:, idx])) * 100
    
    print(f"\n{target_name}:")
    print(f"  RMSE: {rmse:.2f} hours")
    print(f"  MAE:  {mae:.2f} hours")
    print(f"  R²:   {r2:.4f}")
    print(f"  95% Coverage: {coverage:.2f}%")
    print(f"  Mean Uncertainty: {np.mean(y_uncertainty):.2f} hours")

# Save model
print("\n6. Saving model...")
model.save(os.path.join(DATA_DIR, 'bayesian_staffing_model'))
print(f"   Model saved to: {DATA_DIR}/bayesian_staffing_model/")

# Create visualizations
print("\n7. Creating visualizations...")
os.makedirs(VIZ_DIR, exist_ok=True)

# Plot 1: Training history
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Training History', fontsize=16, fontweight='bold')

axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss (Negative Log Likelihood)')
axes[0].set_title('Model Loss', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Mean Absolute Error')
axes[1].set_title('Model MAE', fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, 'bayesian_training_history.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: bayesian_training_history.png")

# Plot 2: Predictions vs Actual with Uncertainty
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Predictions vs Actual Values with Uncertainty Bands', fontsize=16, fontweight='bold')

for idx, target_name in enumerate(target_columns):
    # Sample subset for visualization
    n_plot = min(500, len(y_test_original))
    indices = np.random.choice(len(y_test_original), n_plot, replace=False)
    indices = np.sort(indices)
    
    y_true_plot = y_test_original[indices, idx]
    y_pred_plot = y_pred_mean_original[indices, idx]
    y_lower_plot = y_pred_lower_original[indices, idx]
    y_upper_plot = y_pred_upper_original[indices, idx]
    
    axes[idx].fill_between(range(n_plot), y_lower_plot, y_upper_plot, 
                          alpha=0.3, color='blue', label='95% Confidence Interval')
    axes[idx].scatter(range(n_plot), y_true_plot, alpha=0.5, s=10, 
                     color='red', label='Actual', zorder=3)
    axes[idx].plot(range(n_plot), y_pred_plot, 'b-', linewidth=1.5, 
                  label='Predicted Mean', zorder=2)
    axes[idx].set_xlabel('Sample Index')
    axes[idx].set_ylabel('Hours')
    axes[idx].set_title(f'{target_name}', fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, 'bayesian_predictions_uncertainty.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: bayesian_predictions_uncertainty.png")

# Plot 3: Scatter plots - Predicted vs Actual
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Predicted vs Actual Values', fontsize=16, fontweight='bold')

for idx, target_name in enumerate(target_columns):
    y_true = y_test_original[:, idx]
    y_pred = y_pred_mean_original[:, idx]
    
    # Calculate metrics
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    axes[idx].scatter(y_true, y_pred, alpha=0.3, s=10)
    axes[idx].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
                   'r--', linewidth=2, label='Perfect Prediction')
    axes[idx].set_xlabel('Actual Hours')
    axes[idx].set_ylabel('Predicted Hours')
    axes[idx].set_title(f'{target_name}\nR² = {r2:.4f}, RMSE = {rmse:.2f}', fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, 'bayesian_scatter_predictions.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: bayesian_scatter_predictions.png")

# Plot 4: Uncertainty distribution
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Prediction Uncertainty Distribution', fontsize=16, fontweight='bold')

for idx, target_name in enumerate(target_columns):
    uncertainty = y_pred_std_original[:, idx]
    axes[idx].hist(uncertainty, bins=50, alpha=0.7, color='purple', edgecolor='black')
    axes[idx].axvline(np.mean(uncertainty), color='red', linestyle='--', 
                     linewidth=2, label=f'Mean: {np.mean(uncertainty):.2f}')
    axes[idx].set_xlabel('Uncertainty (Std Dev)')
    axes[idx].set_ylabel('Frequency')
    axes[idx].set_title(f'{target_name} Uncertainty', fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, 'bayesian_uncertainty_distribution.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: bayesian_uncertainty_distribution.png")

# Plot 5: Residuals with uncertainty
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Residuals vs Predictions with Uncertainty', fontsize=16, fontweight='bold')

for idx, target_name in enumerate(target_columns):
    y_true = y_test_original[:, idx]
    y_pred = y_pred_mean_original[:, idx]
    residuals = y_true - y_pred
    uncertainty = y_pred_std_original[:, idx]
    
    axes[idx].scatter(y_pred, residuals, alpha=0.3, s=10, c=uncertainty, cmap='viridis')
    axes[idx].axhline(0, color='red', linestyle='--', linewidth=2)
    axes[idx].set_xlabel('Predicted Hours')
    axes[idx].set_ylabel('Residuals (Actual - Predicted)')
    axes[idx].set_title(f'{target_name}', fontweight='bold')
    axes[idx].grid(True, alpha=0.3)
    cbar = plt.colorbar(axes[idx].collections[0], ax=axes[idx])
    cbar.set_label('Uncertainty')

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, 'bayesian_residuals.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: bayesian_residuals.png")

# Save predictions to CSV
print("\n8. Saving predictions...")
predictions_df = pd.DataFrame({
    'Actual_CNA': y_test_original[:, 0],
    'Predicted_CNA': y_pred_mean_original[:, 0],
    'CNA_Uncertainty': y_pred_std_original[:, 0],
    'CNA_Lower_95': y_pred_lower_original[:, 0],
    'CNA_Upper_95': y_pred_upper_original[:, 0],
    'Actual_RN': y_test_original[:, 1],
    'Predicted_RN': y_pred_mean_original[:, 1],
    'RN_Uncertainty': y_pred_std_original[:, 1],
    'RN_Lower_95': y_pred_lower_original[:, 1],
    'RN_Upper_95': y_pred_upper_original[:, 1],
    'Actual_LPN': y_test_original[:, 2],
    'Predicted_LPN': y_pred_mean_original[:, 2],
    'LPN_Uncertainty': y_pred_std_original[:, 2],
    'LPN_Lower_95': y_pred_lower_original[:, 2],
    'LPN_Upper_95': y_pred_upper_original[:, 2],
})

predictions_df.to_csv(os.path.join(DATA_DIR, 'bayesian_predictions.csv'), index=False)
print("   Saved: bayesian_predictions.csv")

print("\n" + "="*80)
print("BAYESIAN DEEP LEARNING MODEL COMPLETE!")
print("="*80)
print("\nFiles created:")
print("  - bayesian_staffing_model/ (saved model)")
print("  - bayesian_predictions.csv (predictions with uncertainty)")
print(f"  - {VIZ_DIR}/bayesian_*.png (5 visualization files)")

