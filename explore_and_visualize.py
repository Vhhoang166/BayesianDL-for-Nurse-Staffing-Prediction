import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

# Load data for all three states
print("="*80)
print("LOADING DATA")
print("="*80)

ct_df = pd.read_csv('pbj_data_connecticut.csv')
fl_df = pd.read_csv('pbj_data_florida.csv')
in_df = pd.read_csv('pbj_data_indiana.csv')

# Add state identifier
ct_df['STATE_FULL'] = 'Connecticut'
fl_df['STATE_FULL'] = 'Florida'
in_df['STATE_FULL'] = 'Indiana'

# Combine all states
all_df = pd.concat([ct_df, fl_df, in_df], ignore_index=True)

print(f"\nConnecticut: {len(ct_df):,} rows")
print(f"Florida: {len(fl_df):,} rows")
print(f"Indiana: {len(in_df):,} rows")
print(f"Total: {len(all_df):,} rows")

# Convert WorkDate to datetime
all_df['WorkDate'] = pd.to_datetime(all_df['WorkDate'], format='%Y%m%d')
all_df['Year'] = all_df['WorkDate'].dt.year
all_df['Month'] = all_df['WorkDate'].dt.month
all_df['DayOfWeek'] = all_df['WorkDate'].dt.day_name()
all_df['DayOfWeekNum'] = all_df['WorkDate'].dt.dayofweek

print("\n" + "="*80)
print("DATA STRUCTURE & COLUMN INFORMATION")
print("="*80)

print("\nColumn Names:")
for i, col in enumerate(all_df.columns, 1):
    print(f"{i:2d}. {col}")

print("\n" + "="*80)
print("TARGET VARIABLES IDENTIFIED")
print("="*80)

target_vars = {
    'RN (Registered Nurse)': ['Hrs_RN', 'Hrs_RN_emp', 'Hrs_RN_ctr'],
    'RN Admin': ['Hrs_RNadmin', 'Hrs_RNadmin_emp', 'Hrs_RNadmin_ctr'],
    'RN DON (Director of Nursing)': ['Hrs_RNDON', 'Hrs_RNDON_emp', 'Hrs_RNDON_ctr'],
    'LPN (Licensed Practical Nurse)': ['Hrs_LPN', 'Hrs_LPN_emp', 'Hrs_LPN_ctr'],
    'LPN Admin': ['Hrs_LPNadmin', 'Hrs_LPNadmin_emp', 'Hrs_LPNadmin_ctr'],
    'CNA (Certified Nursing Assistant)': ['Hrs_CNA', 'Hrs_CNA_emp', 'Hrs_CNA_ctr'],
    'Nursing Aide Trainee': ['Hrs_NAtrn', 'Hrs_NAtrn_emp', 'Hrs_NAtrn_ctr'],
    'Medication Aide': ['Hrs_MedAide', 'Hrs_MedAide_emp', 'Hrs_MedAide_ctr']
}

print("\nPrimary Target Variables for Prediction:")
for category, vars_list in target_vars.items():
    print(f"\n{category}:")
    for var in vars_list:
        if var in all_df.columns:
            mean_val = all_df[var].mean()
            print(f"  - {var}: Mean = {mean_val:.2f} hours")

print("\n" + "="*80)
print("BASIC STATISTICS")
print("="*80)

# Key staffing hours summary
key_hours = ['Hrs_RN', 'Hrs_LPN', 'Hrs_CNA', 'MDScensus']
print("\nSummary Statistics for Key Variables:")
print(all_df[key_hours].describe())

print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80)

# Create output directory for plots
import os
os.makedirs('visualizations', exist_ok=True)

# 1. Distribution of Target Variables by State
print("\n1. Creating distribution plots...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Distribution of Staffing Hours by State', fontsize=16, fontweight='bold')

# RN Hours
axes[0, 0].hist([ct_df['Hrs_RN'], fl_df['Hrs_RN'], in_df['Hrs_RN']], 
                bins=50, alpha=0.7, label=['CT', 'FL', 'IN'], color=['blue', 'orange', 'green'])
axes[0, 0].set_title('RN Hours Distribution', fontweight='bold')
axes[0, 0].set_xlabel('Hours')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# LPN Hours
axes[0, 1].hist([ct_df['Hrs_LPN'], fl_df['Hrs_LPN'], in_df['Hrs_LPN']], 
                bins=50, alpha=0.7, label=['CT', 'FL', 'IN'], color=['blue', 'orange', 'green'])
axes[0, 1].set_title('LPN Hours Distribution', fontweight='bold')
axes[0, 1].set_xlabel('Hours')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# CNA Hours
axes[1, 0].hist([ct_df['Hrs_CNA'], fl_df['Hrs_CNA'], in_df['Hrs_CNA']], 
                bins=50, alpha=0.7, label=['CT', 'FL', 'IN'], color=['blue', 'orange', 'green'])
axes[1, 0].set_title('CNA Hours Distribution', fontweight='bold')
axes[1, 0].set_xlabel('Hours')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Census
axes[1, 1].hist([ct_df['MDScensus'], fl_df['MDScensus'], in_df['MDScensus']], 
                bins=50, alpha=0.7, label=['CT', 'FL', 'IN'], color=['blue', 'orange', 'green'])
axes[1, 1].set_title('MDS Census Distribution', fontweight='bold')
axes[1, 1].set_xlabel('Census Count')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/1_distributions_by_state.png', dpi=300, bbox_inches='tight')
print("   Saved: visualizations/1_distributions_by_state.png")
plt.close()

# 2. Time Series Analysis
print("\n2. Creating time series plots...")
fig, axes = plt.subplots(3, 1, figsize=(16, 12))
fig.suptitle('Time Series of Staffing Hours (Daily Averages by State)', fontsize=16, fontweight='bold')

for idx, (state_df, state_name) in enumerate([(ct_df, 'Connecticut'), (fl_df, 'Florida'), (in_df, 'Indiana')]):
    state_df['WorkDate'] = pd.to_datetime(state_df['WorkDate'], format='%Y%m%d')
    daily_avg = state_df.groupby('WorkDate').agg({
        'Hrs_RN': 'mean',
        'Hrs_LPN': 'mean',
        'Hrs_CNA': 'mean',
        'MDScensus': 'mean'
    }).reset_index()
    
    axes[idx].plot(daily_avg['WorkDate'], daily_avg['Hrs_RN'], label='RN', linewidth=2)
    axes[idx].plot(daily_avg['WorkDate'], daily_avg['Hrs_LPN'], label='LPN', linewidth=2)
    axes[idx].plot(daily_avg['WorkDate'], daily_avg['Hrs_CNA'], label='CNA', linewidth=2)
    axes[idx].set_title(f'{state_name}', fontweight='bold', fontsize=12)
    axes[idx].set_xlabel('Date')
    axes[idx].set_ylabel('Average Hours')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/2_time_series.png', dpi=300, bbox_inches='tight')
print("   Saved: visualizations/2_time_series.png")
plt.close()

# 3. Box Plots by State
print("\n3. Creating box plots...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Staffing Hours Comparison Across States', fontsize=16, fontweight='bold')

staffing_data = pd.melt(all_df, id_vars=['STATE_FULL'], 
                        value_vars=['Hrs_RN', 'Hrs_LPN', 'Hrs_CNA'],
                        var_name='Staff_Type', value_name='Hours')

sns.boxplot(data=staffing_data, x='Staff_Type', y='Hours', hue='STATE_FULL', ax=axes[0])
axes[0].set_title('All Staffing Types', fontweight='bold')
axes[0].set_xticklabels(['RN', 'LPN', 'CNA'])
axes[0].tick_params(axis='x', rotation=0)

# RN by State
sns.boxplot(data=all_df, x='STATE_FULL', y='Hrs_RN', ax=axes[1])
axes[1].set_title('RN Hours by State', fontweight='bold')
axes[1].set_xlabel('State')
axes[1].set_ylabel('Hours')

# CNA by State
sns.boxplot(data=all_df, x='STATE_FULL', y='Hrs_CNA', ax=axes[2])
axes[2].set_title('CNA Hours by State', fontweight='bold')
axes[2].set_xlabel('State')
axes[2].set_ylabel('Hours')

plt.tight_layout()
plt.savefig('visualizations/3_boxplots_by_state.png', dpi=300, bbox_inches='tight')
print("   Saved: visualizations/3_boxplots_by_state.png")
plt.close()

# 4. Correlation Heatmap
print("\n4. Creating correlation heatmap...")
correlation_vars = ['MDScensus', 'Hrs_RN', 'Hrs_LPN', 'Hrs_CNA', 
                    'Hrs_RNadmin', 'Hrs_LPNadmin', 'Hrs_NAtrn', 'Hrs_MedAide']
corr_matrix = all_df[correlation_vars].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix: Census and Staffing Hours', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('visualizations/4_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("   Saved: visualizations/4_correlation_heatmap.png")
plt.close()

# 5. Day of Week Patterns
print("\n5. Creating day-of-week analysis...")
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
all_df['DayOfWeek'] = pd.Categorical(all_df['DayOfWeek'], categories=day_order, ordered=True)

day_avg = all_df.groupby(['DayOfWeek', 'STATE_FULL']).agg({
    'Hrs_RN': 'mean',
    'Hrs_LPN': 'mean',
    'Hrs_CNA': 'mean'
}).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Average Staffing Hours by Day of Week', fontsize=16, fontweight='bold')

for idx, staff_type in enumerate(['Hrs_RN', 'Hrs_LPN', 'Hrs_CNA']):
    pivot_data = day_avg.pivot(index='DayOfWeek', columns='STATE_FULL', values=staff_type)
    pivot_data.plot(kind='bar', ax=axes[idx], width=0.8)
    axes[idx].set_title(staff_type.replace('Hrs_', ''), fontweight='bold')
    axes[idx].set_xlabel('Day of Week')
    axes[idx].set_ylabel('Average Hours')
    axes[idx].legend(title='State')
    axes[idx].tick_params(axis='x', rotation=45)
    axes[idx].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('visualizations/5_day_of_week_patterns.png', dpi=300, bbox_inches='tight')
print("   Saved: visualizations/5_day_of_week_patterns.png")
plt.close()

# 6. Scatter: Census vs Staffing Hours
print("\n6. Creating scatter plots (Census vs Staffing)...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Relationship: Census vs Staffing Hours', fontsize=16, fontweight='bold')

# Sample data for faster plotting
sample_df = all_df.sample(min(10000, len(all_df)), random_state=42)

axes[0, 0].scatter(sample_df['MDScensus'], sample_df['Hrs_RN'], alpha=0.3, s=10)
axes[0, 0].set_title('Census vs RN Hours', fontweight='bold')
axes[0, 0].set_xlabel('MDS Census')
axes[0, 0].set_ylabel('RN Hours')
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].scatter(sample_df['MDScensus'], sample_df['Hrs_LPN'], alpha=0.3, s=10, color='orange')
axes[0, 1].set_title('Census vs LPN Hours', fontweight='bold')
axes[0, 1].set_xlabel('MDS Census')
axes[0, 1].set_ylabel('LPN Hours')
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].scatter(sample_df['MDScensus'], sample_df['Hrs_CNA'], alpha=0.3, s=10, color='green')
axes[1, 0].set_title('Census vs CNA Hours', fontweight='bold')
axes[1, 0].set_xlabel('MDS Census')
axes[1, 0].set_ylabel('CNA Hours')
axes[1, 0].grid(True, alpha=0.3)

# Total staffing hours
sample_df['Total_Staff_Hours'] = sample_df['Hrs_RN'] + sample_df['Hrs_LPN'] + sample_df['Hrs_CNA']
axes[1, 1].scatter(sample_df['MDScensus'], sample_df['Total_Staff_Hours'], alpha=0.3, s=10, color='purple')
axes[1, 1].set_title('Census vs Total Staffing Hours', fontweight='bold')
axes[1, 1].set_xlabel('MDS Census')
axes[1, 1].set_ylabel('Total Hours (RN+LPN+CNA)')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/6_census_vs_staffing.png', dpi=300, bbox_inches='tight')
print("   Saved: visualizations/6_census_vs_staffing.png")
plt.close()

# 7. Employee vs Contractor Analysis
print("\n7. Creating employee vs contractor analysis...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Employee vs Contractor Hours', fontsize=16, fontweight='bold')

# RN
rn_emp_total = all_df['Hrs_RN_emp'].sum()
rn_ctr_total = all_df['Hrs_RN_ctr'].sum()
axes[0, 0].pie([rn_emp_total, rn_ctr_total], labels=['Employee', 'Contractor'], 
               autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff9999'])
axes[0, 0].set_title('RN: Employee vs Contractor', fontweight='bold')

# LPN
lpn_emp_total = all_df['Hrs_LPN_emp'].sum()
lpn_ctr_total = all_df['Hrs_LPN_ctr'].sum()
axes[0, 1].pie([lpn_emp_total, lpn_ctr_total], labels=['Employee', 'Contractor'], 
               autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff9999'])
axes[0, 1].set_title('LPN: Employee vs Contractor', fontweight='bold')

# CNA
cna_emp_total = all_df['Hrs_CNA_emp'].sum()
cna_ctr_total = all_df['Hrs_CNA_ctr'].sum()
axes[1, 0].pie([cna_emp_total, cna_ctr_total], labels=['Employee', 'Contractor'], 
               autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff9999'])
axes[1, 0].set_title('CNA: Employee vs Contractor', fontweight='bold')

# Bar chart comparison
categories = ['RN', 'LPN', 'CNA']
emp_hours = [rn_emp_total, lpn_emp_total, cna_emp_total]
ctr_hours = [rn_ctr_total, lpn_ctr_total, cna_ctr_total]
x = np.arange(len(categories))
width = 0.35
axes[1, 1].bar(x - width/2, emp_hours, width, label='Employee', color='#66b3ff')
axes[1, 1].bar(x + width/2, ctr_hours, width, label='Contractor', color='#ff9999')
axes[1, 1].set_xlabel('Staff Type')
axes[1, 1].set_ylabel('Total Hours')
axes[1, 1].set_title('Total Hours: Employee vs Contractor', fontweight='bold')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(categories)
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('visualizations/7_employee_vs_contractor.png', dpi=300, bbox_inches='tight')
print("   Saved: visualizations/7_employee_vs_contractor.png")
plt.close()

# 8. Summary Statistics Table
print("\n8. Creating summary statistics table...")
summary_stats = all_df.groupby('STATE_FULL').agg({
    'Hrs_RN': ['mean', 'std', 'min', 'max'],
    'Hrs_LPN': ['mean', 'std', 'min', 'max'],
    'Hrs_CNA': ['mean', 'std', 'min', 'max'],
    'MDScensus': ['mean', 'std', 'min', 'max']
}).round(2)

print("\n" + "="*80)
print("SUMMARY STATISTICS BY STATE")
print("="*80)
print(summary_stats)

# Save summary to CSV
summary_stats.to_csv('visualizations/summary_statistics_by_state.csv')
print("\n   Saved: visualizations/summary_statistics_by_state.csv")

print("\n" + "="*80)
print("VISUALIZATION COMPLETE!")
print("="*80)
print(f"\nAll visualizations saved in 'visualizations/' directory")
print("\nFiles created:")
print("  1. 1_distributions_by_state.png")
print("  2. 2_time_series.png")
print("  3. 3_boxplots_by_state.png")
print("  4. 4_correlation_heatmap.png")
print("  5. 5_day_of_week_patterns.png")
print("  6. 6_census_vs_staffing.png")
print("  7. 7_employee_vs_contractor.png")
print("  8. summary_statistics_by_state.csv")

print("\n" + "="*80)
print("TARGET VARIABLES FOR REGRESSION MODELS")
print("="*80)
print("\nPrimary Targets:")
print("  - Hrs_CNA: Certified Nursing Assistant hours")
print("  - Hrs_RN: Registered Nurse hours")
print("  - Hrs_LPN: Licensed Practical Nurse hours")
print("\nKey Features:")
print("  - MDScensus: Patient census (likely strong predictor)")
print("  - WorkDate: Temporal features (day of week, month, etc.)")
print("  - Facility characteristics: PROVNUM, COUNTY_NAME, etc.")
print("  - Historical staffing patterns")

