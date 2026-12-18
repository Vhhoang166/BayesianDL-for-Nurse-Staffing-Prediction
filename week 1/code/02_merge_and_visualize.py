import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, 'week 1', 'visualizations')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load and merge all 3 CSV files
print("="*80)
print("MERGING CSV FILES AND CREATING VISUALIZATIONS")
print("="*80)

ct_df = pd.read_csv(os.path.join(DATA_DIR, "pbj_data_connecticut_q2_2025.csv"))
fl_df = pd.read_csv(os.path.join(DATA_DIR, "pbj_data_florida_q2_2025.csv"))
in_df = pd.read_csv(os.path.join(DATA_DIR, "pbj_data_indiana_q2_2025.csv"))

print(f"Connecticut: {len(ct_df):,} rows")
print(f"Florida: {len(fl_df):,} rows")
print(f"Indiana: {len(in_df):,} rows")

# Merge into single dataframe
all_df = pd.concat([ct_df, fl_df, in_df], ignore_index=True)

# Save merged CSV
merged_file = os.path.join(DATA_DIR, "pbj_data_all_states_q2_2025.csv")
all_df.to_csv(merged_file, index=False)
print(f"\nMerged CSV saved: {merged_file}")
print(f"Total rows: {len(all_df):,}")

# Convert WorkDate to datetime
all_df['WorkDate'] = pd.to_datetime(all_df['WorkDate'], format='%Y%m%d')
all_df['Year'] = all_df['WorkDate'].dt.year
all_df['Month'] = all_df['WorkDate'].dt.month
all_df['MonthName'] = all_df['WorkDate'].dt.month_name()
all_df['DayOfWeek'] = all_df['WorkDate'].dt.day_name()
all_df['DayOfWeekNum'] = all_df['WorkDate'].dt.dayofweek
all_df['Weekend'] = all_df['DayOfWeekNum'].isin([5, 6])
all_df['Quarter'] = all_df['WorkDate'].dt.quarter

# Calculate derived metrics
all_df['Total_Staff_Hours'] = all_df['Hrs_RN'] + all_df['Hrs_LPN'] + all_df['Hrs_CNA']
all_df['RN_per_Patient'] = all_df['Hrs_RN'] / (all_df['MDScensus'] + 1)
all_df['LPN_per_Patient'] = all_df['Hrs_LPN'] / (all_df['MDScensus'] + 1)
all_df['CNA_per_Patient'] = all_df['Hrs_CNA'] / (all_df['MDScensus'] + 1)

# Create output directory
os.makedirs(VIZ_DIR, exist_ok=True)

print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80)
print()

# 1. Distribution of Staffing Hours by State
print("1. Creating distribution plots...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Distribution of Staffing Hours by State', fontsize=16, fontweight='bold')

ct_data = all_df[all_df['STATE'] == 'CT']
fl_data = all_df[all_df['STATE'] == 'FL']
in_data = all_df[all_df['STATE'] == 'IN']

axes[0, 0].hist([ct_data['Hrs_RN'], fl_data['Hrs_RN'], in_data['Hrs_RN']], 
                bins=50, alpha=0.7, label=['CT', 'FL', 'IN'], color=['blue', 'orange', 'green'])
axes[0, 0].set_title('RN Hours Distribution', fontweight='bold')
axes[0, 0].set_xlabel('Hours')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].hist([ct_data['Hrs_LPN'], fl_data['Hrs_LPN'], in_data['Hrs_LPN']], 
                bins=50, alpha=0.7, label=['CT', 'FL', 'IN'], color=['blue', 'orange', 'green'])
axes[0, 1].set_title('LPN Hours Distribution', fontweight='bold')
axes[0, 1].set_xlabel('Hours')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].hist([ct_data['Hrs_CNA'], fl_data['Hrs_CNA'], in_data['Hrs_CNA']], 
                bins=50, alpha=0.7, label=['CT', 'FL', 'IN'], color=['blue', 'orange', 'green'])
axes[1, 0].set_title('CNA Hours Distribution', fontweight='bold')
axes[1, 0].set_xlabel('Hours')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].hist([ct_data['MDScensus'], fl_data['MDScensus'], in_data['MDScensus']], 
                bins=50, alpha=0.7, label=['CT', 'FL', 'IN'], color=['blue', 'orange', 'green'])
axes[1, 1].set_title('MDS Census Distribution', fontweight='bold')
axes[1, 1].set_xlabel('Census Count')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '01_distributions_by_state.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 01_distributions_by_state.png")

# 2. Time Series
print("2. Creating time series plots...")
fig, axes = plt.subplots(3, 1, figsize=(16, 12))
fig.suptitle('Time Series of Staffing Hours (Daily Averages by State)', fontsize=16, fontweight='bold')

for idx, (state_code, state_name) in enumerate([('CT', 'Connecticut'), ('FL', 'Florida'), ('IN', 'Indiana')]):
    state_data = all_df[all_df['STATE'] == state_code]
    daily_avg = state_data.groupby('WorkDate').agg({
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
plt.savefig(os.path.join(VIZ_DIR, '02_time_series.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 02_time_series.png")

# 3. Box Plots
print("3. Creating box plots...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Staffing Hours Comparison Across States', fontsize=16, fontweight='bold')

staffing_data = pd.melt(all_df, id_vars=['STATE'], 
                        value_vars=['Hrs_RN', 'Hrs_LPN', 'Hrs_CNA'],
                        var_name='Staff_Type', value_name='Hours')

sns.boxplot(data=staffing_data, x='Staff_Type', y='Hours', hue='STATE', ax=axes[0])
axes[0].set_title('All Staffing Types', fontweight='bold')
axes[0].set_xticklabels(['RN', 'LPN', 'CNA'])
axes[0].tick_params(axis='x', rotation=0)

sns.boxplot(data=all_df, x='STATE', y='Hrs_RN', ax=axes[1])
axes[1].set_title('RN Hours by State', fontweight='bold')
axes[1].set_xlabel('State')
axes[1].set_ylabel('Hours')

sns.boxplot(data=all_df, x='STATE', y='Hrs_CNA', ax=axes[2])
axes[2].set_title('CNA Hours by State', fontweight='bold')
axes[2].set_xlabel('State')
axes[2].set_ylabel('Hours')

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '03_boxplots_by_state.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 03_boxplots_by_state.png")

# 4. Correlation Heatmap
print("4. Creating correlation heatmap...")
correlation_vars = ['MDScensus', 'Hrs_RN', 'Hrs_LPN', 'Hrs_CNA', 
                    'Hrs_RNadmin', 'Hrs_LPNadmin', 'Hrs_NAtrn', 'Hrs_MedAide']
corr_matrix = all_df[correlation_vars].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix: Census and Staffing Hours', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '04_correlation_heatmap.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 04_correlation_heatmap.png")

# 5. Day of Week Patterns
print("5. Creating day-of-week analysis...")
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
all_df['DayOfWeek'] = pd.Categorical(all_df['DayOfWeek'], categories=day_order, ordered=True)

day_avg = all_df.groupby(['DayOfWeek', 'STATE']).agg({
    'Hrs_RN': 'mean',
    'Hrs_LPN': 'mean',
    'Hrs_CNA': 'mean'
}).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Average Staffing Hours by Day of Week', fontsize=16, fontweight='bold')

for idx, staff_type in enumerate(['Hrs_RN', 'Hrs_LPN', 'Hrs_CNA']):
    pivot_data = day_avg.pivot(index='DayOfWeek', columns='STATE', values=staff_type)
    pivot_data.plot(kind='bar', ax=axes[idx], width=0.8)
    axes[idx].set_title(staff_type.replace('Hrs_', ''), fontweight='bold')
    axes[idx].set_xlabel('Day of Week')
    axes[idx].set_ylabel('Average Hours')
    axes[idx].legend(title='State')
    axes[idx].tick_params(axis='x', rotation=45)
    axes[idx].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '05_day_of_week_patterns.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 05_day_of_week_patterns.png")

# 6. Census vs Staffing Scatter
print("6. Creating scatter plots...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Relationship: Census vs Staffing Hours', fontsize=16, fontweight='bold')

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

axes[1, 1].scatter(sample_df['MDScensus'], sample_df['Total_Staff_Hours'], alpha=0.3, s=10, color='purple')
axes[1, 1].set_title('Census vs Total Staffing Hours', fontweight='bold')
axes[1, 1].set_xlabel('MDS Census')
axes[1, 1].set_ylabel('Total Hours (RN+LPN+CNA)')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '06_census_vs_staffing.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 06_census_vs_staffing.png")

# 7. Employee vs Contractor
print("7. Creating employee vs contractor analysis...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Employee vs Contractor Hours', fontsize=16, fontweight='bold')

rn_emp_total = all_df['Hrs_RN_emp'].sum()
rn_ctr_total = all_df['Hrs_RN_ctr'].sum()
axes[0, 0].pie([rn_emp_total, rn_ctr_total], labels=['Employee', 'Contractor'], 
               autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff9999'])
axes[0, 0].set_title('RN: Employee vs Contractor', fontweight='bold')

lpn_emp_total = all_df['Hrs_LPN_emp'].sum()
lpn_ctr_total = all_df['Hrs_LPN_ctr'].sum()
axes[0, 1].pie([lpn_emp_total, lpn_ctr_total], labels=['Employee', 'Contractor'], 
               autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff9999'])
axes[0, 1].set_title('LPN: Employee vs Contractor', fontweight='bold')

cna_emp_total = all_df['Hrs_CNA_emp'].sum()
cna_ctr_total = all_df['Hrs_CNA_ctr'].sum()
axes[1, 0].pie([cna_emp_total, cna_ctr_total], labels=['Employee', 'Contractor'], 
               autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff9999'])
axes[1, 0].set_title('CNA: Employee vs Contractor', fontweight='bold')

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
plt.savefig(os.path.join(VIZ_DIR, '07_employee_vs_contractor.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 07_employee_vs_contractor.png")

# 8. Violin Plots
print("8. Creating violin plots...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Staffing Hours Distribution (Violin Plots) by State', fontsize=16, fontweight='bold')

for idx, (var, title) in enumerate([('Hrs_RN', 'RN Hours'), ('Hrs_LPN', 'LPN Hours'), ('Hrs_CNA', 'CNA Hours')]):
    sns.violinplot(data=all_df, x='STATE', y=var, ax=axes[idx], palette='Set2')
    axes[idx].set_title(title, fontweight='bold', fontsize=12)
    axes[idx].set_xlabel('State')
    axes[idx].set_ylabel('Hours')
    axes[idx].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '08_violin_plots.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 08_violin_plots.png")

# 9. Monthly Patterns
print("9. Creating monthly patterns...")
month_order = ['January', 'February', 'March', 'April', 'May', 'June',
               'July', 'August', 'September', 'October', 'November', 'December']
all_df['MonthName'] = pd.Categorical(all_df['MonthName'], categories=month_order, ordered=True)

monthly_avg = all_df.groupby(['MonthName', 'STATE']).agg({
    'Hrs_RN': 'mean',
    'Hrs_LPN': 'mean',
    'Hrs_CNA': 'mean',
    'MDScensus': 'mean'
}).reset_index()

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle('Monthly Patterns in Staffing and Census', fontsize=16, fontweight='bold')

for idx, (var, title) in enumerate([('Hrs_RN', 'RN Hours'), ('Hrs_LPN', 'LPN Hours'), 
                                     ('Hrs_CNA', 'CNA Hours'), ('MDScensus', 'MDS Census')]):
    ax = axes[idx // 2, idx % 2]
    for state in ['CT', 'FL', 'IN']:
        state_data = monthly_avg[monthly_avg['STATE'] == state]
        ax.plot(state_data['MonthName'], state_data[var], marker='o', label=state, linewidth=2)
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('Month')
    ax.set_ylabel(title)
    ax.legend()
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '09_monthly_patterns.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 09_monthly_patterns.png")

# 10. Staffing Ratios
print("10. Creating staffing ratios...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Staffing Efficiency: Hours per Patient', fontsize=16, fontweight='bold')

ratio_df = all_df[(all_df['RN_per_Patient'] < 5) & (all_df['LPN_per_Patient'] < 5) & 
                  (all_df['CNA_per_Patient'] < 10) & (all_df['MDScensus'] > 0)]

sns.boxplot(data=ratio_df, x='STATE', y='RN_per_Patient', ax=axes[0, 0], palette='pastel')
axes[0, 0].set_title('RN Hours per Patient', fontweight='bold')
axes[0, 0].set_xlabel('State')
axes[0, 0].set_ylabel('Hours per Patient')
axes[0, 0].grid(True, alpha=0.3, axis='y')

sns.boxplot(data=ratio_df, x='STATE', y='LPN_per_Patient', ax=axes[0, 1], palette='pastel')
axes[0, 1].set_title('LPN Hours per Patient', fontweight='bold')
axes[0, 1].set_xlabel('State')
axes[0, 1].set_ylabel('Hours per Patient')
axes[0, 1].grid(True, alpha=0.3, axis='y')

sns.boxplot(data=ratio_df, x='STATE', y='CNA_per_Patient', ax=axes[1, 0], palette='pastel')
axes[1, 0].set_title('CNA Hours per Patient', fontweight='bold')
axes[1, 0].set_xlabel('State')
axes[1, 0].set_ylabel('Hours per Patient')
axes[1, 0].grid(True, alpha=0.3, axis='y')

sns.boxplot(data=ratio_df, x='STATE', y='Total_Staff_Hours', ax=axes[1, 1], palette='pastel')
axes[1, 1].set_title('Total Staffing Hours', fontweight='bold')
axes[1, 1].set_xlabel('State')
axes[1, 1].set_ylabel('Hours')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '10_staffing_ratios.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 10_staffing_ratios.png")

# 11. Weekend vs Weekday
print("11. Creating weekend vs weekday comparison...")
weekend_comparison = all_df.groupby(['STATE', 'Weekend']).agg({
    'Hrs_RN': 'mean',
    'Hrs_LPN': 'mean',
    'Hrs_CNA': 'mean',
    'MDScensus': 'mean'
}).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Weekend vs Weekday Staffing Comparison', fontsize=16, fontweight='bold')

for idx, (var, title) in enumerate([('Hrs_RN', 'RN Hours'), ('Hrs_LPN', 'LPN Hours'), ('Hrs_CNA', 'CNA Hours')]):
    pivot_data = weekend_comparison.pivot(index='STATE', columns='Weekend', values=var)
    pivot_data.columns = ['Weekday', 'Weekend']
    pivot_data.plot(kind='bar', ax=axes[idx], width=0.8, color=['#66b3ff', '#ff9999'])
    axes[idx].set_title(title, fontweight='bold')
    axes[idx].set_xlabel('State')
    axes[idx].set_ylabel('Average Hours')
    axes[idx].legend()
    axes[idx].tick_params(axis='x', rotation=0)
    axes[idx].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '11_weekend_weekday.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 11_weekend_weekday.png")

# 12. Heatmap Day x State
print("12. Creating heatmap...")
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
all_df['DayOfWeek'] = pd.Categorical(all_df['DayOfWeek'], categories=day_order, ordered=True)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Heatmap: Average Staffing Hours by Day of Week and State', fontsize=16, fontweight='bold')

for idx, var in enumerate(['Hrs_RN', 'Hrs_LPN', 'Hrs_CNA']):
    heatmap_data = all_df.groupby(['DayOfWeek', 'STATE'])[var].mean().reset_index()
    heatmap_pivot = heatmap_data.pivot(index='DayOfWeek', columns='STATE', values=var)
    
    sns.heatmap(heatmap_pivot, annot=True, fmt='.1f', cmap='YlOrRd', ax=axes[idx], 
                cbar_kws={'label': 'Average Hours'}, linewidths=0.5)
    axes[idx].set_title(var.replace('Hrs_', ''), fontweight='bold')
    axes[idx].set_xlabel('State')
    axes[idx].set_ylabel('Day of Week')

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '12_heatmap_day_state.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 12_heatmap_day_state.png")

# 13. Top Facilities
print("13. Creating top facilities analysis...")
facility_totals = all_df.groupby(['PROVNAME', 'STATE']).agg({
    'Hrs_RN': 'sum',
    'Hrs_LPN': 'sum',
    'Hrs_CNA': 'sum',
    'MDScensus': 'mean',
    'WorkDate': 'count'
}).reset_index()
facility_totals.columns = ['PROVNAME', 'STATE', 'Total_RN', 'Total_LPN', 'Total_CNA', 'Avg_Census', 'Days']
facility_totals['Total_Staff'] = facility_totals['Total_RN'] + facility_totals['Total_LPN'] + facility_totals['Total_CNA']

top_facilities = facility_totals.nlargest(10, 'Total_Staff')

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
fig.suptitle('Top 10 Facilities by Total Staffing Hours', fontsize=16, fontweight='bold')

y_pos = np.arange(len(top_facilities))
axes[0].barh(y_pos, top_facilities['Total_RN'], label='RN', color='#3498db')
axes[0].barh(y_pos, top_facilities['Total_LPN'], left=top_facilities['Total_RN'], label='LPN', color='#e74c3c')
axes[0].barh(y_pos, top_facilities['Total_CNA'], 
             left=top_facilities['Total_RN'] + top_facilities['Total_LPN'], label='CNA', color='#2ecc71')
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels([f"{name[:30]}..." if len(name) > 30 else name for name in top_facilities['PROVNAME']], fontsize=8)
axes[0].set_xlabel('Total Hours')
axes[0].set_title('Stacked Staffing Hours', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis='x')

axes[1].scatter(top_facilities['Avg_Census'], top_facilities['Total_Staff'], 
               s=100, alpha=0.6, c=range(len(top_facilities)), cmap='viridis')
for i, row in top_facilities.iterrows():
    axes[1].annotate(row['PROVNAME'][:20], (row['Avg_Census'], row['Total_Staff']), 
                     fontsize=7, alpha=0.7)
axes[1].set_xlabel('Average Census')
axes[1].set_ylabel('Total Staffing Hours')
axes[1].set_title('Census vs Staffing (Top Facilities)', fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '13_top_facilities.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 13_top_facilities.png")

# 14. Cumulative Staffing
print("14. Creating cumulative staffing...")
all_df_sorted = all_df.sort_values('WorkDate')
cumulative = all_df_sorted.groupby(['WorkDate', 'STATE']).agg({
    'Hrs_RN': 'sum',
    'Hrs_LPN': 'sum',
    'Hrs_CNA': 'sum'
}).reset_index()

fig, axes = plt.subplots(3, 1, figsize=(16, 12))
fig.suptitle('Cumulative Staffing Hours Over Time by State', fontsize=16, fontweight='bold')

for idx, (var, title) in enumerate([('Hrs_RN', 'RN'), ('Hrs_LPN', 'LPN'), ('Hrs_CNA', 'CNA')]):
    for state in ['CT', 'FL', 'IN']:
        state_data = cumulative[cumulative['STATE'] == state].copy()
        state_data['Cumulative'] = state_data[var].cumsum()
        axes[idx].plot(state_data['WorkDate'], state_data['Cumulative'], label=state, linewidth=2)
    axes[idx].set_title(f'Cumulative {title} Hours', fontweight='bold')
    axes[idx].set_xlabel('Date')
    axes[idx].set_ylabel('Cumulative Hours')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '14_cumulative_staffing.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 14_cumulative_staffing.png")

# 15. Staffing Mix
print("15. Creating staffing mix analysis...")
facility_daily = all_df.groupby(['PROVNAME', 'STATE']).agg({
    'Hrs_RN': 'mean',
    'Hrs_LPN': 'mean',
    'Hrs_CNA': 'mean'
}).reset_index()
facility_daily['Total'] = facility_daily['Hrs_RN'] + facility_daily['Hrs_LPN'] + facility_daily['Hrs_CNA']
facility_daily['RN_Pct'] = (facility_daily['Hrs_RN'] / facility_daily['Total']) * 100
facility_daily['LPN_Pct'] = (facility_daily['Hrs_LPN'] / facility_daily['Total']) * 100
facility_daily['CNA_Pct'] = (facility_daily['Hrs_CNA'] / facility_daily['Total']) * 100

state_mix = facility_daily.groupby('STATE')[['RN_Pct', 'LPN_Pct', 'CNA_Pct']].mean()

fig, axes = plt.subplots(1, 2, figsize=(18, 6))
fig.suptitle('Staffing Mix Analysis', fontsize=16, fontweight='bold')

state_mix.plot(kind='bar', stacked=True, ax=axes[0], color=['#3498db', '#e74c3c', '#2ecc71'], width=0.6)
axes[0].set_title('Average Staffing Mix by State (%)', fontweight='bold')
axes[0].set_xlabel('State')
axes[0].set_ylabel('Percentage')
axes[0].legend(['RN %', 'LPN %', 'CNA %'])
axes[0].tick_params(axis='x', rotation=0)
axes[0].grid(True, alpha=0.3, axis='y')

sample_facilities = facility_daily.sample(min(500, len(facility_daily)), random_state=42)
axes[1].scatter(sample_facilities['RN_Pct'], sample_facilities['CNA_Pct'], 
               c=sample_facilities['LPN_Pct'], s=50, alpha=0.5, cmap='viridis')
axes[1].set_xlabel('RN Percentage')
axes[1].set_ylabel('CNA Percentage')
axes[1].set_title('Staffing Mix Distribution (Color = LPN %)', fontweight='bold')
cbar = plt.colorbar(axes[1].collections[0], ax=axes[1])
cbar.set_label('LPN Percentage')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '15_staffing_mix.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 15_staffing_mix.png")

# 16. Density Plots
print("16. Creating density plots...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('2D Density Plots: Relationships Between Variables', fontsize=16, fontweight='bold')

sample_df = all_df.sample(min(5000, len(all_df)), random_state=42)

sns.kdeplot(data=sample_df, x='MDScensus', y='Hrs_RN', ax=axes[0, 0], fill=True, cmap='Blues')
axes[0, 0].set_title('Census vs RN Hours', fontweight='bold')
axes[0, 0].set_xlabel('MDS Census')
axes[0, 0].set_ylabel('RN Hours')

sns.kdeplot(data=sample_df, x='MDScensus', y='Hrs_CNA', ax=axes[0, 1], fill=True, cmap='Greens')
axes[0, 1].set_title('Census vs CNA Hours', fontweight='bold')
axes[0, 1].set_xlabel('MDS Census')
axes[0, 1].set_ylabel('CNA Hours')

sns.kdeplot(data=sample_df, x='Hrs_RN', y='Hrs_LPN', ax=axes[1, 0], fill=True, cmap='Reds')
axes[1, 0].set_title('RN vs LPN Hours', fontweight='bold')
axes[1, 0].set_xlabel('RN Hours')
axes[1, 0].set_ylabel('LPN Hours')

sns.kdeplot(data=sample_df, x='Hrs_LPN', y='Hrs_CNA', ax=axes[1, 1], fill=True, cmap='Purples')
axes[1, 1].set_title('LPN vs CNA Hours', fontweight='bold')
axes[1, 1].set_xlabel('LPN Hours')
axes[1, 1].set_ylabel('CNA Hours')

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '16_density_plots.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: 16_density_plots.png")

print("\n" + "="*80)
print("ALL VISUALIZATIONS CREATED SUCCESSFULLY!")
print("="*80)
print(f"\nMerged CSV file: pbj_data_all_states_q2_2025.csv ({len(all_df):,} rows)")
print(f"Total: 16 PNG files created in {VIZ_DIR}")
