import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)

print("="*80)
print("ANALYZING MDS CENSUS VARIATION BY FACILITY")
print("="*80)

# Load data
import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, 'week 1', 'visualizations')
df = pd.read_csv(os.path.join(DATA_DIR, "pbj_data_all_states_q2_2025.csv"), low_memory=False)
df['WorkDate'] = pd.to_datetime(df['WorkDate'], format='%Y%m%d')

# Calculate facility-level statistics
print("\n1. Calculating facility-level census statistics...")
facility_stats = df.groupby(['PROVNUM', 'STATE', 'PROVNAME']).agg({
    'MDScensus': ['mean', 'std', 'min', 'max', 'count']
}).reset_index()
facility_stats.columns = ['PROVNUM', 'STATE', 'PROVNAME', 'Mean_Census', 'Std_Census', 'Min_Census', 'Max_Census', 'Days_Observed']
facility_stats['CV_Census'] = facility_stats['Std_Census'] / facility_stats['Mean_Census']  # Coefficient of Variation
facility_stats['Range_Census'] = facility_stats['Max_Census'] - facility_stats['Min_Census']
facility_stats['CV_Census'] = facility_stats['CV_Census'].fillna(0)  # Handle facilities with 0 mean

# Categorize facilities by size
facility_stats['Size_Category'] = pd.cut(
    facility_stats['Mean_Census'],
    bins=[0, 50, 100, 150, 200, float('inf')],
    labels=['Small (<50)', 'Medium (50-100)', 'Large (100-150)', 'Very Large (150-200)', 'Extra Large (200+)']
)

# Categorize by variation
facility_stats['Variation_Category'] = pd.cut(
    facility_stats['CV_Census'],
    bins=[0, 0.1, 0.2, 0.3, float('inf')],
    labels=['Low Variation (CV<0.1)', 'Moderate (CV 0.1-0.2)', 'High (CV 0.2-0.3)', 'Very High (CV>0.3)']
)

print(f"   Total Facilities: {len(facility_stats):,}")
print(f"   Mean Census: {facility_stats['Mean_Census'].mean():.2f}")
print(f"   Median Census: {facility_stats['Mean_Census'].median():.2f}")
print(f"   Mean CV: {facility_stats['CV_Census'].mean():.3f}")

# Create visualization
os.makedirs(VIZ_DIR, exist_ok=True)
print("\n2. Creating comprehensive census analysis visualization...")

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

# 1. Distribution of Average Census by Facility
ax1 = fig.add_subplot(gs[0, 0])
ax1.hist(facility_stats['Mean_Census'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
ax1.axvline(facility_stats['Mean_Census'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {facility_stats["Mean_Census"].mean():.1f}')
ax1.axvline(facility_stats['Mean_Census'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {facility_stats["Mean_Census"].median():.1f}')
ax1.set_xlabel('Average Census (Patients)', fontweight='bold', fontsize=11)
ax1.set_ylabel('Number of Facilities', fontweight='bold', fontsize=11)
ax1.set_title('Distribution of Average Census by Facility', fontweight='bold', fontsize=12)
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Census Variation (CV) Distribution
ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(facility_stats['CV_Census'], bins=50, color='coral', alpha=0.7, edgecolor='black')
ax2.axvline(facility_stats['CV_Census'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean CV: {facility_stats["CV_Census"].mean():.3f}')
ax2.set_xlabel('Coefficient of Variation (CV)', fontweight='bold', fontsize=11)
ax2.set_ylabel('Number of Facilities', fontweight='bold', fontsize=11)
ax2.set_title('Census Variation Across Facilities\n(Higher CV = More Uncertainty)', fontweight='bold', fontsize=12)
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Average Census vs Variation (CV)
ax3 = fig.add_subplot(gs[0, 2])
scatter = ax3.scatter(facility_stats['Mean_Census'], facility_stats['CV_Census'], 
                      c=facility_stats['Days_Observed'], cmap='viridis', 
                      alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax3.set_xlabel('Average Census (Patients)', fontweight='bold', fontsize=11)
ax3.set_ylabel('Coefficient of Variation (CV)', fontweight='bold', fontsize=11)
ax3.set_title('Census Size vs Variation\n(Color = Days Observed)', fontweight='bold', fontsize=12)
ax3.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax3)
cbar.set_label('Days Observed', fontweight='bold', fontsize=10)

# 4. Census by State (Box Plot)
ax4 = fig.add_subplot(gs[1, 0])
state_order = ['CT', 'FL', 'IN']
box_data = [facility_stats[facility_stats['STATE'] == state]['Mean_Census'].values for state in state_order]
bp = ax4.boxplot(box_data, labels=state_order, patch_artist=True, showmeans=True)
colors = ['lightblue', 'lightcoral', 'lightgreen']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
ax4.set_ylabel('Average Census (Patients)', fontweight='bold', fontsize=11)
ax4.set_xlabel('State', fontweight='bold', fontsize=11)
ax4.set_title('Average Census Distribution by State', fontweight='bold', fontsize=12)
ax4.grid(True, alpha=0.3, axis='y')

# 5. Variation (CV) by State
ax5 = fig.add_subplot(gs[1, 1])
box_data_cv = [facility_stats[facility_stats['STATE'] == state]['CV_Census'].values for state in state_order]
bp_cv = ax5.boxplot(box_data_cv, labels=state_order, patch_artist=True, showmeans=True)
for patch, color in zip(bp_cv['boxes'], colors):
    patch.set_facecolor(color)
ax5.set_ylabel('Coefficient of Variation (CV)', fontweight='bold', fontsize=11)
ax5.set_xlabel('State', fontweight='bold', fontsize=11)
ax5.set_title('Census Variation (CV) by State', fontweight='bold', fontsize=12)
ax5.grid(True, alpha=0.3, axis='y')

# 6. Facility Size Categories
ax6 = fig.add_subplot(gs[1, 2])
size_counts = facility_stats['Size_Category'].value_counts().sort_index()
bars = ax6.bar(range(len(size_counts)), size_counts.values, color='teal', alpha=0.7, edgecolor='black')
ax6.set_xticks(range(len(size_counts)))
ax6.set_xticklabels(size_counts.index, rotation=45, ha='right', fontsize=9)
ax6.set_ylabel('Number of Facilities', fontweight='bold', fontsize=11)
ax6.set_title('Facility Distribution by Size Category', fontweight='bold', fontsize=12)
ax6.grid(True, alpha=0.3, axis='y')
for i, (idx, val) in enumerate(size_counts.items()):
    ax6.text(i, val + 5, str(val), ha='center', fontweight='bold', fontsize=10)

# 7. Time Series: Census Volatility (Sample of facilities)
ax7 = fig.add_subplot(gs[2, 0])
# Select a few facilities with different variation levels
high_var = facility_stats.nlargest(3, 'CV_Census')['PROVNUM'].values
low_var = facility_stats.nsmallest(3, 'CV_Census')['PROVNUM'].values
medium_var = facility_stats[(facility_stats['CV_Census'] > 0.1) & (facility_stats['CV_Census'] < 0.2)].nsmallest(3, 'CV_Census')['PROVNUM'].values

sample_facilities = list(high_var[:2]) + list(medium_var[:2]) + list(low_var[:2])
for provnum in sample_facilities[:6]:
    facility_data = df[df['PROVNUM'] == provnum].sort_values('WorkDate')
    if len(facility_data) > 0:
        stats = facility_stats[facility_stats['PROVNUM'] == provnum].iloc[0]
        label = f"Fac {provnum} (CV={stats['CV_Census']:.2f})"
        ax7.plot(facility_data['WorkDate'], facility_data['MDScensus'], 
                alpha=0.6, linewidth=1.5, label=label)
ax7.set_xlabel('Date', fontweight='bold', fontsize=11)
ax7.set_ylabel('Census (Patients)', fontweight='bold', fontsize=11)
ax7.set_title('Census Time Series: Sample Facilities\n(Showing Variation Patterns)', fontweight='bold', fontsize=12)
ax7.legend(fontsize=8, loc='upper left', ncol=2)
ax7.grid(True, alpha=0.3)
plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45, ha='right')

# 8. Census Range (Max - Min) by Facility Size
ax8 = fig.add_subplot(gs[2, 1])
scatter2 = ax8.scatter(facility_stats['Mean_Census'], facility_stats['Range_Census'],
                       c=facility_stats['CV_Census'], cmap='coolwarm',
                       alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax8.set_xlabel('Average Census (Patients)', fontweight='bold', fontsize=11)
ax8.set_ylabel('Census Range (Max - Min)', fontweight='bold', fontsize=11)
ax8.set_title('Census Range vs Average Size\n(Color = CV)', fontweight='bold', fontsize=12)
ax8.grid(True, alpha=0.3)
cbar2 = plt.colorbar(scatter2, ax=ax8)
cbar2.set_label('CV', fontweight='bold', fontsize=10)

# 9. Summary Statistics Table
ax9 = fig.add_subplot(gs[2, 2])
ax9.axis('off')

# Calculate summary statistics
summary_data = {
    'Metric': [
        'Total Facilities',
        'Mean Census (All Facilities)',
        'Median Census',
        'Std Dev of Census',
        'Min Facility Avg',
        'Max Facility Avg',
        'Mean CV (Variation)',
        'Median CV',
        'Facilities with CV > 0.2',
        'Facilities with CV > 0.3'
    ],
    'Value': [
        f"{len(facility_stats):,}",
        f"{facility_stats['Mean_Census'].mean():.1f}",
        f"{facility_stats['Mean_Census'].median():.1f}",
        f"{facility_stats['Mean_Census'].std():.1f}",
        f"{facility_stats['Mean_Census'].min():.1f}",
        f"{facility_stats['Mean_Census'].max():.1f}",
        f"{facility_stats['CV_Census'].mean():.3f}",
        f"{facility_stats['CV_Census'].median():.3f}",
        f"{(facility_stats['CV_Census'] > 0.2).sum()} ({(facility_stats['CV_Census'] > 0.2).sum()/len(facility_stats)*100:.1f}%)",
        f"{(facility_stats['CV_Census'] > 0.3).sum()} ({(facility_stats['CV_Census'] > 0.3).sum()/len(facility_stats)*100:.1f}%)"
    ]
}

table_data = list(zip(summary_data['Metric'], summary_data['Value']))
table = ax9.table(cellText=table_data, colLabels=['Metric', 'Value'],
                  cellLoc='left', loc='lower center', colWidths=[0.6, 0.4],
                  bbox=[0.1, 0.05, 0.8, 0.85])  # [x, y, width, height] - taller
table.auto_set_font_size(False)
table.set_fontsize(11)  # Even larger font size
table.scale(1, 2.5)  # Larger scale
for i in range(len(table_data) + 1):
    for j in range(2):
        cell = table[(i, j)]
        if i == 0:
            cell.set_facecolor('#4CAF50')
            cell.set_text_props(weight='bold', color='white')
        else:
            cell.set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')
ax9.set_title('Summary Statistics', fontweight='bold', fontsize=12, pad=5, y=0.95)  # Lower title position

plt.suptitle('MDS Census Analysis: Facility-Level Demand Variation and Uncertainty', 
             fontsize=16, fontweight='bold', y=0.995)

plt.savefig(os.path.join(VIZ_DIR, '17_census_variation_analysis.png'), dpi=300, bbox_inches='tight')
plt.close()

print("   Saved: 17_census_variation_analysis.png")

# Print detailed analysis
print("\n" + "="*80)
print("DETAILED ANALYSIS RESULTS")
print("="*80)

print(f"\n1. FACILITY SIZE DISTRIBUTION:")
print(f"   Total Facilities: {len(facility_stats):,}")
print(f"   Mean Average Census: {facility_stats['Mean_Census'].mean():.2f} patients")
print(f"   Median Average Census: {facility_stats['Mean_Census'].median():.2f} patients")
print(f"   Standard Deviation: {facility_stats['Mean_Census'].std():.2f} patients")
print(f"   Range: {facility_stats['Mean_Census'].min():.1f} to {facility_stats['Mean_Census'].max():.1f} patients")

print(f"\n2. CENSUS VARIATION (UNCERTAINTY):")
print(f"   Mean Coefficient of Variation (CV): {facility_stats['CV_Census'].mean():.3f}")
print(f"   Median CV: {facility_stats['CV_Census'].median():.3f}")
print(f"   Interpretation:")
print(f"     - CV < 0.1: Low variation (stable census)")
print(f"     - CV 0.1-0.2: Moderate variation")
print(f"     - CV > 0.2: High variation (uncertain demand)")
print(f"     - CV > 0.3: Very high variation (highly uncertain)")

high_var_count = (facility_stats['CV_Census'] > 0.2).sum()
high_var_pct = high_var_count / len(facility_stats) * 100
print(f"\n   Facilities with High Variation (CV > 0.2): {high_var_count} ({high_var_pct:.1f}%)")
print(f"   Facilities with Very High Variation (CV > 0.3): {(facility_stats['CV_Census'] > 0.3).sum()} ({(facility_stats['CV_Census'] > 0.3).sum()/len(facility_stats)*100:.1f}%)")

print(f"\n3. BY STATE:")
for state in ['CT', 'FL', 'IN']:
    state_data = facility_stats[facility_stats['STATE'] == state]
    print(f"\n   {state}:")
    print(f"     Facilities: {len(state_data):,}")
    print(f"     Mean Census: {state_data['Mean_Census'].mean():.1f} patients")
    print(f"     Mean CV: {state_data['CV_Census'].mean():.3f}")
    print(f"     High Variation Facilities: {(state_data['CV_Census'] > 0.2).sum()} ({(state_data['CV_Census'] > 0.2).sum()/len(state_data)*100:.1f}%)")

print(f"\n4. KEY INSIGHTS:")
print(f"   - There is substantial variation in census across facilities")
print(f"   - {high_var_pct:.1f}% of facilities show high census variation (CV > 0.2)")
print(f"   - Larger facilities tend to have more stable census (lower CV)")
print(f"   - Census uncertainty varies significantly by state")
print(f"   - This variation impacts staffing demand predictability")

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)

