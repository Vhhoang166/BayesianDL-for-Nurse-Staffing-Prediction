import pandas as pd
import numpy as np

import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
df = pd.read_csv(os.path.join(DATA_DIR, "pbj_data_all_states_q2_2025.csv"))
df['WorkDate'] = pd.to_datetime(df['WorkDate'], format='%Y%m%d')
df['DayOfWeek'] = df['WorkDate'].dt.day_name()
df['Weekend'] = df['WorkDate'].dt.dayofweek.isin([5, 6])

print("="*80)
print("COMPREHENSIVE DATA ANALYSIS")
print("="*80)

print(f"\nTotal Records: {len(df):,}")
print(f"Date Range: {df['WorkDate'].min().date()} to {df['WorkDate'].max().date()}")
print(f"Unique Facilities: {df['PROVNUM'].nunique():,}")
print(f"Unique Counties: {df['COUNTY_NAME'].nunique():,}")

print("\n" + "="*80)
print("BY STATE ANALYSIS")
print("="*80)

for state in ['CT', 'FL', 'IN']:
    state_df = df[df['STATE'] == state]
    print(f"\n{state}:")
    print(f"  Records: {len(state_df):,}")
    print(f"  Facilities: {state_df['PROVNUM'].nunique():,}")
    print(f"  CNA - Mean: {state_df['Hrs_CNA'].mean():.2f}, Std: {state_df['Hrs_CNA'].std():.2f}, Range: [{state_df['Hrs_CNA'].min():.2f}, {state_df['Hrs_CNA'].max():.2f}]")
    print(f"  RN - Mean: {state_df['Hrs_RN'].mean():.2f}, Std: {state_df['Hrs_RN'].std():.2f}, Range: [{state_df['Hrs_RN'].min():.2f}, {state_df['Hrs_RN'].max():.2f}]")
    print(f"  LPN - Mean: {state_df['Hrs_LPN'].mean():.2f}, Std: {state_df['Hrs_LPN'].std():.2f}, Range: [{state_df['Hrs_LPN'].min():.2f}, {state_df['Hrs_LPN'].max():.2f}]")
    print(f"  Census - Mean: {state_df['MDScensus'].mean():.2f}, Std: {state_df['MDScensus'].std():.2f}")

print("\n" + "="*80)
print("CORRELATION ANALYSIS")
print("="*80)
print(f"Census vs CNA: {df['MDScensus'].corr(df['Hrs_CNA']):.3f}")
print(f"Census vs RN: {df['MDScensus'].corr(df['Hrs_RN']):.3f}")
print(f"Census vs LPN: {df['MDScensus'].corr(df['Hrs_LPN']):.3f}")
print(f"RN vs CNA: {df['Hrs_RN'].corr(df['Hrs_CNA']):.3f}")
print(f"LPN vs CNA: {df['Hrs_LPN'].corr(df['Hrs_CNA']):.3f}")
print(f"RN vs LPN: {df['Hrs_RN'].corr(df['Hrs_LPN']):.3f}")

print("\n" + "="*80)
print("WEEKEND VS WEEKDAY")
print("="*80)
weekend = df[df['Weekend'] == True]
weekday = df[df['Weekend'] == False]
print(f"Weekend - CNA: {weekend['Hrs_CNA'].mean():.2f}, RN: {weekend['Hrs_RN'].mean():.2f}, LPN: {weekend['Hrs_LPN'].mean():.2f}")
print(f"Weekday - CNA: {weekday['Hrs_CNA'].mean():.2f}, RN: {weekday['Hrs_RN'].mean():.2f}, LPN: {weekday['Hrs_LPN'].mean():.2f}")

print("\n" + "="*80)
print("DAY OF WEEK PATTERNS")
print("="*80)
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
for day in day_order:
    day_df = df[df['DayOfWeek'] == day]
    if len(day_df) > 0:
        print(f"{day:12s} - CNA: {day_df['Hrs_CNA'].mean():6.2f}, RN: {day_df['Hrs_RN'].mean():6.2f}, LPN: {day_df['Hrs_LPN'].mean():6.2f}")

print("\n" + "="*80)
print("EMPLOYEE VS CONTRACTOR")
print("="*80)
total_emp = df['Hrs_CNA_emp'].sum() + df['Hrs_RN_emp'].sum() + df['Hrs_LPN_emp'].sum()
total_ctr = df['Hrs_CNA_ctr'].sum() + df['Hrs_RN_ctr'].sum() + df['Hrs_LPN_ctr'].sum()
print(f"Total Employee Hours: {total_emp:,.0f} ({total_emp/(total_emp+total_ctr)*100:.1f}%)")
print(f"Total Contractor Hours: {total_ctr:,.0f} ({total_ctr/(total_emp+total_ctr)*100:.1f}%)")

print("\n" + "="*80)
print("STAFFING RATIOS (Hours per Patient)")
print("="*80)
df_clean = df[df['MDScensus'] > 0].copy()
df_clean['CNA_per_patient'] = df_clean['Hrs_CNA'] / df_clean['MDScensus']
df_clean['RN_per_patient'] = df_clean['Hrs_RN'] / df_clean['MDScensus']
df_clean['LPN_per_patient'] = df_clean['Hrs_LPN'] / df_clean['MDScensus']
print(f"CNA per patient - Mean: {df_clean['CNA_per_patient'].mean():.2f}, Median: {df_clean['CNA_per_patient'].median():.2f}")
print(f"RN per patient - Mean: {df_clean['RN_per_patient'].mean():.2f}, Median: {df_clean['RN_per_patient'].median():.2f}")
print(f"LPN per patient - Mean: {df_clean['LPN_per_patient'].mean():.2f}, Median: {df_clean['LPN_per_patient'].median():.2f}")

