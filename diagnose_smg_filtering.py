#!/usr/bin/env python3
"""Diagnose why Hungatella and Eisenbergiella got filtered out"""

import pandas as pd
import numpy as np
from scipy import stats

# Load SMG data
print("Loading SMG data...")
smg_data = pd.read_csv('romano_2025_smg_extracted_16s_with_study_top_performers.tsv', sep='\t')

WS_TP_STUDIES = ['Boktor_1_2023', 'Boktor_2_2023', 'Jo_2022', 'Mao_2021', 'Qian_2020', 'Wallen_2022']
ws_tp_metadata = smg_data[smg_data['Study'].isin(WS_TP_STUDIES)].copy()

print(f"Filtered to WS_TP studies: {len(ws_tp_metadata)} samples")

# Get biomarker columns
metadata_cols = ['Sample_ID', 'Study', 'PD_flag']
biomarker_cols = [col for col in ws_tp_metadata.columns if col not in metadata_cols]

print(f"\nTotal biomarkers: {len(biomarker_cols)}")

# Check if Hungatella and Eisenbergiella exist
target_biomarkers = ['g__Hungatella', 'g__Eisenbergiella']
for bio in target_biomarkers:
    if bio in biomarker_cols:
        print(f"\n{bio} FOUND in original data")

        # Get the data
        abundances = ws_tp_metadata[bio].apply(pd.to_numeric, errors='coerce').fillna(0).values
        y = ws_tp_metadata['PD_flag'].astype(int).values

        # Check quality filtering criteria
        variance = np.var(abundances)
        mean_val = np.mean(abundances)
        all_zero = np.all(abundances == 0)

        print(f"  Variance: {variance:.6e} (threshold: 1e-6)")
        print(f"  Mean: {mean_val:.6e} (threshold: 1e-5)")
        print(f"  All zeros: {all_zero}")
        print(f"  Passes quality filter: {variance > 1e-6 and mean_val > 1e-5 and not all_zero}")

        # Check statistical significance
        pd_values = abundances[y == 1]
        hc_values = abundances[y == 0]

        if len(pd_values) > 0 and len(hc_values) > 0:
            t_stat, p_val = stats.ttest_ind(pd_values, hc_values)
            pooled_std = np.sqrt((np.var(pd_values) + np.var(hc_values)) / 2)
            effect_size = abs(np.mean(pd_values) - np.mean(hc_values)) / (pooled_std + 1e-10)
            fold_change = (np.mean(pd_values) + 1e-10) / (np.mean(hc_values) + 1e-10)

            print(f"  P-value: {p_val:.6f}")
            print(f"  Effect size (Cohen's d): {effect_size:.4f}")
            print(f"  Fold change (PD/HC): {fold_change:.4f}")
            print(f"  PD mean: {np.mean(pd_values):.6e}")
            print(f"  HC mean: {np.mean(hc_values):.6e}")

            # Composite score (as used in the algorithm)
            try:
                u_stat, u_p_val = stats.mannwhitneyu(pd_values, hc_values, alternative='two-sided')
            except:
                u_p_val = 1.0

            stat_score = (
                (1 / (p_val + 1e-10)) * 0.4 +
                (1 / (u_p_val + 1e-10)) * 0.3 +
                effect_size * 0.2 +
                np.log(abs(fold_change) + 1e-10) * 0.1
            )
            print(f"  Composite statistical score: {stat_score:.4f}")
    else:
        print(f"\n{bio} NOT FOUND in original data")

print("\n" + "="*60)
print("Checking variance filtering step...")
print("="*60)

# Apply quality filtering
filtered_biomarkers = []
filtered_names = []

for col in biomarker_cols:
    abundances = ws_tp_metadata[col].apply(pd.to_numeric, errors='coerce').fillna(0).values
    if (np.var(abundances) > 1e-6 and
        np.mean(abundances) > 1e-5 and
        not np.all(abundances == 0)):
        filtered_biomarkers.append(abundances)
        filtered_names.append(col)

print(f"\nAfter quality filtering: {len(filtered_names)} biomarkers retained")

for bio in target_biomarkers:
    if bio in filtered_names:
        print(f"{bio}: PASSED quality filtering")
    else:
        print(f"{bio}: FAILED quality filtering")

print("\n" + "="*60)
print("Checking variance percentile filtering...")
print("="*60)

X = np.array(filtered_biomarkers).T
variances = np.var(X, axis=0)
variance_threshold = np.percentile(variances, 25)  # Keep top 75%

print(f"Variance threshold (25th percentile): {variance_threshold:.6e}")

for bio in target_biomarkers:
    if bio in filtered_names:
        idx = filtered_names.index(bio)
        var = variances[idx]
        passes = var > variance_threshold
        percentile = (np.sum(variances <= var) / len(variances)) * 100
        print(f"\n{bio}:")
        print(f"  Variance: {var:.6e}")
        print(f"  Percentile: {percentile:.1f}%")
        print(f"  Passes variance filter: {passes}")
