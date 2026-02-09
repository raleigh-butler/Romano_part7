#!/usr/bin/env python3
"""
SMG Discriminatory Bacteria Analysis
Identifies bacteria that significantly discriminate PD vs HC in shotgun metagenomics data.
Parallel analysis to 16S for comparison.
"""

import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns

print("="*70)
print("SMG DISCRIMINATORY BACTERIA ANALYSIS")
print("Identifying Bacteria that Discriminate PD vs HC")
print("="*70)

print("\nLoading SMG dataset...")
input_file = 'romano_2025_smg_extracted_16s_with_study_top_performers.tsv'

with open(input_file, 'r') as f:
    lines = f.readlines()

header = lines[0].strip().split('\t')
bacterial_names = header[3:]

samples = []
studies = []
pd_flags = []
abundance_matrix = []

for line in lines[1:]:
    fields = line.strip().split('\t')
    if len(fields) < len(header):
        continue
    samples.append(fields[0])
    studies.append(fields[1])
    pd_flags.append(int(fields[2]))
    abundances = [float(x) if x else 0.0 for x in fields[3:]]
    abundance_matrix.append(abundances)

abundance_matrix = np.array(abundance_matrix)
pd_flags = np.array(pd_flags)

print(f"Loaded {len(samples)} samples × {len(bacterial_names)} bacteria")

# Study breakdown
unique_studies = sorted(set(studies))
print(f"\nStudies in SMG dataset: {len(unique_studies)}")
for study in unique_studies:
    study_mask = np.array([s == study for s in studies])
    n_pd = np.sum((study_mask) & (pd_flags == 1))
    n_hc = np.sum((study_mask) & (pd_flags == 0))
    print(f"  {study:20s}: {n_pd:3d} PD, {n_hc:3d} HC")

print("\n" + "="*70)
print("IDENTIFYING DISCRIMINATORY BACTERIA")
print("="*70)
print("Method: Mann-Whitney U test + Effect Size")

pd_mask = pd_flags == 1
hc_mask = pd_flags == 0

n_pd = np.sum(pd_mask)
n_hc = np.sum(hc_mask)

print(f"\nTotal: {n_pd} PD, {n_hc} HC samples")

# Test each bacterium
discriminatory_bacteria = []

for i, bacterium in enumerate(bacterial_names):
    pd_values = abundance_matrix[pd_mask, i]
    hc_values = abundance_matrix[hc_mask, i]

    # Skip if too sparse
    prevalence = np.sum(abundance_matrix[:, i] > 0) / len(samples)
    if prevalence < 0.05:
        continue

    # Mann-Whitney U test
    try:
        stat, pval = mannwhitneyu(pd_values, hc_values, alternative='two-sided')

        # Effect size (rank-biserial correlation)
        U = stat
        effect_size = 1 - (2*U) / (n_pd * n_hc)

        # Mean abundances
        mean_pd = np.mean(pd_values)
        mean_hc = np.mean(hc_values)

        # Fold change
        fold_change = mean_pd / (mean_hc + 1e-10)

        discriminatory_bacteria.append({
            'name': bacterium,
            'pval': pval,
            'effect_size': effect_size,
            'mean_pd': mean_pd,
            'mean_hc': mean_hc,
            'fold_change': fold_change,
            'direction': 'PD-elevated' if mean_pd > mean_hc else 'HC-elevated',
            'prevalence': prevalence
        })
    except:
        continue

# Sort by p-value
discriminatory_bacteria.sort(key=lambda x: x['pval'])

print(f"\nTotal bacteria tested: {len(bacterial_names)}")
print(f"After prevalence filter (≥5%): {len(discriminatory_bacteria)}")

# Apply different significance thresholds
thresholds = [
    (0.05, 0.0, "p < 0.05"),
    (0.05, 0.1, "p < 0.05, |ES| > 0.1"),
    (0.05, 0.2, "p < 0.05, |ES| > 0.2"),
    (0.01, 0.2, "p < 0.01, |ES| > 0.2"),
]

print("\n" + "="*70)
print("SIGNIFICANCE THRESHOLDS")
print("="*70)

results_by_threshold = {}

for p_thresh, es_thresh, label in thresholds:
    sig_bacteria = [b for b in discriminatory_bacteria
                   if b['pval'] < p_thresh and abs(b['effect_size']) > es_thresh]
    results_by_threshold[label] = sig_bacteria

    n_pd_elevated = sum(1 for b in sig_bacteria if b['direction'] == 'PD-elevated')
    n_hc_elevated = sum(1 for b in sig_bacteria if b['direction'] == 'HC-elevated')

    print(f"\n{label}: {len(sig_bacteria)} bacteria")
    print(f"  PD-elevated: {n_pd_elevated}")
    print(f"  HC-elevated: {n_hc_elevated}")

# Focus on moderate threshold: p < 0.05, |ES| > 0.2
significant_bacteria = results_by_threshold["p < 0.05, |ES| > 0.2"]

print("\n" + "="*70)
print(f"SIGNIFICANT BACTERIA (p < 0.05, |ES| > 0.2)")
print("="*70)

if len(significant_bacteria) > 0:
    # Sort by absolute effect size
    significant_bacteria.sort(key=lambda x: abs(x['effect_size']), reverse=True)

    print(f"\nTop {min(20, len(significant_bacteria))} bacteria:")
    for i, bact in enumerate(significant_bacteria[:20]):
        print(f"{i+1:2d}. {bact['name']:30s} ES={bact['effect_size']:+.3f} "
              f"p={bact['pval']:.2e} {bact['direction']}")
else:
    print("\nNo bacteria meet this threshold.")
    print("\nShowing top 20 by p-value (any effect size):")
    for i, bact in enumerate(discriminatory_bacteria[:20]):
        print(f"{i+1:2d}. {bact['name']:30s} ES={bact['effect_size']:+.3f} "
              f"p={bact['pval']:.2e} {bact['direction']}")

# Create volcano plot
print("\n" + "="*70)
print("CREATING VOLCANO PLOT")
print("="*70)

fig, ax = plt.subplots(figsize=(12, 8))

# Prepare data
effect_sizes = [b['effect_size'] for b in discriminatory_bacteria]
neg_log_pvals = [-np.log10(b['pval']) for b in discriminatory_bacteria]
colors = ['red' if b['direction'] == 'PD-elevated' else 'blue'
          for b in discriminatory_bacteria]

# Plot
scatter = ax.scatter(effect_sizes, neg_log_pvals, c=colors, alpha=0.6, s=50)

# Add significance lines
ax.axhline(y=-np.log10(0.05), color='gray', linestyle='--', linewidth=1, label='p = 0.05')
ax.axvline(x=-0.2, color='gray', linestyle='--', linewidth=1)
ax.axvline(x=0.2, color='gray', linestyle='--', linewidth=1)

# Labels
ax.set_xlabel('Effect Size (Rank-Biserial Correlation)', fontsize=12, fontweight='bold')
ax.set_ylabel('-log10(p-value)', fontsize=12, fontweight='bold')
ax.set_title('SMG: Discriminatory Bacteria (PD vs HC)\nVolcano Plot',
            fontsize=14, fontweight='bold', pad=15)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', label='PD-elevated'),
    Patch(facecolor='blue', label='HC-elevated'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

# Annotate top bacteria
if len(significant_bacteria) > 0:
    top_n = min(10, len(significant_bacteria))
    for bact in significant_bacteria[:top_n]:
        idx = discriminatory_bacteria.index(bact)
        ax.annotate(bact['name'].replace('g__', ''),
                   xy=(effect_sizes[idx], neg_log_pvals[idx]),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=8, alpha=0.7)

plt.tight_layout()
plt.savefig('smg_discriminatory_bacteria_volcano.png', dpi=300, bbox_inches='tight')
print("✓ Saved: smg_discriminatory_bacteria_volcano.png")

# Save results
print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

output_file = 'smg_discriminatory_bacteria_results.txt'
with open(output_file, 'w') as f:
    f.write("SMG DISCRIMINATORY BACTERIA ANALYSIS\n")
    f.write("="*70 + "\n\n")

    f.write(f"Dataset: {len(samples)} samples × {len(bacterial_names)} bacteria\n")
    f.write(f"PD samples: {n_pd}\n")
    f.write(f"HC samples: {n_hc}\n\n")

    for p_thresh, es_thresh, label in thresholds:
        sig_bact = results_by_threshold[label]
        f.write(f"\n{label}: {len(sig_bact)} bacteria\n")
        f.write("-"*70 + "\n")

        if len(sig_bact) > 0:
            # Sort by absolute effect size
            sig_bact_sorted = sorted(sig_bact, key=lambda x: abs(x['effect_size']), reverse=True)

            for i, bact in enumerate(sig_bact_sorted):
                f.write(f"{i+1:2d}. {bact['name']:30s} ES={bact['effect_size']:+.3f} "
                       f"p={bact['pval']:.2e}\n")
                f.write(f"    Mean PD: {bact['mean_pd']:.6f}, Mean HC: {bact['mean_hc']:.6f}\n")
                f.write(f"    Fold Change: {bact['fold_change']:.3f}, {bact['direction']}\n\n")

print(f"✓ Saved: {output_file}")

print("\n" + "="*70)
print("SMG DISCRIMINATORY BACTERIA ANALYSIS COMPLETE")
print("="*70)

# Summary statistics
print("\nKey Findings:")
print(f"  • Tested {len(bacterial_names)} bacteria")
print(f"  • {len(discriminatory_bacteria)} bacteria with ≥5% prevalence")
print(f"  • {len(significant_bacteria)} bacteria significant at p<0.05, |ES|>0.2")

if len(significant_bacteria) > 0:
    n_pd = sum(1 for b in significant_bacteria if b['direction'] == 'PD-elevated')
    n_hc = sum(1 for b in significant_bacteria if b['direction'] == 'HC-elevated')
    print(f"  • {n_pd} PD-elevated, {n_hc} HC-elevated")
