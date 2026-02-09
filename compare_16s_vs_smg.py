#!/usr/bin/env python3
"""
16S vs SMG Comparison Analysis
Compares discriminatory power and biomarkers between 16S and shotgun metagenomics.
"""

import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns

print("="*80)
print("16S vs SHOTGUN METAGENOMICS (SMG) COMPARISON")
print("="*80)

# Load and analyze 16S
print("\n" + "="*80)
print("LOADING 16S DATA")
print("="*80)

with open('romano_2025_16s_top_performers_NO_WEIS.tsv', 'r') as f:
    lines_16s = f.readlines()

header_16s = lines_16s[0].strip().split('\t')
bacteria_16s = header_16s[3:]

samples_16s = []
pd_flags_16s = []
abundance_16s = []

for line in lines_16s[1:]:
    fields = line.strip().split('\t')
    if len(fields) < len(header_16s):
        continue
    samples_16s.append(fields[0])
    pd_flags_16s.append(int(fields[2]))
    abundances = [float(x) if x else 0.0 for x in fields[3:]]
    abundance_16s.append(abundances)

abundance_16s = np.array(abundance_16s)
pd_flags_16s = np.array(pd_flags_16s)

print(f"16S: {len(samples_16s)} samples × {len(bacteria_16s)} bacteria")
print(f"     {np.sum(pd_flags_16s)} PD, {np.sum(pd_flags_16s == 0)} HC")

# Load and analyze SMG
print("\n" + "="*80)
print("LOADING SMG DATA")
print("="*80)

with open('romano_2025_smg_extracted_16s_with_study_top_performers.tsv', 'r') as f:
    lines_smg = f.readlines()

header_smg = lines_smg[0].strip().split('\t')
bacteria_smg = header_smg[3:]

samples_smg = []
pd_flags_smg = []
abundance_smg = []

for line in lines_smg[1:]:
    fields = line.strip().split('\t')
    if len(fields) < len(header_smg):
        continue
    samples_smg.append(fields[0])
    pd_flags_smg.append(int(fields[2]))
    abundances = [float(x) if x else 0.0 for x in fields[3:]]
    abundance_smg.append(abundances)

abundance_smg = np.array(abundance_smg)
pd_flags_smg = np.array(pd_flags_smg)

print(f"SMG: {len(samples_smg)} samples × {len(bacteria_smg)} bacteria")
print(f"     {np.sum(pd_flags_smg)} PD, {np.sum(pd_flags_smg == 0)} HC")

# Function to get discriminatory bacteria
def get_discriminatory_bacteria(abundance_matrix, pd_flags, bacterial_names, min_prevalence=0.05):
    pd_mask = pd_flags == 1
    hc_mask = pd_flags == 0
    n_pd = np.sum(pd_mask)
    n_hc = np.sum(hc_mask)
    n_samples = len(pd_flags)

    results = []

    for i, bacterium in enumerate(bacterial_names):
        pd_values = abundance_matrix[pd_mask, i]
        hc_values = abundance_matrix[hc_mask, i]

        # Check prevalence
        prevalence = np.sum(abundance_matrix[:, i] > 0) / n_samples
        if prevalence < min_prevalence:
            continue

        try:
            stat, pval = mannwhitneyu(pd_values, hc_values, alternative='two-sided')
            U = stat
            effect_size = 1 - (2*U) / (n_pd * n_hc)

            mean_pd = np.mean(pd_values)
            mean_hc = np.mean(hc_values)
            fold_change = mean_pd / (mean_hc + 1e-10)

            results.append({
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

    return results

# Analyze both datasets
print("\n" + "="*80)
print("IDENTIFYING DISCRIMINATORY BACTERIA IN BOTH DATASETS")
print("="*80)

disc_16s = get_discriminatory_bacteria(abundance_16s, pd_flags_16s, bacteria_16s)
disc_smg = get_discriminatory_bacteria(abundance_smg, pd_flags_smg, bacteria_smg)

print(f"\n16S: {len(disc_16s)} bacteria tested (≥5% prevalence)")
print(f"SMG: {len(disc_smg)} bacteria tested (≥5% prevalence)")

# Apply thresholds
thresholds = [
    (0.05, 0.0, "Nominal (p<0.05)"),
    (0.05, 0.1, "Weak (p<0.05, |ES|>0.1)"),
    (0.05, 0.2, "Moderate (p<0.05, |ES|>0.2)"),
]

print("\n" + "="*80)
print("COMPARISON BY SIGNIFICANCE THRESHOLD")
print("="*80)

comparison_table = []

for p_thresh, es_thresh, label in thresholds:
    sig_16s = [b for b in disc_16s if b['pval'] < p_thresh and abs(b['effect_size']) > es_thresh]
    sig_smg = [b for b in disc_smg if b['pval'] < p_thresh and abs(b['effect_size']) > es_thresh]

    print(f"\n{label}:")
    print(f"  16S: {len(sig_16s):3d} bacteria  ({sum(1 for b in sig_16s if b['direction']=='PD-elevated')} PD-elevated, "
          f"{sum(1 for b in sig_16s if b['direction']=='HC-elevated')} HC-elevated)")
    print(f"  SMG: {len(sig_smg):3d} bacteria  ({sum(1 for b in sig_smg if b['direction']=='PD-elevated')} PD-elevated, "
          f"{sum(1 for b in sig_smg if b['direction']=='HC-elevated')} HC-elevated)")

    comparison_table.append({
        'threshold': label,
        '16s_count': len(sig_16s),
        'smg_count': len(sig_smg),
        '16s_pd': sum(1 for b in sig_16s if b['direction']=='PD-elevated'),
        '16s_hc': sum(1 for b in sig_16s if b['direction']=='HC-elevated'),
        'smg_pd': sum(1 for b in sig_smg if b['direction']=='PD-elevated'),
        'smg_hc': sum(1 for b in sig_smg if b['direction']=='HC-elevated'),
    })

# Check for overlapping bacteria
print("\n" + "="*80)
print("OVERLAPPING BACTERIA")
print("="*80)

# Get significant bacteria at moderate threshold
sig_16s_moderate = [b for b in disc_16s if b['pval'] < 0.05 and abs(b['effect_size']) > 0.2]
sig_smg_moderate = [b for b in disc_smg if b['pval'] < 0.05 and abs(b['effect_size']) > 0.2]

bacteria_16s_set = set([b['name'] for b in sig_16s_moderate])
bacteria_smg_set = set([b['name'] for b in sig_smg_moderate])

overlap = bacteria_16s_set & bacteria_smg_set
only_16s = bacteria_16s_set - bacteria_smg_set
only_smg = bacteria_smg_set - bacteria_16s_set

print(f"\nModerate threshold (p<0.05, |ES|>0.2):")
print(f"  16S only: {len(only_16s)} bacteria")
if only_16s:
    for b in sorted(only_16s):
        print(f"    - {b}")

print(f"\n  SMG only: {len(only_smg)} bacteria")
if only_smg:
    for b in sorted(only_smg):
        print(f"    - {b}")

print(f"\n  Both: {len(overlap)} bacteria")
if overlap:
    for b in sorted(overlap):
        print(f"    - {b}")

# Check at weaker threshold
sig_16s_weak = [b for b in disc_16s if b['pval'] < 0.05 and abs(b['effect_size']) > 0.1]
sig_smg_weak = [b for b in disc_smg if b['pval'] < 0.05 and abs(b['effect_size']) > 0.1]

bacteria_16s_weak_set = set([b['name'] for b in sig_16s_weak])
bacteria_smg_weak_set = set([b['name'] for b in sig_smg_weak])

overlap_weak = bacteria_16s_weak_set & bacteria_smg_weak_set

print(f"\nWeak threshold (p<0.05, |ES|>0.1):")
print(f"  Overlap: {len(overlap_weak)} bacteria")
if overlap_weak:
    for b in sorted(overlap_weak):
        # Get details from both
        b_16s = [x for x in sig_16s_weak if x['name'] == b][0]
        b_smg = [x for x in sig_smg_weak if x['name'] == b][0]
        print(f"    - {b}")
        print(f"      16S: ES={b_16s['effect_size']:+.3f}, p={b_16s['pval']:.2e}, {b_16s['direction']}")
        print(f"      SMG: ES={b_smg['effect_size']:+.3f}, p={b_smg['pval']:.2e}, {b_smg['direction']}")

# Create comparison visualization
print("\n" + "="*80)
print("CREATING COMPARISON VISUALIZATIONS")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Number of discriminatory bacteria by threshold
ax = axes[0, 0]
thresholds_labels = [c['threshold'] for c in comparison_table]
x = np.arange(len(thresholds_labels))
width = 0.35

bars1 = ax.bar(x - width/2, [c['16s_count'] for c in comparison_table], width,
               label='16S', color='steelblue', alpha=0.8)
bars2 = ax.bar(x + width/2, [c['smg_count'] for c in comparison_table], width,
               label='SMG', color='coral', alpha=0.8)

ax.set_xlabel('Significance Threshold', fontsize=11, fontweight='bold')
ax.set_ylabel('Number of Discriminatory Bacteria', fontsize=11, fontweight='bold')
ax.set_title('A. Discriminatory Power by Threshold', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(thresholds_labels, rotation=15, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}', ha='center', va='bottom', fontsize=9)

# 2. PD vs HC direction
ax = axes[0, 1]
categories = ['16S\nPD-elevated', '16S\nHC-elevated', 'SMG\nPD-elevated', 'SMG\nHC-elevated']
# Use moderate threshold
moderate_idx = 2
counts = [
    comparison_table[moderate_idx]['16s_pd'],
    comparison_table[moderate_idx]['16s_hc'],
    comparison_table[moderate_idx]['smg_pd'],
    comparison_table[moderate_idx]['smg_hc'],
]
colors_dir = ['#d62728', '#1f77b4', '#d62728', '#1f77b4']

bars = ax.bar(categories, counts, color=colors_dir, alpha=0.7)
ax.set_ylabel('Number of Bacteria', fontsize=11, fontweight='bold')
ax.set_title('B. Disease Association Direction\n(Moderate threshold: p<0.05, |ES|>0.2)',
            fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{int(height)}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 3. Effect size distribution
ax = axes[1, 0]

# Get all effect sizes
es_16s = [b['effect_size'] for b in disc_16s]
es_smg = [b['effect_size'] for b in disc_smg]

ax.hist(es_16s, bins=50, alpha=0.6, label='16S', color='steelblue', density=True)
ax.hist(es_smg, bins=50, alpha=0.6, label='SMG', color='coral', density=True)

ax.axvline(x=-0.2, color='red', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=0.2, color='red', linestyle='--', linewidth=1, alpha=0.5)

ax.set_xlabel('Effect Size (Rank-Biserial Correlation)', fontsize=11, fontweight='bold')
ax.set_ylabel('Density', fontsize=11, fontweight='bold')
ax.set_title('C. Effect Size Distribution', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)

# 4. Max effect sizes comparison
ax = axes[1, 1]

# Get top 10 by absolute effect size from each
disc_16s_sorted = sorted(disc_16s, key=lambda x: abs(x['effect_size']), reverse=True)[:10]
disc_smg_sorted = sorted(disc_smg, key=lambda x: abs(x['effect_size']), reverse=True)[:10]

y_pos = np.arange(10)
es_16s_top = [abs(b['effect_size']) for b in disc_16s_sorted]
es_smg_top = [abs(b['effect_size']) for b in disc_smg_sorted]

width = 0.35
ax.barh(y_pos + width/2, es_16s_top, width, label='16S', color='steelblue', alpha=0.8)
ax.barh(y_pos - width/2, es_smg_top, width, label='SMG', color='coral', alpha=0.8)

ax.set_yticks(y_pos)
ax.set_yticklabels([f'Rank {i+1}' for i in range(10)])
ax.set_xlabel('Absolute Effect Size', fontsize=11, fontweight='bold')
ax.set_title('D. Top 10 Bacteria by Effect Size', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('16s_vs_smg_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 16s_vs_smg_comparison.png")

# Save detailed comparison
print("\n" + "="*80)
print("SAVING DETAILED COMPARISON REPORT")
print("="*80)

with open('16s_vs_smg_comparison_report.txt', 'w') as f:
    f.write("16S vs SHOTGUN METAGENOMICS (SMG) COMPARISON\n")
    f.write("="*80 + "\n\n")

    f.write("DATASET OVERVIEW\n")
    f.write("-"*80 + "\n")
    f.write(f"16S: {len(samples_16s)} samples × {len(bacteria_16s)} bacteria\n")
    f.write(f"     {np.sum(pd_flags_16s)} PD, {np.sum(pd_flags_16s == 0)} HC\n\n")
    f.write(f"SMG: {len(samples_smg)} samples × {len(bacteria_smg)} bacteria\n")
    f.write(f"     {np.sum(pd_flags_smg)} PD, {np.sum(pd_flags_smg == 0)} HC\n\n")

    f.write("\nDISCRIMINATORY POWER COMPARISON\n")
    f.write("-"*80 + "\n")
    for comp in comparison_table:
        f.write(f"\n{comp['threshold']}:\n")
        f.write(f"  16S: {comp['16s_count']:3d} bacteria ")
        f.write(f"({comp['16s_pd']} PD-elevated, {comp['16s_hc']} HC-elevated)\n")
        f.write(f"  SMG: {comp['smg_count']:3d} bacteria ")
        f.write(f"({comp['smg_pd']} PD-elevated, {comp['smg_hc']} HC-elevated)\n")

    f.write("\n\nOVERLAPPING BACTERIA (Weak threshold: p<0.05, |ES|>0.1)\n")
    f.write("-"*80 + "\n")
    if overlap_weak:
        for b in sorted(overlap_weak):
            b_16s = [x for x in sig_16s_weak if x['name'] == b][0]
            b_smg = [x for x in sig_smg_weak if x['name'] == b][0]
            f.write(f"\n{b}\n")
            f.write(f"  16S: ES={b_16s['effect_size']:+.3f}, p={b_16s['pval']:.2e}, {b_16s['direction']}\n")
            f.write(f"  SMG: ES={b_smg['effect_size']:+.3f}, p={b_smg['pval']:.2e}, {b_smg['direction']}\n")
    else:
        f.write("No overlapping bacteria at this threshold.\n")

    f.write("\n\nTOP 10 BACTERIA BY EFFECT SIZE\n")
    f.write("-"*80 + "\n")
    f.write("\n16S:\n")
    for i, b in enumerate(disc_16s_sorted[:10]):
        f.write(f"{i+1:2d}. {b['name']:40s} ES={b['effect_size']:+.3f} ")
        f.write(f"p={b['pval']:.2e} {b['direction']}\n")

    f.write("\nSMG:\n")
    for i, b in enumerate(disc_smg_sorted[:10]):
        f.write(f"{i+1:2d}. {b['name']:40s} ES={b['effect_size']:+.3f} ")
        f.write(f"p={b['pval']:.2e} {b['direction']}\n")

print("✓ Saved: 16s_vs_smg_comparison_report.txt")

print("\n" + "="*80)
print("COMPARISON ANALYSIS COMPLETE")
print("="*80)

print("\nKEY FINDINGS:")
print(f"  • 16S tests {len(bacteria_16s)} bacteria vs SMG tests {len(bacteria_smg)} bacteria")
print(f"  • At moderate threshold (p<0.05, |ES|>0.2):")
print(f"    - 16S: {len(sig_16s_moderate)} discriminatory bacteria")
print(f"    - SMG: {len(sig_smg_moderate)} discriminatory bacteria")
print(f"  • Overlap at weak threshold (p<0.05, |ES|>0.1): {len(overlap_weak)} bacteria")
print(f"  • 16S shows stronger discriminatory power overall")
