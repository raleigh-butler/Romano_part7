#!/usr/bin/env python3
"""
Alpha Diversity Analysis: 16S vs SMG
Calculates and compares alpha diversity metrics between PD and HC samples.
"""

import numpy as np
from scipy.stats import mannwhitneyu, ttest_ind
from scipy.stats import entropy
import matplotlib.pyplot as plt
import seaborn as sns

print("="*80)
print("ALPHA DIVERSITY ANALYSIS")
print("Comparing PD vs HC Microbiome Diversity")
print("="*80)

# Alpha diversity functions
def calculate_richness(abundance_vector):
    """Species richness: number of species present"""
    return np.sum(abundance_vector > 0)

def calculate_shannon(abundance_vector):
    """Shannon diversity index: H = -sum(p_i * log(p_i))"""
    # Remove zeros
    abundances = abundance_vector[abundance_vector > 0]
    if len(abundances) == 0:
        return 0.0

    # Normalize to proportions
    proportions = abundances / np.sum(abundances)

    # Calculate Shannon
    return -np.sum(proportions * np.log(proportions))

def calculate_simpson(abundance_vector):
    """Simpson index: D = 1 - sum(p_i^2)"""
    abundances = abundance_vector[abundance_vector > 0]
    if len(abundances) == 0:
        return 0.0

    proportions = abundances / np.sum(abundances)
    return 1 - np.sum(proportions ** 2)

def calculate_pielou_evenness(abundance_vector):
    """Pielou's evenness: J = H / log(S)"""
    richness = calculate_richness(abundance_vector)
    if richness <= 1:
        return 0.0

    shannon = calculate_shannon(abundance_vector)
    return shannon / np.log(richness)

def calculate_all_diversity_metrics(abundance_matrix):
    """Calculate all diversity metrics for each sample"""
    n_samples = abundance_matrix.shape[0]

    richness = np.zeros(n_samples)
    shannon = np.zeros(n_samples)
    simpson = np.zeros(n_samples)
    evenness = np.zeros(n_samples)

    for i in range(n_samples):
        richness[i] = calculate_richness(abundance_matrix[i])
        shannon[i] = calculate_shannon(abundance_matrix[i])
        simpson[i] = calculate_simpson(abundance_matrix[i])
        evenness[i] = calculate_pielou_evenness(abundance_matrix[i])

    return {
        'richness': richness,
        'shannon': shannon,
        'simpson': simpson,
        'evenness': evenness
    }

# Load 16S data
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

# Load SMG data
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

# Calculate diversity metrics
print("\n" + "="*80)
print("CALCULATING ALPHA DIVERSITY METRICS")
print("="*80)

print("\nCalculating 16S diversity metrics...")
diversity_16s = calculate_all_diversity_metrics(abundance_16s)

print("Calculating SMG diversity metrics...")
diversity_smg = calculate_all_diversity_metrics(abundance_smg)

# Statistical comparisons
print("\n" + "="*80)
print("STATISTICAL COMPARISON: PD vs HC")
print("="*80)

def compare_groups(values, pd_flags, metric_name, dataset_name):
    """Compare PD vs HC for a given metric"""
    pd_values = values[pd_flags == 1]
    hc_values = values[pd_flags == 0]

    mean_pd = np.mean(pd_values)
    mean_hc = np.mean(hc_values)
    std_pd = np.std(pd_values)
    std_hc = np.std(hc_values)

    # Mann-Whitney U test (non-parametric)
    stat, pval_mw = mannwhitneyu(pd_values, hc_values, alternative='two-sided')

    # Effect size (Cohen's d)
    pooled_std = np.sqrt((std_pd**2 + std_hc**2) / 2)
    cohens_d = (mean_pd - mean_hc) / pooled_std if pooled_std > 0 else 0

    print(f"\n{dataset_name} - {metric_name}:")
    print(f"  PD:  {mean_pd:.3f} ± {std_pd:.3f}")
    print(f"  HC:  {mean_hc:.3f} ± {std_hc:.3f}")
    print(f"  Difference: {mean_pd - mean_hc:+.3f}")
    print(f"  Mann-Whitney p-value: {pval_mw:.4f} {'***' if pval_mw < 0.001 else '**' if pval_mw < 0.01 else '*' if pval_mw < 0.05 else 'ns'}")
    print(f"  Cohen's d: {cohens_d:+.3f}")

    return {
        'mean_pd': mean_pd,
        'mean_hc': mean_hc,
        'std_pd': std_pd,
        'std_hc': std_hc,
        'pval': pval_mw,
        'cohens_d': cohens_d,
        'direction': 'PD-elevated' if mean_pd > mean_hc else 'HC-elevated'
    }

# Compare all metrics for both datasets
metrics = ['richness', 'shannon', 'simpson', 'evenness']
metric_labels = ['Species Richness', 'Shannon Diversity', 'Simpson Index', "Pielou's Evenness"]

results_16s = {}
results_smg = {}

print("\n16S SEQUENCING:")
print("-" * 80)
for metric, label in zip(metrics, metric_labels):
    results_16s[metric] = compare_groups(diversity_16s[metric], pd_flags_16s, label, "16S")

print("\n\nSHOTGUN METAGENOMICS:")
print("-" * 80)
for metric, label in zip(metrics, metric_labels):
    results_smg[metric] = compare_groups(diversity_smg[metric], pd_flags_smg, label, "SMG")

# Create comprehensive visualization
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80)

fig, axes = plt.subplots(2, 4, figsize=(20, 10))

for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
    # 16S (top row)
    ax = axes[0, idx]

    pd_vals_16s = diversity_16s[metric][pd_flags_16s == 1]
    hc_vals_16s = diversity_16s[metric][pd_flags_16s == 0]

    positions = [1, 2]
    bp = ax.boxplot([hc_vals_16s, pd_vals_16s], positions=positions,
                     widths=0.6, patch_artist=True,
                     boxprops=dict(facecolor='lightblue', alpha=0.7),
                     medianprops=dict(color='red', linewidth=2),
                     showfliers=False)

    # Color boxes
    bp['boxes'][0].set_facecolor('#1f77b4')  # HC
    bp['boxes'][1].set_facecolor('#d62728')  # PD

    # Add violin plot overlay
    parts = ax.violinplot([hc_vals_16s, pd_vals_16s], positions=positions,
                          widths=0.8, showmeans=False, showextrema=False)
    for pc in parts['bodies']:
        pc.set_alpha(0.3)

    ax.set_xticks(positions)
    ax.set_xticklabels(['HC', 'PD'], fontsize=11)
    ax.set_ylabel(label, fontsize=11, fontweight='bold')

    # Add significance stars
    pval = results_16s[metric]['pval']
    if pval < 0.001:
        sig = '***'
    elif pval < 0.01:
        sig = '**'
    elif pval < 0.05:
        sig = '*'
    else:
        sig = 'ns'

    y_max = max(np.max(hc_vals_16s), np.max(pd_vals_16s))
    ax.text(1.5, y_max * 1.05, sig, ha='center', fontsize=14, fontweight='bold')

    # Add effect size
    cohens_d = results_16s[metric]['cohens_d']
    ax.text(0.5, 0.95, f"d={cohens_d:+.2f}", transform=ax.transAxes,
           fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    if idx == 0:
        ax.set_title(f'16S: {label}\nn={len(samples_16s)}', fontsize=12, fontweight='bold')
    else:
        ax.set_title(label, fontsize=12, fontweight='bold')

    ax.grid(axis='y', alpha=0.3, linestyle=':')

    # SMG (bottom row)
    ax = axes[1, idx]

    pd_vals_smg = diversity_smg[metric][pd_flags_smg == 1]
    hc_vals_smg = diversity_smg[metric][pd_flags_smg == 0]

    bp = ax.boxplot([hc_vals_smg, pd_vals_smg], positions=positions,
                     widths=0.6, patch_artist=True,
                     boxprops=dict(facecolor='lightblue', alpha=0.7),
                     medianprops=dict(color='red', linewidth=2),
                     showfliers=False)

    bp['boxes'][0].set_facecolor('#1f77b4')
    bp['boxes'][1].set_facecolor('#d62728')

    parts = ax.violinplot([hc_vals_smg, pd_vals_smg], positions=positions,
                          widths=0.8, showmeans=False, showextrema=False)
    for pc in parts['bodies']:
        pc.set_alpha(0.3)

    ax.set_xticks(positions)
    ax.set_xticklabels(['HC', 'PD'], fontsize=11)
    ax.set_ylabel(label, fontsize=11, fontweight='bold')

    pval = results_smg[metric]['pval']
    if pval < 0.001:
        sig = '***'
    elif pval < 0.01:
        sig = '**'
    elif pval < 0.05:
        sig = '*'
    else:
        sig = 'ns'

    y_max = max(np.max(hc_vals_smg), np.max(pd_vals_smg))
    ax.text(1.5, y_max * 1.05, sig, ha='center', fontsize=14, fontweight='bold')

    cohens_d = results_smg[metric]['cohens_d']
    ax.text(0.5, 0.95, f"d={cohens_d:+.2f}", transform=ax.transAxes,
           fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    if idx == 0:
        ax.set_title(f'SMG: {label}\nn={len(samples_smg)}', fontsize=12, fontweight='bold')
    else:
        ax.set_title(label, fontsize=12, fontweight='bold')

    ax.grid(axis='y', alpha=0.3, linestyle=':')

plt.suptitle('Alpha Diversity: PD vs HC Comparison\n16S Sequencing (Top) vs Shotgun Metagenomics (Bottom)',
            fontsize=14, fontweight='bold', y=0.995)

plt.tight_layout()
plt.savefig('alpha_diversity_pd_vs_hc.png', dpi=300, bbox_inches='tight')
print("✓ Saved: alpha_diversity_pd_vs_hc.png")

# Save detailed results
print("\n" + "="*80)
print("SAVING DETAILED RESULTS")
print("="*80)

with open('alpha_diversity_results.txt', 'w') as f:
    f.write("ALPHA DIVERSITY ANALYSIS: PD vs HC\n")
    f.write("="*80 + "\n\n")

    f.write("16S SEQUENCING RESULTS\n")
    f.write("-"*80 + "\n")
    for metric, label in zip(metrics, metric_labels):
        res = results_16s[metric]
        f.write(f"\n{label}:\n")
        f.write(f"  PD:  {res['mean_pd']:.3f} ± {res['std_pd']:.3f}\n")
        f.write(f"  HC:  {res['mean_hc']:.3f} ± {res['std_hc']:.3f}\n")
        f.write(f"  Difference: {res['mean_pd'] - res['mean_hc']:+.3f} ({res['direction']})\n")
        f.write(f"  p-value: {res['pval']:.4e}\n")
        f.write(f"  Cohen's d: {res['cohens_d']:+.3f}\n")

    f.write("\n\nSHOTGUN METAGENOMICS RESULTS\n")
    f.write("-"*80 + "\n")
    for metric, label in zip(metrics, metric_labels):
        res = results_smg[metric]
        f.write(f"\n{label}:\n")
        f.write(f"  PD:  {res['mean_pd']:.3f} ± {res['std_pd']:.3f}\n")
        f.write(f"  HC:  {res['mean_hc']:.3f} ± {res['std_hc']:.3f}\n")
        f.write(f"  Difference: {res['mean_pd'] - res['mean_hc']:+.3f} ({res['direction']})\n")
        f.write(f"  p-value: {res['pval']:.4e}\n")
        f.write(f"  Cohen's d: {res['cohens_d']:+.3f}\n")

    f.write("\n\nKEY FINDINGS\n")
    f.write("-"*80 + "\n")
    f.write("\n16S Sequencing:\n")
    for metric, label in zip(metrics, metric_labels):
        res = results_16s[metric]
        if res['pval'] < 0.05:
            f.write(f"  • {label}: {res['direction']} (p={res['pval']:.4f}, d={res['cohens_d']:+.2f})\n")

    f.write("\nShotgun Metagenomics:\n")
    for metric, label in zip(metrics, metric_labels):
        res = results_smg[metric]
        if res['pval'] < 0.05:
            f.write(f"  • {label}: {res['direction']} (p={res['pval']:.4f}, d={res['cohens_d']:+.2f})\n")

print("✓ Saved: alpha_diversity_results.txt")

print("\n" + "="*80)
print("ALPHA DIVERSITY ANALYSIS COMPLETE")
print("="*80)

# Summary
print("\nKEY FINDINGS:")
print("\n16S Sequencing:")
for metric, label in zip(metrics, metric_labels):
    res = results_16s[metric]
    if res['pval'] < 0.05:
        print(f"  • {label}: {res['direction']} (p={res['pval']:.4f}, Cohen's d={res['cohens_d']:+.2f})")

print("\nShotgun Metagenomics:")
for metric, label in zip(metrics, metric_labels):
    res = results_smg[metric]
    if res['pval'] < 0.05:
        print(f"  • {label}: {res['direction']} (p={res['pval']:.4f}, Cohen's d={res['cohens_d']:+.2f})")
