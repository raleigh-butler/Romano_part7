#!/usr/bin/env python3
"""
Create individual alpha diversity visualizations for each metric
"""

import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns

print("="*80)
print("CREATING INDIVIDUAL ALPHA DIVERSITY VISUALIZATIONS")
print("="*80)

# Alpha diversity functions
def calculate_richness(abundance_vector):
    """Species richness: number of species present"""
    return np.sum(abundance_vector > 0)

def calculate_shannon(abundance_vector):
    """Shannon diversity index: H = -sum(p_i * log(p_i))"""
    abundances = abundance_vector[abundance_vector > 0]
    if len(abundances) == 0:
        return 0.0
    proportions = abundances / np.sum(abundances)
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
print("\nLoading 16S data...")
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

# Load SMG data
print("Loading SMG data...")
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

# Calculate diversity metrics
print("Calculating diversity metrics...")
diversity_16s = calculate_all_diversity_metrics(abundance_16s)
diversity_smg = calculate_all_diversity_metrics(abundance_smg)

# Function to calculate stats
def get_stats(values, pd_flags):
    pd_values = values[pd_flags == 1]
    hc_values = values[pd_flags == 0]

    mean_pd = np.mean(pd_values)
    mean_hc = np.mean(hc_values)
    std_pd = np.std(pd_values)
    std_hc = np.std(hc_values)

    stat, pval = mannwhitneyu(pd_values, hc_values, alternative='two-sided')

    pooled_std = np.sqrt((std_pd**2 + std_hc**2) / 2)
    cohens_d = (mean_pd - mean_hc) / pooled_std if pooled_std > 0 else 0

    return {
        'pd_values': pd_values,
        'hc_values': hc_values,
        'mean_pd': mean_pd,
        'mean_hc': mean_hc,
        'std_pd': std_pd,
        'std_hc': std_hc,
        'pval': pval,
        'cohens_d': cohens_d
    }

# Metrics to plot
metrics = [
    ('richness', 'Species Richness', 'Number of Species Present'),
    ('shannon', 'Shannon Diversity Index', 'H = -Σ(p_i × log(p_i))'),
    ('simpson', 'Simpson Diversity Index', 'D = 1 - Σ(p_i²)'),
    ('evenness', "Pielou's Evenness", 'J = H / log(S)')
]

# Create individual plots
print("\nCreating individual visualizations...")

for metric_key, metric_name, metric_desc in metrics:
    print(f"  Creating {metric_name} plot...")

    # Get stats
    stats_16s = get_stats(diversity_16s[metric_key], pd_flags_16s)
    stats_smg = get_stats(diversity_smg[metric_key], pd_flags_smg)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 16S plot (left)
    ax = axes[0]

    pd_vals = stats_16s['pd_values']
    hc_vals = stats_16s['hc_values']

    positions = [1, 2]
    bp = ax.boxplot([hc_vals, pd_vals], positions=positions,
                     widths=0.6, patch_artist=True,
                     medianprops=dict(color='darkred', linewidth=2.5),
                     showfliers=False)

    bp['boxes'][0].set_facecolor('#1f77b4')
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_facecolor('#d62728')
    bp['boxes'][1].set_alpha(0.7)

    # Violin overlay
    parts = ax.violinplot([hc_vals, pd_vals], positions=positions,
                          widths=0.9, showmeans=False, showextrema=False)
    for pc in parts['bodies']:
        pc.set_alpha(0.25)

    ax.set_xticks(positions)
    ax.set_xticklabels(['HC\n(Healthy Controls)', 'PD\n(Parkinson\'s Disease)'],
                       fontsize=12, fontweight='bold')
    ax.set_ylabel(metric_name, fontsize=13, fontweight='bold')

    # Significance
    pval = stats_16s['pval']
    if pval < 0.001:
        sig = '***'
    elif pval < 0.01:
        sig = '**'
    elif pval < 0.05:
        sig = '*'
    else:
        sig = 'ns'

    y_max = max(np.max(hc_vals), np.max(pd_vals))
    y_min = min(np.min(hc_vals), np.min(pd_vals))
    y_range = y_max - y_min

    # Draw significance bracket
    bracket_y = y_max + 0.08 * y_range
    ax.plot([1, 2], [bracket_y, bracket_y], 'k-', linewidth=1.5)
    ax.plot([1, 1], [bracket_y - 0.02*y_range, bracket_y], 'k-', linewidth=1.5)
    ax.plot([2, 2], [bracket_y - 0.02*y_range, bracket_y], 'k-', linewidth=1.5)
    ax.text(1.5, bracket_y + 0.01*y_range, sig, ha='center', fontsize=16, fontweight='bold')

    # Add stats box
    stats_text = f"HC: {stats_16s['mean_hc']:.2f} ± {stats_16s['std_hc']:.2f}\n"
    stats_text += f"PD: {stats_16s['mean_pd']:.2f} ± {stats_16s['std_pd']:.2f}\n"
    stats_text += f"p = {pval:.4f}\n"
    stats_text += f"Cohen's d = {stats_16s['cohens_d']:+.2f}"

    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7, pad=0.8),
           family='monospace')

    ax.set_title(f'16S Sequencing\nn={len(samples_16s)} samples',
                fontsize=13, fontweight='bold', pad=15)
    ax.grid(axis='y', alpha=0.3, linestyle=':')
    ax.set_ylim(y_min - 0.05*y_range, y_max + 0.15*y_range)

    # SMG plot (right)
    ax = axes[1]

    pd_vals = stats_smg['pd_values']
    hc_vals = stats_smg['hc_values']

    bp = ax.boxplot([hc_vals, pd_vals], positions=positions,
                     widths=0.6, patch_artist=True,
                     medianprops=dict(color='darkred', linewidth=2.5),
                     showfliers=False)

    bp['boxes'][0].set_facecolor('#1f77b4')
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_facecolor('#d62728')
    bp['boxes'][1].set_alpha(0.7)

    # Violin overlay
    parts = ax.violinplot([hc_vals, pd_vals], positions=positions,
                          widths=0.9, showmeans=False, showextrema=False)
    for pc in parts['bodies']:
        pc.set_alpha(0.25)

    ax.set_xticks(positions)
    ax.set_xticklabels(['HC\n(Healthy Controls)', 'PD\n(Parkinson\'s Disease)'],
                       fontsize=12, fontweight='bold')
    ax.set_ylabel(metric_name, fontsize=13, fontweight='bold')

    # Significance
    pval = stats_smg['pval']
    if pval < 0.001:
        sig = '***'
    elif pval < 0.01:
        sig = '**'
    elif pval < 0.05:
        sig = '*'
    else:
        sig = 'ns'

    y_max = max(np.max(hc_vals), np.max(pd_vals))
    y_min = min(np.min(hc_vals), np.min(pd_vals))
    y_range = y_max - y_min

    # Draw significance bracket
    bracket_y = y_max + 0.08 * y_range
    ax.plot([1, 2], [bracket_y, bracket_y], 'k-', linewidth=1.5)
    ax.plot([1, 1], [bracket_y - 0.02*y_range, bracket_y], 'k-', linewidth=1.5)
    ax.plot([2, 2], [bracket_y - 0.02*y_range, bracket_y], 'k-', linewidth=1.5)
    ax.text(1.5, bracket_y + 0.01*y_range, sig, ha='center', fontsize=16, fontweight='bold')

    # Add stats box
    stats_text = f"HC: {stats_smg['mean_hc']:.2f} ± {stats_smg['std_hc']:.2f}\n"
    stats_text += f"PD: {stats_smg['mean_pd']:.2f} ± {stats_smg['std_pd']:.2f}\n"
    stats_text += f"p = {pval:.4f}\n"
    stats_text += f"Cohen's d = {stats_smg['cohens_d']:+.2f}"

    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7, pad=0.8),
           family='monospace')

    ax.set_title(f'Shotgun Metagenomics (SMG)\nn={len(samples_smg)} samples',
                fontsize=13, fontweight='bold', pad=15)
    ax.grid(axis='y', alpha=0.3, linestyle=':')
    ax.set_ylim(y_min - 0.05*y_range, y_max + 0.15*y_range)

    # Overall title
    fig.suptitle(f'{metric_name}: PD vs HC Comparison\n{metric_desc}',
                fontsize=15, fontweight='bold', y=1.00)

    plt.tight_layout()

    # Save
    filename = f'alpha_diversity_{metric_key}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {filename}")
    plt.close()

print("\n" + "="*80)
print("INDIVIDUAL VISUALIZATIONS COMPLETE")
print("="*80)
print("\nCreated 4 visualizations:")
print("  • alpha_diversity_richness.png")
print("  • alpha_diversity_shannon.png")
print("  • alpha_diversity_simpson.png")
print("  • alpha_diversity_evenness.png")
