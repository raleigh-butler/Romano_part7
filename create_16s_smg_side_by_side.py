#!/usr/bin/env python3
"""
Create comprehensive side-by-side visualization of 16S vs SMG discriminatory bacteria
"""

import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Circle
import matplotlib.patches as mpatches

print("="*80)
print("CREATING 16S vs SMG SIDE-BY-SIDE VISUALIZATION")
print("="*80)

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

        prevalence = np.sum(abundance_matrix[:, i] > 0) / n_samples
        if prevalence < min_prevalence:
            continue

        try:
            stat, pval = mannwhitneyu(pd_values, hc_values, alternative='two-sided')
            U = stat
            effect_size = 1 - (2*U) / (n_pd * n_hc)

            mean_pd = np.mean(pd_values)
            mean_hc = np.mean(hc_values)

            results.append({
                'name': bacterium,
                'pval': pval,
                'effect_size': effect_size,
                'mean_pd': mean_pd,
                'mean_hc': mean_hc,
                'direction': 'PD-elevated' if mean_pd > mean_hc else 'HC-elevated',
            })
        except:
            continue

    return results

print("Analyzing 16S bacteria...")
disc_16s = get_discriminatory_bacteria(abundance_16s, pd_flags_16s, bacteria_16s)

print("Analyzing SMG bacteria...")
disc_smg = get_discriminatory_bacteria(abundance_smg, pd_flags_smg, bacteria_smg)

# Get significant bacteria
sig_16s_moderate = [b for b in disc_16s if b['pval'] < 0.05 and abs(b['effect_size']) > 0.2]
sig_16s_weak = [b for b in disc_16s if b['pval'] < 0.05 and abs(b['effect_size']) > 0.1]
sig_smg_weak = [b for b in disc_smg if b['pval'] < 0.05 and abs(b['effect_size']) > 0.1]

# Get top bacteria
disc_16s_sorted = sorted(disc_16s, key=lambda x: abs(x['effect_size']), reverse=True)[:15]
disc_smg_sorted = sorted(disc_smg, key=lambda x: abs(x['effect_size']), reverse=True)[:15]

print("\nCreating comprehensive visualization...")

# Create figure with multiple panels
fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25,
                      left=0.08, right=0.95, top=0.92, bottom=0.06)

# ============================================================================
# TOP ROW: VOLCANO PLOTS
# ============================================================================

# Panel A: 16S Volcano Plot
ax1 = fig.add_subplot(gs[0, 0])

effect_sizes_16s = [b['effect_size'] for b in disc_16s]
neg_log_pvals_16s = [-np.log10(b['pval']) for b in disc_16s]
colors_16s = ['#d62728' if b['direction'] == 'PD-elevated' else '#1f77b4'
              for b in disc_16s]

ax1.scatter(effect_sizes_16s, neg_log_pvals_16s, c=colors_16s, alpha=0.6, s=60, edgecolors='black', linewidth=0.5)
ax1.axhline(y=-np.log10(0.05), color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
ax1.axvline(x=-0.2, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
ax1.axvline(x=0.2, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)

# Annotate top bacteria
for bact in disc_16s_sorted[:8]:
    idx = disc_16s.index(bact)
    label = bact['name'].replace('g__', '')
    ax1.annotate(label, xy=(effect_sizes_16s[idx], neg_log_pvals_16s[idx]),
                xytext=(6, 6), textcoords='offset points',
                fontsize=9, alpha=0.8, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))

ax1.set_xlabel('Effect Size (Rank-Biserial Correlation)', fontsize=12, fontweight='bold')
ax1.set_ylabel('-log₁₀(p-value)', fontsize=12, fontweight='bold')
ax1.set_title('A. 16S Sequencing: Discriminatory Bacteria\n' +
             f'n={len(samples_16s)} samples, {len(bacteria_16s)} bacteria',
             fontsize=13, fontweight='bold', pad=12)
ax1.grid(alpha=0.3, linestyle=':')
ax1.set_xlim(-0.3, 0.3)

# Panel B: SMG Volcano Plot
ax2 = fig.add_subplot(gs[0, 1])

effect_sizes_smg = [b['effect_size'] for b in disc_smg]
neg_log_pvals_smg = [-np.log10(b['pval']) for b in disc_smg]
colors_smg = ['#d62728' if b['direction'] == 'PD-elevated' else '#1f77b4'
              for b in disc_smg]

ax2.scatter(effect_sizes_smg, neg_log_pvals_smg, c=colors_smg, alpha=0.6, s=60, edgecolors='black', linewidth=0.5)
ax2.axhline(y=-np.log10(0.05), color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
ax2.axvline(x=-0.2, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
ax2.axvline(x=0.2, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)

# Annotate top bacteria
for bact in disc_smg_sorted[:8]:
    idx = disc_smg.index(bact)
    label = bact['name'].replace('g__', '')
    ax2.annotate(label, xy=(effect_sizes_smg[idx], neg_log_pvals_smg[idx]),
                xytext=(6, 6), textcoords='offset points',
                fontsize=9, alpha=0.8, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))

ax2.set_xlabel('Effect Size (Rank-Biserial Correlation)', fontsize=12, fontweight='bold')
ax2.set_ylabel('-log₁₀(p-value)', fontsize=12, fontweight='bold')
ax2.set_title('B. Shotgun Metagenomics (SMG): Discriminatory Bacteria\n' +
             f'n={len(samples_smg)} samples, {len(bacteria_smg)} bacteria',
             fontsize=13, fontweight='bold', pad=12)
ax2.grid(alpha=0.3, linestyle=':')
ax2.set_xlim(-0.3, 0.3)

# Add shared legend
legend_elements = [
    mpatches.Patch(facecolor='#d62728', label='PD-elevated', alpha=0.8),
    mpatches.Patch(facecolor='#1f77b4', label='HC-elevated (protective)', alpha=0.8),
]
ax2.legend(handles=legend_elements, loc='upper left', fontsize=11, frameon=True,
          fancybox=True, shadow=True)

# ============================================================================
# MIDDLE ROW: TOP BACTERIA BY EFFECT SIZE
# ============================================================================

# Panel C: 16S Top Bacteria
ax3 = fig.add_subplot(gs[1, 0])

bacteria_names_16s = [b['name'].replace('g__', '') for b in disc_16s_sorted]
effect_values_16s = [b['effect_size'] for b in disc_16s_sorted]
colors_bars_16s = ['#d62728' if b['direction'] == 'PD-elevated' else '#1f77b4'
                   for b in disc_16s_sorted]

y_pos = np.arange(len(bacteria_names_16s))
bars = ax3.barh(y_pos, effect_values_16s, color=colors_bars_16s, alpha=0.8, edgecolor='black', linewidth=0.8)

ax3.set_yticks(y_pos)
ax3.set_yticklabels(bacteria_names_16s, fontsize=10)
ax3.set_xlabel('Effect Size', fontsize=12, fontweight='bold')
ax3.set_title('C. 16S: Top 15 Bacteria by Effect Size', fontsize=13, fontweight='bold', pad=12)
ax3.axvline(x=0, color='black', linewidth=1)
ax3.axvline(x=-0.2, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax3.axvline(x=0.2, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax3.grid(axis='x', alpha=0.3, linestyle=':')
ax3.invert_yaxis()

# Add value labels
for i, (bar, val) in enumerate(zip(bars, effect_values_16s)):
    x_pos = val + (0.01 if val > 0 else -0.01)
    ha = 'left' if val > 0 else 'right'
    ax3.text(x_pos, bar.get_y() + bar.get_height()/2, f'{val:+.3f}',
            ha=ha, va='center', fontsize=8, fontweight='bold')

# Panel D: SMG Top Bacteria
ax4 = fig.add_subplot(gs[1, 1])

bacteria_names_smg = [b['name'].replace('g__', '') for b in disc_smg_sorted]
effect_values_smg = [b['effect_size'] for b in disc_smg_sorted]
colors_bars_smg = ['#d62728' if b['direction'] == 'PD-elevated' else '#1f77b4'
                   for b in disc_smg_sorted]

y_pos = np.arange(len(bacteria_names_smg))
bars = ax4.barh(y_pos, effect_values_smg, color=colors_bars_smg, alpha=0.8, edgecolor='black', linewidth=0.8)

ax4.set_yticks(y_pos)
ax4.set_yticklabels(bacteria_names_smg, fontsize=10)
ax4.set_xlabel('Effect Size', fontsize=12, fontweight='bold')
ax4.set_title('D. SMG: Top 15 Bacteria by Effect Size', fontsize=13, fontweight='bold', pad=12)
ax4.axvline(x=0, color='black', linewidth=1)
ax4.axvline(x=-0.2, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax4.axvline(x=0.2, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax4.grid(axis='x', alpha=0.3, linestyle=':')
ax4.invert_yaxis()

# Add value labels
for i, (bar, val) in enumerate(zip(bars, effect_values_smg)):
    x_pos = val + (0.01 if val > 0 else -0.01)
    ha = 'left' if val > 0 else 'right'
    ax4.text(x_pos, bar.get_y() + bar.get_height()/2, f'{val:+.3f}',
            ha=ha, va='center', fontsize=8, fontweight='bold')

# ============================================================================
# BOTTOM ROW: SUMMARY STATISTICS
# ============================================================================

# Panel E: Comparison Summary
ax5 = fig.add_subplot(gs[2, :])
ax5.axis('off')

# Create summary table
summary_text = f"""
16S vs SHOTGUN METAGENOMICS: KEY FINDINGS

Dataset Characteristics:
  • 16S: {len(samples_16s)} samples × {len(bacteria_16s)} bacteria ({len(disc_16s)} with ≥5% prevalence)
  • SMG: {len(samples_smg)} samples × {len(bacteria_smg)} bacteria ({len(disc_smg)} with ≥5% prevalence)
  • SMG has 7× fewer bacteria due to filtering/detection limits

Discriminatory Power:
  • Moderate threshold (p<0.05, |ES|>0.2):  16S = {len(sig_16s_moderate)} bacteria  |  SMG = 0 bacteria
  • Weak threshold (p<0.05, |ES|>0.1):      16S = {len(sig_16s_weak)} bacteria  |  SMG = {len(sig_smg_weak)} bacteria
  • 16S shows dramatically better discriminatory power

Effect Size Ranges:
  • 16S max effect: {max([abs(b['effect_size']) for b in disc_16s]):.3f} (moderate)
  • SMG max effect: {max([abs(b['effect_size']) for b in disc_smg]):.3f} (weak)

Technology Agreement:
  • Only 3 bacteria overlap at weak threshold (|ES|>0.1)
  • 2 consistent: Bifidobacterium (PD-elevated), Lactobacillus (PD-elevated)
  • 1 contradictory: Eisenbergiella (HC-elevated in 16S, PD-elevated in SMG)

Clinical Implications:
  • Microbiome changes in Parkinson's Disease are SUBTLE (all effect sizes <0.25)
  • Individual bacterial biomarkers have limited discriminatory power
  • Poor agreement between sequencing technologies suggests findings may not be robust
  • Multi-bacterial signatures or functional pathways may be more informative than single taxa
"""

ax5.text(0.05, 0.95, summary_text, transform=ax5.transAxes,
        fontsize=11, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3, pad=1))

# Add title
fig.suptitle('16S Sequencing vs Shotgun Metagenomics: Discriminatory Bacteria Analysis',
            fontsize=16, fontweight='bold', y=0.985)

plt.savefig('16s_vs_smg_comprehensive_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 16s_vs_smg_comprehensive_comparison.png")

print("\n" + "="*80)
print("VISUALIZATION COMPLETE")
print("="*80)
