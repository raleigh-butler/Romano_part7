#!/usr:bin/env python3
"""
Pairwise Bacterial Comparison Analysis
Addresses supervisor's comment:
1. Identify "Significant/Informative" bacteria (discriminate PD vs HC)
2. For each pair of significant bacteria, determine:
   - A < B (A less abundant than B)
   - A ~ B (A comparable to B)
   - A > B (A more abundant than B)

Uses Mann-Whitney U test and effect sizes to identify informative bacteria,
then analyzes their relative abundance relationships.
"""

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
import matplotlib.pyplot as plt
import seaborn as sns

print("="*70)
print("PAIRWISE BACTERIAL COMPARISON ANALYSIS")
print("Informative Bacteria & Relative Abundance Relationships")
print("="*70)

print("\nLoading NO_WEIS top performers dataset...")
input_file = 'romano_2025_16s_top_performers_NO_WEIS.tsv'

with open(input_file, 'r') as f:
    lines = f.readlines()

header = lines[0].strip().split('\t')
bacterial_names = header[3:]

samples = []
pd_flags = []
abundance_matrix = []

for line in lines[1:]:
    fields = line.strip().split('\t')
    if len(fields) < len(header):
        continue
    samples.append(fields[0])
    pd_flags.append(int(fields[2]))
    abundances = [float(x) if x else 0.0 for x in fields[3:]]
    abundance_matrix.append(abundances)

abundance_matrix = np.array(abundance_matrix)
pd_flags = np.array(pd_flags)

print(f"Loaded {len(samples)} samples × {len(bacterial_names)} bacteria")

print("\n" + "="*70)
print("STEP 1: IDENTIFY SIGNIFICANT/INFORMATIVE BACTERIA")
print("="*70)
print("Method: Mann-Whitney U test (PD vs HC) + Effect Size")

pd_mask = pd_flags == 1
hc_mask = pd_flags == 0

n_pd = np.sum(pd_mask)
n_hc = np.sum(hc_mask)

print(f"PD samples: {n_pd}")
print(f"HC samples: {n_hc}")

# Test each bacterium
informative_bacteria = []

for i, bacterium in enumerate(bacterial_names):
    pd_values = abundance_matrix[pd_mask, i]
    hc_values = abundance_matrix[hc_mask, i]

    # Skip if too sparse (present in <5% of samples)
    prevalence = np.sum(abundance_matrix[:, i] > 0) / len(samples)
    if prevalence < 0.05:
        continue

    # Mann-Whitney U test
    try:
        stat, pval = mannwhitneyu(pd_values, hc_values, alternative='two-sided')

        # Calculate effect size (rank-biserial correlation)
        U = stat
        effect_size = 1 - (2*U) / (n_pd * n_hc)  # Ranges from -1 to 1

        # Mean abundances
        mean_pd = np.mean(pd_values)
        mean_hc = np.mean(hc_values)

        # Fold change
        fold_change = mean_pd / (mean_hc + 1e-10)

        if pval < 0.05 and abs(effect_size) > 0.2:  # Significant and moderate effect
            informative_bacteria.append({
                'name': bacterium,
                'pval': pval,
                'effect_size': effect_size,
                'mean_pd': mean_pd,
                'mean_hc': mean_hc,
                'fold_change': fold_change,
                'direction': 'PD-elevated' if mean_pd > mean_hc else 'HC-elevated',
                'index': i
            })
    except:
        continue

# Sort by absolute effect size
informative_bacteria.sort(key=lambda x: abs(x['effect_size']), reverse=True)

print(f"\nIdentified {len(informative_bacteria)} significant/informative bacteria")
print(f"(p < 0.05, |effect size| > 0.2, prevalence ≥ 5%)")

print("\nTop 20 Most Informative Bacteria:")
for i, bact in enumerate(informative_bacteria[:20]):
    print(f"{i+1:2d}. {bact['name']:40s} Effect={bact['effect_size']:+.3f} "
          f"p={bact['pval']:.2e} {bact['direction']}")

print("\n" + "="*70)
print("STEP 2: PAIRWISE COMPARISONS OF INFORMATIVE BACTERIA")
print("="*70)
print("For each pair, determine: A < B, A ~ B, or A > B")
print("Using Wilcoxon signed-rank test for paired comparisons")

# Take top 30 most informative bacteria for pairwise analysis
top_n = min(30, len(informative_bacteria))
top_bacteria = informative_bacteria[:top_n]

print(f"\nAnalyzing all pairs from top {top_n} informative bacteria")
print(f"Total pairs to analyze: {top_n * (top_n - 1) // 2}")

# Create pairwise comparison matrix
comparison_matrix = np.zeros((top_n, top_n), dtype=int)
# 0 = not compared (diagonal)
# 1 = A < B (A significantly less abundant than B)
# 2 = A ~ B (A comparable to B, not significantly different)
# 3 = A > B (A significantly more abundant than B)

pairwise_results = []

for i in range(top_n):
    for j in range(i + 1, top_n):
        bact_a = top_bacteria[i]
        bact_b = top_bacteria[j]

        # Get abundance values
        abundance_a = abundance_matrix[:, bact_a['index']]
        abundance_b = abundance_matrix[:, bact_b['index']]

        # Paired comparison (for each sample, is A < B or A > B?)
        # Using Wilcoxon signed-rank test
        try:
            stat, pval = wilcoxon(abundance_a, abundance_b, alternative='two-sided')

            mean_a = np.mean(abundance_a)
            mean_b = np.mean(abundance_b)

            if pval < 0.05:
                if mean_a < mean_b:
                    relationship = 'A < B'
                    comparison_matrix[i, j] = 1
                    comparison_matrix[j, i] = 3  # B > A
                else:
                    relationship = 'A > B'
                    comparison_matrix[i, j] = 3
                    comparison_matrix[j, i] = 1  # B < A
            else:
                relationship = 'A ~ B'
                comparison_matrix[i, j] = 2
                comparison_matrix[j, i] = 2

            pairwise_results.append({
                'bacterium_a': bact_a['name'],
                'bacterium_b': bact_b['name'],
                'relationship': relationship,
                'pval': pval,
                'mean_a': mean_a,
                'mean_b': mean_b,
                'ratio': mean_a / (mean_b + 1e-10)
            })
        except:
            # Can't test (e.g., identical values)
            comparison_matrix[i, j] = 2
            comparison_matrix[j, i] = 2

print(f"Completed {len(pairwise_results)} pairwise comparisons")

# Count relationships
n_less = np.sum(comparison_matrix == 1)
n_comparable = np.sum(comparison_matrix == 2)
n_greater = np.sum(comparison_matrix == 3)

print(f"\nRelationship distribution:")
print(f"  A < B (significantly less): {n_less}")
print(f"  A ~ B (comparable):         {n_comparable}")
print(f"  A > B (significantly more): {n_greater}")

print("\n" + "="*70)
print("STEP 3: VISUALIZE PAIRWISE COMPARISON MATRIX")
print("="*70)

# Create heatmap
fig, ax = plt.subplots(figsize=(18, 16))

# Color map: white=diagonal, blue=A<B, gray=A~B, red=A>B
cmap = ['white', 'blue', 'gray', 'red']
from matplotlib.colors import ListedColormap
custom_cmap = ListedColormap(cmap)

# Plot
im = ax.imshow(comparison_matrix, cmap=custom_cmap, vmin=0, vmax=3,
              aspect='auto', interpolation='nearest')

# Set ticks
bacteria_labels = [b['name'].replace('g__', '') for b in top_bacteria]
ax.set_xticks(np.arange(top_n))
ax.set_yticks(np.arange(top_n))
ax.set_xticklabels(bacteria_labels, rotation=90, ha='right', fontsize=9)
ax.set_yticklabels(bacteria_labels, fontsize=9)

# Add gridlines
ax.set_xticks(np.arange(top_n + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(top_n + 1) - 0.5, minor=True)
ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5)

ax.set_title(f'Pairwise Bacterial Abundance Relationships\n' +
            f'Top {top_n} Most Informative Bacteria (PD vs HC)',
            fontsize=14, fontweight='bold', pad=15)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='blue', label='Row < Column (significantly less abundant)'),
    Patch(facecolor='gray', label='Row ~ Column (comparable, not significant)'),
    Patch(facecolor='red', label='Row > Column (significantly more abundant)')
]
ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1),
         fontsize=10, frameon=True)

plt.tight_layout()
plt.savefig('pairwise_bacteria_comparison_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: pairwise_bacteria_comparison_matrix.png")

print("\n" + "="*70)
print("STEP 4: IDENTIFY INTERESTING PATTERNS")
print("="*70)

# Find bacteria that are consistently high or low
row_sums = np.sum(comparison_matrix == 3, axis=1)  # Count how many times bacteria is >
col_sums = np.sum(comparison_matrix == 1, axis=0)  # Count how many times bacteria is <

print("\nBacteria with highest overall abundance (frequently > others):")
high_abundance_idx = np.argsort(row_sums)[::-1][:10]
for idx in high_abundance_idx:
    bact = top_bacteria[idx]
    n_greater = row_sums[idx]
    print(f"  {bact['name']:40s} > {n_greater}/{top_n-1} others ({bact['direction']})")

print("\nBacteria with lowest overall abundance (frequently < others):")
low_abundance_idx = np.argsort(col_sums)[::-1][:10]
for idx in low_abundance_idx:
    bact = top_bacteria[idx]
    n_less = col_sums[idx]
    print(f"  {bact['name']:40s} < {n_less}/{top_n-1} others ({bact['direction']})")

# Save detailed pairwise results
print("\n" + "="*70)
print("SAVING DETAILED PAIRWISE RESULTS")
print("="*70)

output_file = 'pairwise_bacteria_relationships.txt'
with open(output_file, 'w') as f:
    f.write("PAIRWISE BACTERIAL ABUNDANCE RELATIONSHIPS\n")
    f.write("="*70 + "\n\n")

    f.write(f"Informative Bacteria Identified: {len(informative_bacteria)}\n")
    f.write(f"Top {top_n} analyzed for pairwise comparisons\n\n")

    f.write("INFORMATIVE BACTERIA (sorted by effect size):\n")
    f.write("-"*70 + "\n")
    for i, bact in enumerate(top_bacteria):
        f.write(f"{i+1:2d}. {bact['name']:40s} Effect={bact['effect_size']:+.3f} "
               f"p={bact['pval']:.2e}\n")
        f.write(f"    Mean PD: {bact['mean_pd']:.6f}, Mean HC: {bact['mean_hc']:.6f}\n")
        f.write(f"    {bact['direction']}\n\n")

    f.write("\n" + "="*70 + "\n")
    f.write("PAIRWISE RELATIONSHIPS (A vs B)\n")
    f.write("="*70 + "\n\n")

    # Sort by significance
    pairwise_results.sort(key=lambda x: x['pval'])

    f.write("Format: Bacterium A | Bacterium B | Relationship | p-value | Ratio A/B\n\n")

    for result in pairwise_results[:100]:  # Top 100 most significant
        f.write(f"{result['bacterium_a']:40s} | ")
        f.write(f"{result['bacterium_b']:40s} | ")
        f.write(f"{result['relationship']:6s} | ")
        f.write(f"{result['pval']:.2e} | ")
        f.write(f"{result['ratio']:.3f}\n")

print(f"✓ Saved: {output_file}")

print("\n" + "="*70)
print("PAIRWISE COMPARISON ANALYSIS COMPLETE")
print("="*70)
print("\nOutput files:")
print("  1. pairwise_bacteria_comparison_matrix.png")
print("  2. pairwise_bacteria_relationships.txt")
print(f"\nKey Findings:")
print(f"  • {len(informative_bacteria)} bacteria significantly discriminate PD vs HC")
print(f"  • {n_less} pairwise relationships show A < B")
print(f"  • {n_comparable} pairwise relationships show A ~ B")
print(f"  • {n_greater} pairwise relationships show A > B")
