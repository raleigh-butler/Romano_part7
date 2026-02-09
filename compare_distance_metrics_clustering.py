#!/usr/bin/env python3
"""
Compare Multiple Distance Metrics for Microbiome Clustering
Implements supervisor's suggestions:
1. Bray-Curtis dissimilarity (abundance-weighted)
2. Aitchison distance (compositional data)
3. Probability Jaccard (abundance-sensitive Jaccard)
4. Original Jaccard (binary) for comparison

Tests noise immunity and resolution of each metric.
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

print("="*70)
print("MULTI-METRIC DISTANCE COMPARISON ANALYSIS")
print("="*70)

print("\nLoading NO_WEIS top performers dataset...")
input_file = 'romano_2025_16s_top_performers_NO_WEIS.tsv'

with open(input_file, 'r') as f:
    lines = f.readlines()

header = lines[0].strip().split('\t')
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

print(f"Loaded {len(samples)} samples")
print(f"Features: {abundance_matrix.shape[1]} bacterial genera")

# Binary occurrence matrix
occurrence_matrix = (abundance_matrix > 0).astype(int)

print("\n" + "="*70)
print("DISTANCE METRIC 1: Jaccard Distance (Binary)")
print("="*70)
print("Method: Binary presence/absence")
print("Formula: 1 - (intersection / union)")

jaccard_distances = pdist(occurrence_matrix, metric='jaccard')
print(f"Calculated {len(jaccard_distances)} pairwise distances")
print(f"Mean distance: {np.mean(jaccard_distances):.4f}")
print(f"Std distance: {np.std(jaccard_distances):.4f}")
print(f"Range: [{np.min(jaccard_distances):.4f}, {np.max(jaccard_distances):.4f}]")

print("\n" + "="*70)
print("DISTANCE METRIC 2: Bray-Curtis Dissimilarity (Abundance-Weighted)")
print("="*70)
print("Method: Considers relative abundances")
print("Formula: Σ|A_i - B_i| / Σ(A_i + B_i)")

braycurtis_distances = pdist(abundance_matrix, metric='braycurtis')
print(f"Calculated {len(braycurtis_distances)} pairwise distances")
print(f"Mean distance: {np.mean(braycurtis_distances):.4f}")
print(f"Std distance: {np.std(braycurtis_distances):.4f}")
print(f"Range: [{np.min(braycurtis_distances):.4f}, {np.max(braycurtis_distances):.4f}]")

print("\n" + "="*70)
print("DISTANCE METRIC 3: Aitchison Distance (Compositional)")
print("="*70)
print("Method: CLR transformation + Euclidean distance")
print("Appropriate for compositional (relative abundance) data")

# CLR transformation
def clr_transform(matrix, pseudocount=1e-6):
    """Centered Log-Ratio transformation"""
    # Add pseudocount to avoid log(0)
    matrix_pseudo = matrix + pseudocount
    # Calculate geometric mean for each sample
    geom_mean = np.exp(np.mean(np.log(matrix_pseudo), axis=1, keepdims=True))
    # CLR = log(x / geometric_mean)
    clr_matrix = np.log(matrix_pseudo / geom_mean)
    return clr_matrix

clr_abundance = clr_transform(abundance_matrix)
aitchison_distances = pdist(clr_abundance, metric='euclidean')
print(f"Calculated {len(aitchison_distances)} pairwise distances")
print(f"Mean distance: {np.mean(aitchison_distances):.4f}")
print(f"Std distance: {np.std(aitchison_distances):.4f}")
print(f"Range: [{np.min(aitchison_distances):.4f}, {np.max(aitchison_distances):.4f}]")

print("\n" + "="*70)
print("DISTANCE METRIC 4: Probability Jaccard (Abundance-Sensitive)")
print("="*70)
print("Method: Generalization of Jaccard for continuous values")
print("Formula: 1 - (Σ min(A_i, B_i) / Σ max(A_i, B_i))")

def probability_jaccard(u, v):
    """
    Probability Jaccard distance (generalized Jaccard for abundances)
    Also known as Ruzicka distance
    """
    numerator = np.sum(np.minimum(u, v))
    denominator = np.sum(np.maximum(u, v))
    if denominator == 0:
        return 1.0  # Maximum distance if both vectors are zero
    return 1.0 - (numerator / denominator)

prob_jaccard_distances = pdist(abundance_matrix, metric=probability_jaccard)
print(f"Calculated {len(prob_jaccard_distances)} pairwise distances")
print(f"Mean distance: {np.mean(prob_jaccard_distances):.4f}")
print(f"Std distance: {np.std(prob_jaccard_distances):.4f}")
print(f"Range: [{np.min(prob_jaccard_distances):.4f}, {np.max(prob_jaccard_distances):.4f}]")

print("\n" + "="*70)
print("NOISE SENSITIVITY ANALYSIS")
print("="*70)
print("Testing: What happens when we randomly perturb 10% of bacteria?")

# Test noise sensitivity
np.random.seed(42)
test_sample_idx = 0
original_sample = abundance_matrix[test_sample_idx].copy()

# Create perturbed version (drop 10% of present bacteria)
perturbed_sample = original_sample.copy()
present_bacteria = np.where(original_sample > 0)[0]
n_to_drop = max(1, int(len(present_bacteria) * 0.1))
drop_indices = np.random.choice(present_bacteria, size=n_to_drop, replace=False)
perturbed_sample[drop_indices] = 0

# Calculate distance changes
def calc_distance(metric_func, sample1, sample2):
    if metric_func == 'jaccard':
        s1_binary = (sample1 > 0).astype(int)
        s2_binary = (sample2 > 0).astype(int)
        intersection = np.sum(s1_binary & s2_binary)
        union = np.sum(s1_binary | s2_binary)
        return 1.0 - (intersection / union) if union > 0 else 0.0
    elif metric_func == 'braycurtis':
        return np.sum(np.abs(sample1 - sample2)) / np.sum(sample1 + sample2) if np.sum(sample1 + sample2) > 0 else 0.0
    elif metric_func == 'prob_jaccard':
        return probability_jaccard(sample1, sample2)
    elif metric_func == 'aitchison':
        clr1 = clr_transform(sample1.reshape(1, -1))[0]
        clr2 = clr_transform(sample2.reshape(1, -1))[0]
        return np.sqrt(np.sum((clr1 - clr2)**2))

print(f"\nOriginal sample has {len(present_bacteria)} bacteria present")
print(f"Dropped {n_to_drop} bacteria (10% perturbation)")
print("\nDistance change due to 10% perturbation:")
print(f"  Jaccard:          {calc_distance('jaccard', original_sample, perturbed_sample):.4f}")
print(f"  Bray-Curtis:      {calc_distance('braycurtis', original_sample, perturbed_sample):.4f}")
print(f"  Prob. Jaccard:    {calc_distance('prob_jaccard', original_sample, perturbed_sample):.4f}")
print(f"  Aitchison:        {calc_distance('aitchison', original_sample, perturbed_sample):.4f}")

print("\n" + "="*70)
print("CLUSTERING COMPARISON ACROSS METRICS")
print("="*70)

# Cluster with each metric
clustering_results = {}

for metric_name, distances in [
    ('Jaccard', jaccard_distances),
    ('Bray-Curtis', braycurtis_distances),
    ('Aitchison', aitchison_distances),
    ('Prob_Jaccard', prob_jaccard_distances)
]:
    print(f"\nClustering with {metric_name}...")
    linkage_matrix = linkage(distances, method='ward')
    clusters_8 = fcluster(linkage_matrix, 8, criterion='maxclust')

    # Calculate cluster statistics
    cluster_stats = []
    for i in range(1, 9):
        mask = clusters_8 == i
        pd_count = np.sum(pd_flags[mask])
        total = np.sum(mask)
        pd_pct = 100 * pd_count / total if total > 0 else 0
        cluster_stats.append({
            'cluster': i,
            'size': total,
            'pd_pct': pd_pct,
            'pd_count': pd_count
        })

    clustering_results[metric_name] = {
        'clusters': clusters_8,
        'stats': cluster_stats,
        'distances': distances
    }

    # Print cluster composition
    print(f"  Cluster PD percentages: ", end='')
    pd_pcts = [s['pd_pct'] for s in cluster_stats]
    print(f"Min={min(pd_pcts):.1f}%, Max={max(pd_pcts):.1f}%, Range={max(pd_pcts)-min(pd_pcts):.1f}%")

    # Find protective and high-risk clusters
    protective = [s for s in cluster_stats if s['pd_pct'] < 10]
    high_risk = [s for s in cluster_stats if s['pd_pct'] > 80]
    print(f"  Protective clusters (<10% PD): {len(protective)}")
    print(f"  High-risk clusters (>80% PD): {len(high_risk)}")

print("\n" + "="*70)
print("2D t-SNE VISUALIZATION COMPARISON")
print("="*70)

# Create comparison visualization
fig, axes = plt.subplots(2, 2, figsize=(24, 22))
axes = axes.flatten()

for idx, (metric_name, distances) in enumerate([
    ('Jaccard (Binary)', jaccard_distances),
    ('Bray-Curtis (Abundance)', braycurtis_distances),
    ('Aitchison (Compositional)', aitchison_distances),
    ('Probability Jaccard', prob_jaccard_distances)
]):
    print(f"\nComputing t-SNE for {metric_name}...")

    # t-SNE
    distance_matrix = squareform(distances)
    tsne = TSNE(n_components=2, metric='precomputed', init='random',
               random_state=42, perplexity=30)
    embedded = tsne.fit_transform(distance_matrix)

    # Get clusters for this metric
    metric_key = metric_name.split()[0].replace('(', '').replace(')', '')
    if metric_key == 'Probability':
        metric_key = 'Prob_Jaccard'
    clusters = clustering_results[metric_key]['clusters']

    # Plot
    ax = axes[idx]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    cluster_colors = {i+1: colors[i] for i in range(8)}

    for i in range(1, 9):
        mask = clusters == i
        ax.scatter(embedded[mask, 0], embedded[mask, 1],
                  c=[cluster_colors[i]], s=40, alpha=0.7,
                  edgecolors='black', linewidth=0.3)

        # Add centroid
        centroid_x = np.mean(embedded[mask, 0])
        centroid_y = np.mean(embedded[mask, 1])
        ax.scatter(centroid_x, centroid_y, c='red', s=400, marker='*',
                  edgecolors='black', linewidth=2, zorder=5)
        ax.text(centroid_x, centroid_y, str(i), fontsize=10, fontweight='bold',
               ha='center', va='center', color='white', zorder=6)

    # Get stats for this metric
    stats = clustering_results[metric_key]['stats']
    pd_pcts = [s['pd_pct'] for s in stats]

    ax.set_title(f'{metric_name}\n'
                f'Range: {min(pd_pcts):.1f}% - {max(pd_pcts):.1f}% PD',
                fontsize=14, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)

plt.suptitle('Distance Metric Comparison: Microbiome Clustering\n' +
            'NO_WEIS Top Performers (1,290 samples)',
            fontsize=18, fontweight='bold', y=0.995)

plt.tight_layout()
plt.savefig('distance_metrics_comparison_clustering.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: distance_metrics_comparison_clustering.png")

# Create detailed comparison table
print("\n" + "="*70)
print("DETAILED CLUSTER COMPARISON")
print("="*70)

comparison_file = 'distance_metrics_cluster_comparison.txt'
with open(comparison_file, 'w') as f:
    f.write("DISTANCE METRICS COMPARISON - CLUSTER STATISTICS\n")
    f.write("="*70 + "\n\n")

    for metric_name, result in clustering_results.items():
        f.write(f"\n{metric_name} Distance:\n")
        f.write("-"*70 + "\n")
        stats = result['stats']
        stats_sorted = sorted(stats, key=lambda x: x['pd_pct'])

        for s in stats_sorted:
            f.write(f"  Cluster {s['cluster']}: {s['size']:3d} samples, "
                   f"{s['pd_count']:3d} PD ({s['pd_pct']:5.1f}%)\n")

        pd_pcts = [s['pd_pct'] for s in stats]
        f.write(f"\n  Summary:\n")
        f.write(f"    PD% Range: {min(pd_pcts):.1f}% - {max(pd_pcts):.1f}%\n")
        f.write(f"    PD% Spread: {max(pd_pcts) - min(pd_pcts):.1f}%\n")

        protective = [s for s in stats if s['pd_pct'] < 10]
        high_risk = [s for s in stats if s['pd_pct'] > 80]
        f.write(f"    Protective clusters (<10% PD): {len(protective)}\n")
        f.write(f"    High-risk clusters (>80% PD): {len(high_risk)}\n")

print(f"✓ Saved: {comparison_file}")

# Distance correlation analysis
print("\n" + "="*70)
print("DISTANCE METRIC CORRELATION ANALYSIS")
print("="*70)
print("How well do different distance metrics agree?\n")

from scipy.stats import spearmanr

distance_dict = {
    'Jaccard': jaccard_distances,
    'Bray-Curtis': braycurtis_distances,
    'Aitchison': aitchison_distances,
    'Prob_Jaccard': prob_jaccard_distances
}

correlation_matrix = np.zeros((4, 4))
metric_names = list(distance_dict.keys())

for i, metric1 in enumerate(metric_names):
    for j, metric2 in enumerate(metric_names):
        if i <= j:
            corr, _ = spearmanr(distance_dict[metric1], distance_dict[metric2])
            correlation_matrix[i, j] = corr
            correlation_matrix[j, i] = corr
            if i < j:
                print(f"{metric1:15s} vs {metric2:15s}: r = {corr:.4f}")

# Save correlation matrix visualization
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(correlation_matrix, cmap='RdYlGn', vmin=0, vmax=1)

ax.set_xticks(np.arange(4))
ax.set_yticks(np.arange(4))
ax.set_xticklabels(metric_names, rotation=45, ha='right')
ax.set_yticklabels(metric_names)

# Add correlation values
for i in range(4):
    for j in range(4):
        text = ax.text(j, i, f'{correlation_matrix[i, j]:.3f}',
                      ha="center", va="center", color="black", fontsize=12, fontweight='bold')

ax.set_title('Distance Metric Correlation Matrix\n(Spearman Rank Correlation)',
            fontsize=14, fontweight='bold', pad=15)
plt.colorbar(im, ax=ax, label='Correlation Coefficient')
plt.tight_layout()
plt.savefig('distance_metrics_correlation.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: distance_metrics_correlation.png")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
print("\nOutput files:")
print("  1. distance_metrics_comparison_clustering.png")
print("  2. distance_metrics_cluster_comparison.txt")
print("  3. distance_metrics_correlation.png")
print("\nNext: Run bacterial clustering analysis")
