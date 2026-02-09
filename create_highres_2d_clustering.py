#!/usr/bin/env python3
"""
Create 2D High-Resolution Clustering Visualization
Shows 15 clusters to reveal sub-structure within original 8 clusters
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

print("Loading cluster assignments and re-clustering at higher resolution...")

# Load the original 2D embeddings and data
input_file = 'sample_cluster_assignments_NO_WEIS.tsv'

samples = []
studies = []
pd_flags = []
clusters_8 = []
tsne_x = []
tsne_y = []

with open(input_file, 'r') as f:
    header = f.readline()
    for line in f:
        fields = line.strip().split('\t')
        samples.append(fields[0])
        studies.append(fields[1])
        pd_flags.append(int(fields[2]))
        clusters_8.append(int(fields[3]))
        tsne_x.append(float(fields[5]))
        tsne_y.append(float(fields[6]))

pd_flags = np.array(pd_flags)
clusters_8 = np.array(clusters_8)
tsne_x = np.array(tsne_x)
tsne_y = np.array(tsne_y)

# Reload data for 15-cluster analysis
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster

input_file2 = 'romano_2025_16s_top_performers_NO_WEIS.tsv'
with open(input_file2, 'r') as f:
    lines = f.readlines()

abundance_matrix = []
for line in lines[1:]:
    fields = line.strip().split('\t')
    if len(fields) < 10:
        continue
    abundances = [float(x) if x else 0.0 for x in fields[3:]]
    abundance_matrix.append(abundances)

abundance_matrix = np.array(abundance_matrix)
occurrence_matrix = (abundance_matrix > 0).astype(int)
jaccard_distances = pdist(occurrence_matrix, metric='jaccard')
linkage_matrix = linkage(jaccard_distances, method='ward')

# Create 15 clusters
clusters_15 = fcluster(linkage_matrix, 15, criterion='maxclust')

print(f"Created {len(np.unique(clusters_15))} high-resolution clusters")

# Calculate cluster stats
cluster_stats_15 = []
for i in range(1, 16):
    mask = clusters_15 == i
    cluster_size = np.sum(mask)
    cluster_pd = np.sum(pd_flags[mask])
    cluster_hc = cluster_size - cluster_pd
    pd_pct = 100 * cluster_pd / cluster_size if cluster_size > 0 else 0

    if pd_pct == 0:
        interpretation = "Protective"
    elif pd_pct < 40:
        interpretation = "Health-leaning"
    elif pd_pct < 55:
        interpretation = "Neutral"
    elif pd_pct < 70:
        interpretation = "Mild PD"
    elif pd_pct < 80:
        interpretation = "PD-associated"
    else:
        interpretation = "Strong PD"

    cluster_stats_15.append({
        'id': i,
        'size': cluster_size,
        'pd': cluster_pd,
        'hc': cluster_hc,
        'pd_pct': pd_pct,
        'interpretation': interpretation
    })

cluster_stats_15.sort(key=lambda x: x['pd_pct'])

# Create figure with 2 subplots
fig, axes = plt.subplots(1, 2, figsize=(28, 12))

# LEFT: 8 clusters (original)
ax1 = axes[0]
colors_8 = plt.cm.tab10(np.linspace(0, 1, 10))
cluster_colors_8 = {i+1: colors_8[i] for i in range(8)}

for i in range(1, 9):
    mask = clusters_8 == i
    ax1.scatter(tsne_x[mask], tsne_y[mask],
               c=[cluster_colors_8[i]], s=60, alpha=0.7,
               edgecolors='black', linewidth=0.5)

# Add centroids for 8 clusters
for i in range(1, 9):
    mask = clusters_8 == i
    centroid_x = np.mean(tsne_x[mask])
    centroid_y = np.mean(tsne_y[mask])
    ax1.scatter(centroid_x, centroid_y, c='red', s=700, marker='*',
               edgecolors='black', linewidth=2.5, zorder=5)
    ax1.text(centroid_x, centroid_y, str(i), fontsize=14, fontweight='bold',
            ha='center', va='center', color='white', zorder=6)

ax1.set_xlabel('t-SNE Dimension 1', fontsize=14, fontweight='bold')
ax1.set_ylabel('t-SNE Dimension 2', fontsize=14, fontweight='bold')
ax1.set_title('Original Resolution: 8 Clusters', fontsize=16, fontweight='bold', pad=15)
ax1.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)

# RIGHT: 15 clusters (high resolution)
ax2 = axes[1]
colors_15 = plt.cm.turbo(np.linspace(0, 1, 15))
cluster_colors_15 = {i+1: colors_15[i] for i in range(15)}

for i in range(1, 16):
    mask = clusters_15 == i
    ax2.scatter(tsne_x[mask], tsne_y[mask],
               c=[cluster_colors_15[i]], s=60, alpha=0.7,
               edgecolors='black', linewidth=0.5)

# Add centroids for 15 clusters
for i in range(1, 16):
    mask = clusters_15 == i
    if np.sum(mask) > 0:
        centroid_x = np.mean(tsne_x[mask])
        centroid_y = np.mean(tsne_y[mask])
        ax2.scatter(centroid_x, centroid_y, c='red', s=500, marker='*',
                   edgecolors='black', linewidth=2, zorder=5)
        ax2.text(centroid_x, centroid_y, str(i), fontsize=11, fontweight='bold',
                ha='center', va='center', color='white', zorder=6)

ax2.set_xlabel('t-SNE Dimension 1', fontsize=14, fontweight='bold')
ax2.set_ylabel('t-SNE Dimension 2', fontsize=14, fontweight='bold')
ax2.set_title('High Resolution: 15 Clusters\n(Reveals sub-structure)', fontsize=16, fontweight='bold', pad=15)
ax2.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)

plt.suptitle('Clustering Resolution Comparison: NO_WEIS Top Performers',
            fontsize=20, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig('microbiome_clustering_resolution_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: microbiome_clustering_resolution_comparison.png")

# Create standalone 15-cluster plot with legend
fig2, ax = plt.subplots(figsize=(26, 14))

for i in range(1, 16):
    mask = clusters_15 == i
    ax.scatter(tsne_x[mask], tsne_y[mask],
              c=[cluster_colors_15[i]], s=65, alpha=0.7,
              edgecolors='black', linewidth=0.5)

# Add centroids
for i in range(1, 16):
    mask = clusters_15 == i
    if np.sum(mask) > 0:
        centroid_x = np.mean(tsne_x[mask])
        centroid_y = np.mean(tsne_y[mask])
        ax.scatter(centroid_x, centroid_y, c='red', s=600, marker='*',
                  edgecolors='black', linewidth=2.5, zorder=5)
        ax.text(centroid_x, centroid_y, str(i), fontsize=12, fontweight='bold',
               ha='center', va='center', color='white', zorder=6)

ax.set_xlabel('t-SNE Dimension 1', fontsize=16, fontweight='bold')
ax.set_ylabel('t-SNE Dimension 2', fontsize=16, fontweight='bold')
ax.set_title('High-Resolution Microbiome Clustering (n=15 clusters)\nReveals Sub-Structure Within Original Clusters',
            fontsize=20, fontweight='bold', pad=20)
ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)

# Create detailed legend
legend_elements = []
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='═══════════════════════════════════'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='CLUSTER COMPOSITION (sorted by PD %)'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='═══════════════════════════════════'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none', label=''))

for stat in cluster_stats_15:
    cluster_id = stat['id']
    color = cluster_colors_15[cluster_id]

    label_line1 = f"Cluster {cluster_id}: {stat['size']} samples"
    label_line2 = f"  {stat['pd']} PD ({stat['pd_pct']:.1f}%), {stat['hc']} HC"
    label_line3 = f"  → {stat['interpretation']}"

    legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                 markerfacecolor=color, markeredgecolor='black',
                                 markersize=13, linestyle='none',
                                 label=label_line1))
    legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                                 label=label_line2))
    legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                                 label=label_line3))
    legend_elements.append(Line2D([0], [0], marker='none', linestyle='none', label=''))

legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='───────────────────────────────────'))
legend_elements.append(Line2D([0], [0], marker='*', color='red',
                             markeredgecolor='black', markersize=20,
                             linestyle='none', markeredgewidth=1.5,
                             label='★ = Cluster Centroid'))

ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.02, 0.5),
         fontsize=10, frameon=True, fancybox=True, shadow=True,
         title='LEGEND', title_fontsize=13)

plt.tight_layout()
plt.savefig('microbiome_clustering_15clusters_detailed.png', dpi=300, bbox_inches='tight')
print("✓ Saved: microbiome_clustering_15clusters_detailed.png")

# Create summary
summary_file = 'highres_clustering_summary.txt'
with open(summary_file, 'w') as f:
    f.write("HIGH-RESOLUTION CLUSTERING ANALYSIS (15 clusters)\n")
    f.write("="*70 + "\n\n")

    f.write("CLUSTER DETAILS (sorted by PD enrichment):\n")
    f.write("-"*70 + "\n\n")

    for stat in cluster_stats_15:
        f.write(f"Cluster {stat['id']}: {stat['size']} samples\n")
        f.write(f"  {stat['pd']} PD ({stat['pd_pct']:.1f}%), {stat['hc']} HC\n")
        f.write(f"  Interpretation: {stat['interpretation']}\n\n")

    f.write("="*70 + "\n")
    f.write("KEY FINDINGS:\n")
    f.write("-"*70 + "\n")

    # Find extreme clusters
    protective_clusters = [s for s in cluster_stats_15 if s['pd_pct'] == 0]
    strong_pd_clusters = [s for s in cluster_stats_15 if s['pd_pct'] >= 80]

    f.write(f"• Protective clusters (0% PD): {len(protective_clusters)}\n")
    for c in protective_clusters:
        f.write(f"  - Cluster {c['id']}: {c['size']} samples\n")

    f.write(f"\n• Strong PD clusters (≥80% PD): {len(strong_pd_clusters)}\n")
    for c in strong_pd_clusters:
        f.write(f"  - Cluster {c['id']}: {c['size']} samples ({c['pd_pct']:.1f}% PD)\n")

    f.write(f"\n• High-resolution clustering reveals {len(cluster_stats_15)} distinct\n")
    f.write(f"  microbiome patterns with PD% ranging from 0% to {max([s['pd_pct'] for s in cluster_stats_15]):.1f}%\n")

print(f"✓ Saved: {summary_file}")

print("\n" + "="*70)
print("HIGH-RESOLUTION 2D CLUSTERING COMPLETE")
print("="*70)
print("Output files:")
print("  1. microbiome_clustering_resolution_comparison.png")
print("  2. microbiome_clustering_15clusters_detailed.png")
print("  3. highres_clustering_summary.txt")
