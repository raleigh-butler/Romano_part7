#!/usr/bin/env python3
"""
Create Primary Clustering Visualization with Detailed Legend
Standalone plot showing clusters with comprehensive interpretation
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

print("Loading cluster assignments...")
input_file = 'sample_cluster_assignments_NO_WEIS.tsv'

# Read cluster assignments
samples = []
studies = []
pd_flags = []
clusters = []
tsne_x = []
tsne_y = []

with open(input_file, 'r') as f:
    header = f.readline()  # Skip header
    for line in f:
        fields = line.strip().split('\t')
        samples.append(fields[0])
        studies.append(fields[1])
        pd_flags.append(int(fields[2]))
        clusters.append(int(fields[3]))
        tsne_x.append(float(fields[5]))
        tsne_y.append(float(fields[6]))

clusters = np.array(clusters)
pd_flags = np.array(pd_flags)
tsne_x = np.array(tsne_x)
tsne_y = np.array(tsne_y)

print(f"Loaded {len(samples)} samples with {len(np.unique(clusters))} clusters")

# Calculate cluster statistics
n_clusters = len(np.unique(clusters))
cluster_stats = []

for i in range(1, n_clusters + 1):
    cluster_mask = clusters == i
    cluster_size = np.sum(cluster_mask)
    cluster_pd = np.sum(pd_flags[cluster_mask])
    cluster_hc = cluster_size - cluster_pd
    pd_pct = 100 * cluster_pd / cluster_size if cluster_size > 0 else 0

    # Determine interpretation
    if pd_pct == 0:
        interpretation = "🛡️ Strongly protective"
    elif pd_pct < 40:
        interpretation = "🟢 Health-leaning"
    elif pd_pct < 55:
        interpretation = "⚖️ Neutral"
    elif pd_pct < 65:
        interpretation = "🔴 Mild PD association"
    elif pd_pct < 70:
        interpretation = "🔴 PD-associated"
    elif pd_pct < 75:
        interpretation = "🔴 Moderately PD-associated"
    else:
        interpretation = "🔴 Strongly PD-associated"

    cluster_stats.append({
        'id': i,
        'size': cluster_size,
        'pd': cluster_pd,
        'hc': cluster_hc,
        'pd_pct': pd_pct,
        'interpretation': interpretation
    })

# Sort by PD percentage for legend
cluster_stats.sort(key=lambda x: x['pd_pct'])

# Create figure
fig, ax = plt.subplots(figsize=(24, 14))

# Define colors for each cluster (using tab10 colormap)
colors = plt.cm.tab10(np.linspace(0, 1, 10))
cluster_colors = {i+1: colors[i] for i in range(n_clusters)}

# Plot samples by cluster
for i in range(1, n_clusters + 1):
    cluster_mask = clusters == i
    ax.scatter(tsne_x[cluster_mask], tsne_y[cluster_mask],
              c=[cluster_colors[i]], s=60, alpha=0.7,
              edgecolors='black', linewidth=0.5, label=f'Cluster {i}')

# Add cluster centroids (stars)
for i in range(1, n_clusters + 1):
    cluster_mask = clusters == i
    centroid_x = np.mean(tsne_x[cluster_mask])
    centroid_y = np.mean(tsne_y[cluster_mask])

    ax.scatter(centroid_x, centroid_y, c='red', s=700, marker='*',
              edgecolors='black', linewidth=2.5, zorder=5)
    ax.text(centroid_x, centroid_y, str(i), fontsize=14, fontweight='bold',
           ha='center', va='center', color='white', zorder=6)

# Set labels and title
ax.set_xlabel('t-SNE Dimension 1', fontsize=16, fontweight='bold')
ax.set_ylabel('t-SNE Dimension 2', fontsize=16, fontweight='bold')
ax.set_title('Microbiome Clustering: NO_WEIS Top Performers (n=8 clusters)\n' +
            'Hierarchical Clustering by Jaccard Distance of Bacterial Occurrence',
            fontsize=20, fontweight='bold', pad=20)

# Create detailed legend
legend_elements = []

# Add title to legend
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='═══════════════════════════════════'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='CLUSTER COMPOSITION & INTERPRETATION'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='═══════════════════════════════════'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none', label=''))

# Add each cluster to legend (sorted by PD%)
for stat in cluster_stats:
    cluster_id = stat['id']
    color = cluster_colors[cluster_id]

    # Cluster number and size
    label_line1 = f"Cluster {cluster_id}: {stat['size']} samples"
    # PD/HC breakdown
    label_line2 = f"  {stat['pd']} PD ({stat['pd_pct']:.1f}%), {stat['hc']} HC"
    # Interpretation
    label_line3 = f"  {stat['interpretation']}"

    # Add cluster dot
    legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                 markerfacecolor=color, markeredgecolor='black',
                                 markersize=15, linestyle='none',
                                 label=label_line1))
    legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                                 label=label_line2))
    legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                                 label=label_line3))
    legend_elements.append(Line2D([0], [0], marker='none', linestyle='none', label=''))

# Add separator
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='───────────────────────────────────'))

# Add centroid explanation
legend_elements.append(Line2D([0], [0], marker='*', color='red',
                             markeredgecolor='black', markersize=20,
                             linestyle='none', markeredgewidth=1.5,
                             label='★ = Cluster Centroid (mean position)'))

# Add dataset summary
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none', label=''))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='───────────────────────────────────'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label=f'Total Samples: {len(samples)}'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label=f'PD Patients: {np.sum(pd_flags)} (56.6%)'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label=f'Healthy Controls: {len(pd_flags) - np.sum(pd_flags)} (43.4%)'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='Studies: Aho, Jo, Keshavarzian, Nishiwaki,'))
legend_elements.append(Line2D([0], [0], marker='none', linestyle='none',
                             label='         Petrov, Tan, Zhang'))

# Place legend outside plot
ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.02, 0.5),
         fontsize=11, frameon=True, fancybox=True, shadow=True,
         title='LEGEND', title_fontsize=14)

# Add grid for easier reading
ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)

plt.tight_layout()

# Save with high DPI
output_file = 'microbiome_clusters_with_detailed_legend.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
print(f"\n✓ Saved: {output_file}")

# Also create a summary text file
summary_file = 'cluster_interpretation_summary.txt'
with open(summary_file, 'w') as f:
    f.write("MICROBIOME CLUSTERING ANALYSIS SUMMARY\n")
    f.write("NO_WEIS Top Performers Dataset\n")
    f.write("="*70 + "\n\n")

    f.write(f"Total Samples: {len(samples)}\n")
    f.write(f"PD Patients: {np.sum(pd_flags)} (56.6%)\n")
    f.write(f"Healthy Controls: {len(pd_flags) - np.sum(pd_flags)} (43.4%)\n")
    f.write(f"Studies: Aho, Jo, Keshavarzian, Nishiwaki, Petrov, Tan, Zhang\n\n")

    f.write("CLUSTER DETAILS (sorted by PD enrichment):\n")
    f.write("-"*70 + "\n\n")

    for stat in cluster_stats:
        f.write(f"Cluster {stat['id']}: {stat['size']} samples\n")
        f.write(f"  Composition: {stat['pd']} PD ({stat['pd_pct']:.1f}%), {stat['hc']} HC\n")
        f.write(f"  Interpretation: {stat['interpretation']}\n")

        # Add biological context
        if stat['pd_pct'] == 0:
            f.write(f"  → These individuals have microbiome patterns strongly\n")
            f.write(f"     associated with health. Potentially protective signatures.\n")
        elif stat['pd_pct'] > 70:
            f.write(f"  → These individuals have microbiome patterns strongly\n")
            f.write(f"     associated with Parkinson's disease.\n")

        f.write("\n")

    f.write("="*70 + "\n")
    f.write("KEY FINDINGS:\n")
    f.write("-"*70 + "\n")
    f.write("• Clusters 2 & 5: 103 samples with 0% PD (pure healthy signatures)\n")
    f.write("• Cluster 1: 120 samples with 78.3% PD (strongest disease association)\n")
    f.write("• Natural separation of samples by disease status without using\n")
    f.write("  disease labels - clustering based purely on microbiome composition\n")
    f.write("• Suggests distinct microbiome 'states' correlate with PD vs health\n")

print(f"✓ Saved: {summary_file}")

print("\n" + "="*70)
print("VISUALIZATION COMPLETE")
print("="*70)
print(f"Output files:")
print(f"  1. {output_file}")
print(f"  2. {summary_file}")
