#!/usr/bin/env python3
"""
Microbiome Cluster Visualization for NO_WEIS Top Performers
Creates hierarchical clustering visualization with disease correlation

Pipeline:
1. Build binary occurrence matrix (presence/absence)
2. Calculate Jaccard distances between samples
3. Apply UMAP for dimensionality reduction
4. Hierarchical clustering of samples
5. Meta-clustering of clusters
6. Visualization with disease correlation
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.manifold import TSNE
import seaborn as sns

print("Loading NO_WEIS top performers dataset...")
input_file = 'romano_2025_16s_top_performers_NO_WEIS.tsv'

# Read file
with open(input_file, 'r') as f:
    lines = f.readlines()

# Parse header
header = lines[0].strip().split('\t')
sample_id_idx = header.index('Sample_ID')
study_idx = header.index('Study_2')
pd_flag_idx = header.index('PD_flag')

# Get feature names (bacterial genera)
feature_names = header[3:]  # Skip Sample_ID, Study_2, PD_flag
print(f"Features: {len(feature_names)} bacterial genera")

# Parse data
samples = []
studies = []
pd_flags = []
abundance_matrix = []

for line in lines[1:]:
    fields = line.strip().split('\t')
    if len(fields) < len(header):
        continue

    samples.append(fields[sample_id_idx])
    studies.append(fields[study_idx])
    pd_flags.append(int(fields[pd_flag_idx]))

    # Get abundances (skip first 3 columns)
    abundances = [float(x) if x else 0.0 for x in fields[3:]]
    abundance_matrix.append(abundances)

abundance_matrix = np.array(abundance_matrix)
pd_flags = np.array(pd_flags)

print(f"Loaded {len(samples)} samples")
print(f"PD samples: {np.sum(pd_flags)}, HC samples: {len(pd_flags) - np.sum(pd_flags)}")

# Step 1: Build binary occurrence matrix (presence/absence)
print("\n1. Building binary occurrence matrix...")
occurrence_matrix = (abundance_matrix > 0).astype(int)
print(f"Occurrence matrix shape: {occurrence_matrix.shape}")

# Calculate sparsity
sparsity = np.sum(occurrence_matrix == 0) / occurrence_matrix.size
print(f"Matrix sparsity: {sparsity:.1%}")

# Step 2: Calculate Jaccard distances
print("\n2. Calculating Jaccard distances between samples...")
jaccard_distances = pdist(occurrence_matrix, metric='jaccard')
jaccard_distance_matrix = squareform(jaccard_distances)
print(f"Distance matrix shape: {jaccard_distance_matrix.shape}")
print(f"Mean Jaccard distance: {np.mean(jaccard_distances):.3f}")
print(f"Median Jaccard distance: {np.median(jaccard_distances):.3f}")

# Step 3: Apply t-SNE for dimensionality reduction (using precomputed distances)
print("\n3. Applying t-SNE for dimensionality reduction...")
print("(This may take a few minutes...)")
tsne = TSNE(n_components=2, metric='precomputed', init='random', random_state=42, perplexity=30)
embedded = tsne.fit_transform(jaccard_distance_matrix)
print(f"Embedded space shape: {embedded.shape}")

# Step 4: Hierarchical clustering
print("\n4. Performing hierarchical clustering...")
linkage_matrix = linkage(jaccard_distances, method='ward')

# Determine optimal number of clusters (using elbow method approximation)
# Try different numbers of clusters
n_clusters_range = range(2, 21)
inertias = []

for n_clusters in n_clusters_range:
    cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
    # Calculate within-cluster sum of squares
    inertia = 0
    for i in range(1, n_clusters + 1):
        cluster_mask = cluster_labels == i
        if np.sum(cluster_mask) > 0:
            cluster_distances = jaccard_distance_matrix[np.ix_(cluster_mask, cluster_mask)]
            inertia += np.sum(cluster_distances ** 2) / (2 * np.sum(cluster_mask))
    inertias.append(inertia)

# Use 8 clusters as a reasonable default
n_clusters = 8
cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
print(f"Created {n_clusters} primary clusters")

# Print cluster sizes and PD/HC distribution
print("\nCluster composition:")
for i in range(1, n_clusters + 1):
    cluster_mask = cluster_labels == i
    cluster_pd = np.sum(pd_flags[cluster_mask])
    cluster_hc = np.sum(cluster_mask) - cluster_pd
    pd_pct = 100 * cluster_pd / np.sum(cluster_mask) if np.sum(cluster_mask) > 0 else 0
    print(f"  Cluster {i}: {np.sum(cluster_mask)} samples ({cluster_pd} PD [{pd_pct:.1f}%], {cluster_hc} HC)")

# Step 5: Meta-clustering (cluster the clusters)
print("\n5. Meta-clustering: clustering the clusters...")
# Calculate centroids of each cluster in embedded space
cluster_centroids = []
for i in range(1, n_clusters + 1):
    cluster_mask = cluster_labels == i
    centroid = np.mean(embedded[cluster_mask], axis=0)
    cluster_centroids.append(centroid)

cluster_centroids = np.array(cluster_centroids)

# Calculate distances between cluster centroids
centroid_distances = pdist(cluster_centroids, metric='euclidean')
meta_linkage = linkage(centroid_distances, method='ward')

# Create 3 meta-clusters
n_meta_clusters = 3
meta_cluster_labels = fcluster(meta_linkage, n_meta_clusters, criterion='maxclust')

# Map each sample to its meta-cluster
sample_meta_clusters = np.array([meta_cluster_labels[cl - 1] for cl in cluster_labels])

print(f"Created {n_meta_clusters} meta-clusters")
print("\nMeta-cluster composition:")
for i in range(1, n_meta_clusters + 1):
    meta_mask = sample_meta_clusters == i
    meta_pd = np.sum(pd_flags[meta_mask])
    meta_hc = np.sum(meta_mask) - meta_pd
    pd_pct = 100 * meta_pd / np.sum(meta_mask) if np.sum(meta_mask) > 0 else 0
    print(f"  Meta-cluster {i}: {np.sum(meta_mask)} samples ({meta_pd} PD [{pd_pct:.1f}%], {meta_hc} HC)")

# Step 6: Create visualizations
print("\n6. Creating visualizations...")

# Figure 1: Main clustering visualization with disease correlation
fig, axes = plt.subplots(2, 2, figsize=(20, 18))

# Plot 1: Samples colored by primary cluster
ax1 = axes[0, 0]
scatter1 = ax1.scatter(embedded[:, 0], embedded[:, 1], c=cluster_labels,
                       cmap='tab10', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
ax1.set_title(f'Primary Clustering (n={n_clusters} clusters)', fontsize=14, fontweight='bold')
ax1.set_xlabel('t-SNE Dimension 1', fontsize=12)
ax1.set_ylabel('t-SNE Dimension 2', fontsize=12)
cbar1 = plt.colorbar(scatter1, ax=ax1)
cbar1.set_label('Cluster ID', fontsize=10)

# Add cluster centroids
for i in range(1, n_clusters + 1):
    cluster_mask = cluster_labels == i
    centroid = np.mean(embedded[cluster_mask], axis=0)
    ax1.scatter(centroid[0], centroid[1], c='red', s=500, marker='*',
               edgecolors='black', linewidth=2, zorder=5)
    ax1.text(centroid[0], centroid[1], str(i), fontsize=12, fontweight='bold',
            ha='center', va='center', color='white')

# Plot 2: Samples colored by meta-cluster
ax2 = axes[0, 1]
scatter2 = ax2.scatter(embedded[:, 0], embedded[:, 1], c=sample_meta_clusters,
                       cmap='Set1', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
ax2.set_title(f'Meta-Clustering (n={n_meta_clusters} meta-clusters)', fontsize=14, fontweight='bold')
ax2.set_xlabel('t-SNE Dimension 1', fontsize=12)
ax2.set_ylabel('t-SNE Dimension 2', fontsize=12)
cbar2 = plt.colorbar(scatter2, ax=ax2)
cbar2.set_label('Meta-Cluster ID', fontsize=10)

# Add meta-cluster boundaries
for i in range(1, n_meta_clusters + 1):
    meta_mask = sample_meta_clusters == i
    meta_centroid = np.mean(embedded[meta_mask], axis=0)
    ax2.scatter(meta_centroid[0], meta_centroid[1], c='darkred', s=700, marker='D',
               edgecolors='black', linewidth=3, zorder=5, label=f'Meta {i}')

ax2.legend(loc='best', fontsize=10)

# Plot 3: Samples colored by disease status
ax3 = axes[1, 0]
colors_disease = ['#2ecc71' if pd == 0 else '#e74c3c' for pd in pd_flags]
scatter3 = ax3.scatter(embedded[:, 0], embedded[:, 1], c=colors_disease,
                       s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
ax3.set_title('Disease Status Correlation', fontsize=14, fontweight='bold')
ax3.set_xlabel('t-SNE Dimension 1', fontsize=12)
ax3.set_ylabel('t-SNE Dimension 2', fontsize=12)

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#2ecc71', edgecolor='black', label='Healthy Control'),
                  Patch(facecolor='#e74c3c', edgecolor='black', label='Parkinson\'s Disease')]
ax3.legend(handles=legend_elements, loc='best', fontsize=10)

# Plot 4: Disease enrichment by cluster
ax4 = axes[1, 1]
cluster_ids = np.arange(1, n_clusters + 1)
pd_percentages = []
cluster_sizes = []

for i in cluster_ids:
    cluster_mask = cluster_labels == i
    cluster_pd_pct = 100 * np.sum(pd_flags[cluster_mask]) / np.sum(cluster_mask)
    pd_percentages.append(cluster_pd_pct)
    cluster_sizes.append(np.sum(cluster_mask))

colors_bars = ['#e74c3c' if pct > 50 else '#2ecc71' for pct in pd_percentages]
bars = ax4.bar(cluster_ids, pd_percentages, color=colors_bars, edgecolor='black', linewidth=1.5)

# Add baseline (50%)
ax4.axhline(y=50, color='black', linestyle='--', linewidth=2, label='50% (No enrichment)')

# Add sample size labels on bars
for i, (bar, size) in enumerate(zip(bars, cluster_sizes)):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 2,
            f'n={size}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax4.set_title('PD Enrichment by Cluster', fontsize=14, fontweight='bold')
ax4.set_xlabel('Cluster ID', fontsize=12)
ax4.set_ylabel('% Parkinson\'s Disease', fontsize=12)
ax4.set_ylim(0, 100)
ax4.set_xticks(cluster_ids)
ax4.legend(loc='best', fontsize=10)
ax4.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('microbiome_clustering_visualization.png', dpi=300, bbox_inches='tight')
print("✓ Saved: microbiome_clustering_visualization.png")

# Figure 2: Dendrogram
fig2, ax = plt.subplots(figsize=(20, 10))
dendrogram(linkage_matrix, ax=ax, leaf_font_size=6, color_threshold=0.7*max(linkage_matrix[:,2]))
ax.set_title('Hierarchical Clustering Dendrogram\n(Ward linkage, Jaccard distance)',
            fontsize=16, fontweight='bold')
ax.set_xlabel('Sample Index', fontsize=12)
ax.set_ylabel('Distance', fontsize=12)
plt.tight_layout()
plt.savefig('microbiome_clustering_dendrogram.png', dpi=300, bbox_inches='tight')
print("✓ Saved: microbiome_clustering_dendrogram.png")

# Figure 3: Meta-cluster dendrogram
fig3, ax = plt.subplots(figsize=(12, 8))
dendrogram(meta_linkage, ax=ax, labels=[f'Cluster {i}' for i in range(1, n_clusters+1)],
          leaf_font_size=12)
ax.set_title('Meta-Clustering Dendrogram\n(Clustering the Clusters)',
            fontsize=16, fontweight='bold')
ax.set_xlabel('Primary Cluster', fontsize=12)
ax.set_ylabel('Distance', fontsize=12)
plt.tight_layout()
plt.savefig('microbiome_meta_clustering_dendrogram.png', dpi=300, bbox_inches='tight')
print("✓ Saved: microbiome_meta_clustering_dendrogram.png")

# Save cluster assignments
print("\nSaving cluster assignments...")
output_file = 'sample_cluster_assignments_NO_WEIS.tsv'
with open(output_file, 'w') as f:
    f.write('Sample_ID\tStudy\tPD_flag\tCluster\tMeta_Cluster\ttSNE_1\ttSNE_2\n')
    for i, sample in enumerate(samples):
        f.write(f'{sample}\t{studies[i]}\t{pd_flags[i]}\t{cluster_labels[i]}\t'
               f'{sample_meta_clusters[i]}\t{embedded[i,0]:.6f}\t{embedded[i,1]:.6f}\n')

print(f"✓ Saved: {output_file}")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
print(f"Total samples analyzed: {len(samples)}")
print(f"Primary clusters: {n_clusters}")
print(f"Meta-clusters: {n_meta_clusters}")
print(f"\nOutput files:")
print("  1. microbiome_clustering_visualization.png")
print("  2. microbiome_clustering_dendrogram.png")
print("  3. microbiome_meta_clustering_dendrogram.png")
print("  4. sample_cluster_assignments_NO_WEIS.tsv")
