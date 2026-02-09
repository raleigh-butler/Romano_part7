#!/usr/bin/env python3
"""
Create 3D Interactive Clustering Visualization
Shows more dimensional information and allows rotation/exploration
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.manifold import TSNE

print("Loading NO_WEIS top performers dataset...")
input_file = 'romano_2025_16s_top_performers_NO_WEIS.tsv'

# Read file
with open(input_file, 'r') as f:
    lines = f.readlines()

header = lines[0].strip().split('\t')
sample_id_idx = 0
study_idx = 1
pd_flag_idx = 2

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
    abundances = [float(x) if x else 0.0 for x in fields[3:]]
    abundance_matrix.append(abundances)

abundance_matrix = np.array(abundance_matrix)
pd_flags = np.array(pd_flags)

print(f"Loaded {len(samples)} samples")

# Build occurrence matrix
print("\nBuilding occurrence matrix and calculating distances...")
occurrence_matrix = (abundance_matrix > 0).astype(int)
jaccard_distances = pdist(occurrence_matrix, metric='jaccard')
jaccard_distance_matrix = squareform(jaccard_distances)

# 3D t-SNE
print("Applying 3D t-SNE (this may take a few minutes)...")
tsne_3d = TSNE(n_components=3, metric='precomputed', init='random',
               random_state=42, perplexity=30)
embedded_3d = tsne_3d.fit_transform(jaccard_distance_matrix)

# Hierarchical clustering (try different numbers of clusters)
print("\nPerforming hierarchical clustering...")
linkage_matrix = linkage(jaccard_distances, method='ward')

# Create 8 clusters (original)
clusters_8 = fcluster(linkage_matrix, 8, criterion='maxclust')

# Create 15 clusters (higher resolution to see sub-structure)
clusters_15 = fcluster(linkage_matrix, 15, criterion='maxclust')

print(f"Created 8 and 15 cluster assignments")

# Calculate cluster stats for 8 clusters
print("\nCluster 8 composition:")
for i in range(1, 9):
    mask = clusters_8 == i
    pd_count = np.sum(pd_flags[mask])
    hc_count = np.sum(mask) - pd_count
    pd_pct = 100 * pd_count / np.sum(mask) if np.sum(mask) > 0 else 0
    print(f"  Cluster {i}: {np.sum(mask)} samples ({pd_pct:.1f}% PD)")

# Calculate cluster stats for 15 clusters
print("\nCluster 15 composition (showing sub-structure):")
for i in range(1, 16):
    mask = clusters_15 == i
    if np.sum(mask) > 20:  # Only show clusters with >20 samples
        pd_count = np.sum(pd_flags[mask])
        hc_count = np.sum(mask) - pd_count
        pd_pct = 100 * pd_count / np.sum(mask) if np.sum(mask) > 0 else 0
        print(f"  Cluster {i}: {np.sum(mask)} samples ({pd_pct:.1f}% PD)")

# Create color arrays
colors_disease = ['green' if pd == 0 else 'red' for pd in pd_flags]
colors_cluster8 = clusters_8

# Create hover text
hover_text = [
    f"Sample: {sample}<br>"
    f"Study: {study}<br>"
    f"Status: {'PD' if pd == 1 else 'HC'}<br>"
    f"Cluster (8): {c8}<br>"
    f"Cluster (15): {c15}"
    for sample, study, pd, c8, c15 in
    zip(samples, studies, pd_flags, clusters_8, clusters_15)
]

# Create 3D interactive plot - Disease Status
print("\nCreating 3D interactive visualizations...")

fig1 = go.Figure(data=[go.Scatter3d(
    x=embedded_3d[:, 0],
    y=embedded_3d[:, 1],
    z=embedded_3d[:, 2],
    mode='markers',
    marker=dict(
        size=4,
        color=colors_disease,
        opacity=0.7,
        line=dict(width=0.5, color='black')
    ),
    text=hover_text,
    hovertemplate='%{text}<extra></extra>'
)])

fig1.update_layout(
    title='3D Microbiome Clustering - Disease Status<br>(Rotate to explore)',
    scene=dict(
        xaxis_title='t-SNE Dimension 1',
        yaxis_title='t-SNE Dimension 2',
        zaxis_title='t-SNE Dimension 3',
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.5)
        )
    ),
    width=1200,
    height=900,
    showlegend=True
)

# Add manual legend
fig1.add_trace(go.Scatter3d(
    x=[None], y=[None], z=[None],
    mode='markers',
    marker=dict(size=10, color='green'),
    name='Healthy Control',
    showlegend=True
))
fig1.add_trace(go.Scatter3d(
    x=[None], y=[None], z=[None],
    mode='markers',
    marker=dict(size=10, color='red'),
    name='Parkinson\'s Disease',
    showlegend=True
))

fig1.write_html('microbiome_clustering_3d_disease_status.html')
print("✓ Saved: microbiome_clustering_3d_disease_status.html")

# Create 3D plot - 8 Clusters
fig2 = go.Figure(data=[go.Scatter3d(
    x=embedded_3d[:, 0],
    y=embedded_3d[:, 1],
    z=embedded_3d[:, 2],
    mode='markers',
    marker=dict(
        size=4,
        color=colors_cluster8,
        colorscale='viridis',
        opacity=0.7,
        line=dict(width=0.5, color='black'),
        colorbar=dict(title="Cluster ID")
    ),
    text=hover_text,
    hovertemplate='%{text}<extra></extra>'
)])

# Add cluster centroids
for i in range(1, 9):
    mask = clusters_8 == i
    centroid = np.mean(embedded_3d[mask], axis=0)
    pd_pct = 100 * np.sum(pd_flags[mask]) / np.sum(mask)

    fig2.add_trace(go.Scatter3d(
        x=[centroid[0]],
        y=[centroid[1]],
        z=[centroid[2]],
        mode='markers+text',
        marker=dict(size=15, color='red', symbol='diamond',
                   line=dict(width=2, color='black')),
        text=[str(i)],
        textposition='middle center',
        textfont=dict(size=12, color='white'),
        name=f'Cluster {i} ({pd_pct:.0f}% PD)',
        showlegend=True,
        hovertext=f'Cluster {i}<br>{np.sum(mask)} samples<br>{pd_pct:.1f}% PD',
        hovertemplate='%{hovertext}<extra></extra>'
    ))

fig2.update_layout(
    title='3D Microbiome Clustering - 8 Primary Clusters<br>(Rotate to explore)',
    scene=dict(
        xaxis_title='t-SNE Dimension 1',
        yaxis_title='t-SNE Dimension 2',
        zaxis_title='t-SNE Dimension 3',
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.5)
        )
    ),
    width=1200,
    height=900
)

fig2.write_html('microbiome_clustering_3d_8clusters.html')
print("✓ Saved: microbiome_clustering_3d_8clusters.html")

# Create 3D plot - 15 Clusters (high resolution)
fig3 = go.Figure(data=[go.Scatter3d(
    x=embedded_3d[:, 0],
    y=embedded_3d[:, 1],
    z=embedded_3d[:, 2],
    mode='markers',
    marker=dict(
        size=4,
        color=clusters_15,
        colorscale='turbo',
        opacity=0.7,
        line=dict(width=0.5, color='black'),
        colorbar=dict(title="Cluster ID")
    ),
    text=hover_text,
    hovertemplate='%{text}<extra></extra>'
)])

fig3.update_layout(
    title='3D Microbiome Clustering - 15 High-Resolution Clusters<br>(Shows sub-structure within original clusters)',
    scene=dict(
        xaxis_title='t-SNE Dimension 1',
        yaxis_title='t-SNE Dimension 2',
        zaxis_title='t-SNE Dimension 3',
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.5)
        )
    ),
    width=1200,
    height=900
)

fig3.write_html('microbiome_clustering_3d_15clusters_highres.html')
print("✓ Saved: microbiome_clustering_3d_15clusters_highres.html")

# Analyze Cluster 4 specifically
print("\n" + "="*70)
print("CLUSTER 4 DETAILED ANALYSIS (looking for sub-structure)")
print("="*70)

cluster4_mask = clusters_8 == 4
cluster4_samples = np.where(cluster4_mask)[0]
cluster4_15clusters = clusters_15[cluster4_mask]
cluster4_pd = pd_flags[cluster4_mask]

print(f"\nCluster 4 (from 8-cluster analysis): {len(cluster4_samples)} samples")
print(f"Overall: {np.sum(cluster4_pd)} PD ({100*np.sum(cluster4_pd)/len(cluster4_pd):.1f}%), "
      f"{len(cluster4_pd) - np.sum(cluster4_pd)} HC")

print("\nCluster 4 breaks into these sub-clusters in 15-cluster analysis:")
unique_subclusters = np.unique(cluster4_15clusters)
for subcluster in unique_subclusters:
    sub_mask = cluster4_15clusters == subcluster
    sub_pd = cluster4_pd[sub_mask]
    sub_pd_pct = 100 * np.sum(sub_pd) / len(sub_pd)
    print(f"  Sub-cluster {subcluster}: {len(sub_pd)} samples "
          f"({np.sum(sub_pd)} PD [{sub_pd_pct:.1f}%], {len(sub_pd) - np.sum(sub_pd)} HC)")

# Save cluster 4 mapping
output_file = 'cluster4_substructure_analysis.tsv'
with open(output_file, 'w') as f:
    f.write('Sample_ID\tStudy\tPD_flag\tCluster_8\tCluster_15\ttSNE_1\ttSNE_2\ttSNE_3\n')
    for idx in cluster4_samples:
        f.write(f'{samples[idx]}\t{studies[idx]}\t{pd_flags[idx]}\t'
               f'{clusters_8[idx]}\t{clusters_15[idx]}\t'
               f'{embedded_3d[idx,0]:.6f}\t{embedded_3d[idx,1]:.6f}\t{embedded_3d[idx,2]:.6f}\n')

print(f"\n✓ Saved detailed Cluster 4 analysis: {output_file}")

print("\n" + "="*70)
print("3D VISUALIZATION COMPLETE")
print("="*70)
print("Output files:")
print("  1. microbiome_clustering_3d_disease_status.html")
print("  2. microbiome_clustering_3d_8clusters.html")
print("  3. microbiome_clustering_3d_15clusters_highres.html")
print("  4. cluster4_substructure_analysis.tsv")
print("\nOpen the HTML files in a browser to interactively rotate and explore!")
print("The 3D view may reveal structure hidden in 2D projection.")
