#!/usr/bin/env python3
"""
Create 3D Interactive Disease Status Plot with Toggleable Cluster Overlay
User can rotate in 3D and show/hide cluster assignments and centroids
"""

import numpy as np
import plotly.graph_objects as go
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
print("Building occurrence matrix and calculating distances...")
occurrence_matrix = (abundance_matrix > 0).astype(int)
jaccard_distances = pdist(occurrence_matrix, metric='jaccard')
jaccard_distance_matrix = squareform(jaccard_distances)

# 3D t-SNE
print("Applying 3D t-SNE (this may take a few minutes)...")
tsne_3d = TSNE(n_components=3, metric='precomputed', init='random',
               random_state=42, perplexity=30)
embedded_3d = tsne_3d.fit_transform(jaccard_distance_matrix)

# Hierarchical clustering
print("Performing hierarchical clustering...")
linkage_matrix = linkage(jaccard_distances, method='ward')
clusters_8 = fcluster(linkage_matrix, 8, criterion='maxclust')

print("Creating 3D toggleable visualization...")

# Calculate cluster stats
cluster_stats = {}
for i in range(1, 9):
    mask = clusters_8 == i
    pd_count = np.sum(pd_flags[mask])
    total = np.sum(mask)
    pd_pct = 100 * pd_count / total if total > 0 else 0
    cluster_stats[i] = {
        'size': total,
        'pd': pd_count,
        'hc': total - pd_count,
        'pd_pct': pd_pct
    }

# Create hover text
def create_hover_text(include_cluster=False):
    hover = []
    for i, sample in enumerate(samples):
        text = (f"<b>Sample:</b> {sample}<br>"
                f"<b>Study:</b> {studies[i]}<br>"
                f"<b>Status:</b> {'PD' if pd_flags[i] == 1 else 'HC'}")
        if include_cluster:
            text += (f"<br><b>Cluster:</b> {clusters_8[i]}<br>"
                    f"<b>Cluster PD%:</b> {cluster_stats[clusters_8[i]]['pd_pct']:.1f}%")
        hover.append(text)
    return hover

# Create figure
fig = go.Figure()

# LAYER 1: Disease status points (always visible base layer)
colors_disease = ['green' if pd == 0 else 'red' for pd in pd_flags]

fig.add_trace(go.Scatter3d(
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
    text=create_hover_text(include_cluster=True),
    hovertemplate='%{text}<extra></extra>',
    name='Disease Status',
    visible=True,
    showlegend=True
))

# LAYER 2: Cluster centroids (toggleable)
for i in range(1, 9):
    mask = clusters_8 == i
    centroid = np.mean(embedded_3d[mask], axis=0)
    pd_pct = cluster_stats[i]['pd_pct']

    fig.add_trace(go.Scatter3d(
        x=[centroid[0]],
        y=[centroid[1]],
        z=[centroid[2]],
        mode='markers+text',
        marker=dict(
            size=15,
            color='gold',
            symbol='diamond',
            line=dict(width=2, color='black')
        ),
        text=[str(i)],
        textposition='middle center',
        textfont=dict(size=12, color='black', family='Arial Black'),
        name=f'Cluster {i} ({pd_pct:.0f}% PD)',
        visible=False,  # Hidden by default
        showlegend=True,
        legendgroup='centroids',
        hovertext=f'<b>Cluster {i}</b><br>{cluster_stats[i]["size"]} samples<br>{pd_pct:.1f}% PD<br>{cluster_stats[i]["pd"]} PD, {cluster_stats[i]["hc"]} HC',
        hovertemplate='%{hovertext}<extra></extra>'
    ))

# LAYER 3: Cluster colored overlay (toggleable - replaces layer 1)
fig.add_trace(go.Scatter3d(
    x=embedded_3d[:, 0],
    y=embedded_3d[:, 1],
    z=embedded_3d[:, 2],
    mode='markers',
    marker=dict(
        size=4,
        color=clusters_8,
        colorscale='Viridis',
        opacity=0.7,
        line=dict(width=0.5, color='black'),
        colorbar=dict(title="Cluster ID", x=1.0)
    ),
    text=create_hover_text(include_cluster=True),
    hovertemplate='%{text}<extra></extra>',
    name='Clusters',
    visible=False,  # Hidden by default
    showlegend=True
))

# Create buttons for toggling
buttons = [
    # Button 1: Disease Status Only (default)
    dict(
        label="Disease Status Only",
        method="update",
        args=[
            {"visible": [True] + [False] * 9},  # Only first trace
            {"title": {
                "text": "3D Microbiome Clustering: Disease Status<br><sub>Green = Healthy Control | Red = Parkinson's Disease | Rotate to explore</sub>"
            }}
        ]
    ),
    # Button 2: Disease Status + Cluster Centroids
    dict(
        label="+ Cluster Centroids",
        method="update",
        args=[
            {"visible": [True] + [True] * 8 + [False]},  # Disease status + centroids
            {"title": {
                "text": "3D Microbiome Clustering: Disease Status + Cluster Centroids<br><sub>Gold diamonds show cluster centers with ID numbers | Rotate to explore</sub>"
            }}
        ]
    ),
    # Button 3: Clusters Only (replaces disease status coloring)
    dict(
        label="Clusters Only",
        method="update",
        args=[
            {"visible": [False] + [False] * 8 + [True]},  # Only cluster overlay
            {"title": {
                "text": "3D Microbiome Clustering: Colored by Cluster Assignment<br><sub>Each color represents a distinct microbiome pattern | Rotate to explore</sub>"
            }}
        ]
    ),
    # Button 4: Clusters + Centroids
    dict(
        label="Clusters + Centroids",
        method="update",
        args=[
            {"visible": [False] + [True] * 8 + [True]},  # Clusters + centroids
            {"title": {
                "text": "3D Microbiome Clustering: Clusters with Centroids<br><sub>Gold diamonds show cluster centers | Rotate to explore</sub>"
            }}
        ]
    ),
    # Button 5: Everything (Disease + Centroids overlay)
    dict(
        label="Disease + Centroids",
        method="update",
        args=[
            {"visible": [True] + [True] * 8 + [False]},  # Disease + centroids
            {"title": {
                "text": "3D Microbiome Clustering: Disease Status + Cluster Centroids<br><sub>See how disease correlates with cluster positions | Rotate to explore</sub>"
            }}
        ]
    )
]

# Update layout
fig.update_layout(
    title={
        'text': "3D Microbiome Clustering: Disease Status<br><sub>Green = Healthy Control | Red = Parkinson's Disease | Rotate to explore | Use buttons above to toggle cluster overlays</sub>",
        'font': {'size': 18}
    },
    scene=dict(
        xaxis_title='t-SNE Dimension 1',
        yaxis_title='t-SNE Dimension 2',
        zaxis_title='t-SNE Dimension 3',
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.5)
        ),
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='lightgray',
            backgroundcolor='white'
        ),
        yaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='lightgray',
            backgroundcolor='white'
        ),
        zaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='lightgray',
            backgroundcolor='white'
        )
    ),
    width=1400,
    height=1000,
    hovermode='closest',
    font=dict(size=12),

    # Add buttons
    updatemenus=[
        dict(
            type="buttons",
            direction="left",
            buttons=buttons,
            pad={"r": 10, "t": 10},
            showactive=True,
            x=0.0,
            xanchor="left",
            y=1.08,
            yanchor="top",
            bgcolor='rgba(255,255,255,0.95)',
            bordercolor='black',
            borderwidth=2
        )
    ],

    # Legend positioning
    legend=dict(
        x=0.02,
        y=0.98,
        bgcolor='rgba(255,255,255,0.9)',
        bordercolor='black',
        borderwidth=1,
        font=dict(size=11)
    ),

    # White background
    plot_bgcolor='white',
    paper_bgcolor='white'
)

# Add annotation with instructions
fig.add_annotation(
    text=(
        "<b>Interactive 3D Controls:</b><br>"
        "• <b>Rotate:</b> Click and drag<br>"
        "• <b>Zoom:</b> Scroll or pinch<br>"
        "• <b>Pan:</b> Right-click and drag<br>"
        "• <b>Toggle:</b> Use buttons above<br>"
        "• <b>Hover:</b> Mouse over points for details"
    ),
    xref="paper", yref="paper",
    x=0.98, y=0.02,
    showarrow=False,
    bgcolor="rgba(255,255,255,0.95)",
    bordercolor="black",
    borderwidth=2,
    font=dict(size=11),
    align="left",
    xanchor="right",
    yanchor="bottom"
)

# Save
output_file = 'microbiome_3d_disease_status_toggleable.html'
fig.write_html(output_file)
print(f"✓ Saved: {output_file}")

print("\n" + "="*70)
print("3D TOGGLEABLE VISUALIZATION CREATED")
print("="*70)
print("\nToggle Options:")
print("  1. Disease Status Only (default - green/red by health)")
print("  2. + Cluster Centroids (add gold diamonds with cluster IDs)")
print("  3. Clusters Only (color by cluster instead of disease)")
print("  4. Clusters + Centroids (cluster colors + gold diamonds)")
print("  5. Disease + Centroids (both disease colors and centroids)")
print("\n3D Interaction:")
print("  • Click and drag to rotate")
print("  • Scroll to zoom")
print("  • Right-click and drag to pan")
print("  • Hover over points for sample details")
print("\nOpen the HTML file in a browser to explore!")
