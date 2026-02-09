#!/usr/bin/env python3
"""
Create Interactive Disease Status Plot with Toggleable Cluster Overlay
User can show/hide cluster boundaries and assignments on disease status plot
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

print("Loading data...")

# Load cluster assignments
input_file = 'sample_cluster_assignments_NO_WEIS.tsv'

samples = []
studies = []
pd_flags = []
clusters = []
meta_clusters = []
tsne_x = []
tsne_y = []

with open(input_file, 'r') as f:
    header = f.readline()
    for line in f:
        fields = line.strip().split('\t')
        samples.append(fields[0])
        studies.append(fields[1])
        pd_flags.append(int(fields[2]))
        clusters.append(int(fields[3]))
        meta_clusters.append(int(fields[4]))
        tsne_x.append(float(fields[5]))
        tsne_y.append(float(fields[6]))

pd_flags = np.array(pd_flags)
clusters = np.array(clusters)
meta_clusters = np.array(meta_clusters)
tsne_x = np.array(tsne_x)
tsne_y = np.array(tsne_y)

print(f"Loaded {len(samples)} samples")

# Calculate cluster statistics
cluster_stats = {}
for i in range(1, 9):
    mask = clusters == i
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
            text += (f"<br><b>Cluster:</b> {clusters[i]}<br>"
                    f"<b>Cluster PD%:</b> {cluster_stats[clusters[i]]['pd_pct']:.1f}%")
        hover.append(text)
    return hover

# Create figure
fig = go.Figure()

# LAYER 1: Disease status points (always visible)
colors_disease = ['green' if pd == 0 else 'red' for pd in pd_flags]

fig.add_trace(go.Scatter(
    x=tsne_x,
    y=tsne_y,
    mode='markers',
    marker=dict(
        size=6,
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

# LAYER 2: Cluster boundaries (toggleable)
# Create convex hulls around each cluster
from scipy.spatial import ConvexHull

for i in range(1, 9):
    mask = clusters == i
    cluster_points = np.column_stack([tsne_x[mask], tsne_y[mask]])

    # Only create hull if cluster has >3 points
    if len(cluster_points) > 3:
        try:
            hull = ConvexHull(cluster_points)
            hull_points = cluster_points[hull.vertices]
            # Close the polygon
            hull_x = np.append(hull_points[:, 0], hull_points[0, 0])
            hull_y = np.append(hull_points[:, 1], hull_points[0, 1])

            fig.add_trace(go.Scatter(
                x=hull_x,
                y=hull_y,
                mode='lines',
                line=dict(color='blue', width=2, dash='dash'),
                fill='toself',
                fillcolor='rgba(0, 0, 255, 0.05)',
                name=f'Cluster {i} Boundary',
                visible=False,  # Hidden by default
                showlegend=True if i == 1 else False,
                legendgroup='boundaries',
                hoverinfo='skip'
            ))
        except:
            # Skip if hull can't be computed
            pass

# LAYER 3: Cluster centroids (toggleable)
for i in range(1, 9):
    mask = clusters == i
    centroid_x = np.mean(tsne_x[mask])
    centroid_y = np.mean(tsne_y[mask])
    pd_pct = cluster_stats[i]['pd_pct']

    fig.add_trace(go.Scatter(
        x=[centroid_x],
        y=[centroid_y],
        mode='markers+text',
        marker=dict(
            size=25,
            color='gold',
            symbol='star',
            line=dict(width=2, color='black')
        ),
        text=[str(i)],
        textposition='middle center',
        textfont=dict(size=14, color='black', family='Arial Black'),
        name=f'Cluster {i} ({pd_pct:.0f}% PD)',
        visible=False,  # Hidden by default
        showlegend=True,
        legendgroup='centroids',
        hovertext=f'<b>Cluster {i}</b><br>{cluster_stats[i]["size"]} samples<br>{pd_pct:.1f}% PD<br>{cluster_stats[i]["pd"]} PD, {cluster_stats[i]["hc"]} HC',
        hovertemplate='%{hovertext}<extra></extra>'
    ))

# LAYER 4: Cluster colored overlay (toggleable - replaces layer 1)
# Use the viridis colorscale for clusters
fig.add_trace(go.Scatter(
    x=tsne_x,
    y=tsne_y,
    mode='markers',
    marker=dict(
        size=6,
        color=clusters,
        colorscale='Viridis',
        opacity=0.7,
        line=dict(width=0.5, color='black'),
        colorbar=dict(title="Cluster ID", x=1.15)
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
            {"visible": [True] + [False] * (len(fig.data) - 1)},  # Show only first trace
            {"title": "Microbiome Clustering: Disease Status<br><sub>Green = Healthy Control | Red = Parkinson's Disease</sub>"}
        ]
    ),
    # Button 2: Disease Status + Cluster Boundaries
    dict(
        label="+ Cluster Boundaries",
        method="update",
        args=[
            {"visible": [True] + [True] * 8 + [False] * 9},  # Disease status + boundaries
            {"title": "Microbiome Clustering: Disease Status + Cluster Boundaries<br><sub>Blue dashed lines show cluster regions</sub>"}
        ]
    ),
    # Button 3: Disease Status + Centroids
    dict(
        label="+ Cluster Centroids",
        method="update",
        args=[
            {"visible": [True] + [False] * 8 + [True] * 8 + [False]},  # Disease status + centroids
            {"title": "Microbiome Clustering: Disease Status + Cluster Centroids<br><sub>Gold stars show cluster centers with ID numbers</sub>"}
        ]
    ),
    # Button 4: Disease Status + Everything
    dict(
        label="+ All Cluster Info",
        method="update",
        args=[
            {"visible": [True] + [True] * 16 + [False]},  # Everything except cluster overlay
            {"title": "Microbiome Clustering: Disease Status + All Cluster Info<br><sub>Boundaries, centroids, and labels visible</sub>"}
        ]
    ),
    # Button 5: Clusters Only (replaces disease status coloring)
    dict(
        label="Clusters Only",
        method="update",
        args=[
            {"visible": [False] + [False] * 16 + [True]},  # Only cluster overlay
            {"title": "Microbiome Clustering: Colored by Cluster Assignment<br><sub>Each color represents a distinct microbiome pattern</sub>"}
        ]
    ),
    # Button 6: Clusters + Centroids
    dict(
        label="Clusters + Centroids",
        method="update",
        args=[
            {"visible": [False] + [False] * 8 + [True] * 8 + [True]},  # Clusters + centroids
            {"title": "Microbiome Clustering: Clusters with Centroids<br><sub>Gold stars show cluster centers</sub>"}
        ]
    )
]

# Update layout
fig.update_layout(
    title="Microbiome Clustering: Disease Status<br><sub>Green = Healthy Control | Red = Parkinson's Disease | Use buttons above to toggle cluster overlays</sub>",
    xaxis_title="t-SNE Dimension 1",
    yaxis_title="t-SNE Dimension 2",
    width=1400,
    height=900,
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
            y=1.15,
            yanchor="top",
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='black',
            borderwidth=2
        )
    ],

    # Legend positioning
    legend=dict(
        x=1.02,
        y=1.0,
        bgcolor='rgba(255,255,255,0.8)',
        bordercolor='black',
        borderwidth=1
    ),

    # Add grid
    xaxis=dict(showgrid=True, gridwidth=0.5, gridcolor='lightgray'),
    yaxis=dict(showgrid=True, gridwidth=0.5, gridcolor='lightgray'),

    # White background
    plot_bgcolor='white',
    paper_bgcolor='white'
)

# Add annotation with instructions
fig.add_annotation(
    text="<b>Interactive Controls:</b><br>• Click buttons above to toggle cluster overlays<br>• Hover over points for details<br>• Drag to pan, scroll to zoom",
    xref="paper", yref="paper",
    x=0.02, y=0.02,
    showarrow=False,
    bgcolor="rgba(255,255,255,0.9)",
    bordercolor="black",
    borderwidth=2,
    font=dict(size=10),
    align="left"
)

# Save
output_file = 'microbiome_disease_status_interactive_toggleable.html'
fig.write_html(output_file)
print(f"✓ Saved: {output_file}")

print("\n" + "="*70)
print("TOGGLEABLE VISUALIZATION CREATED")
print("="*70)
print("\nFeatures:")
print("  • Disease Status Only (default view)")
print("  • + Cluster Boundaries (blue dashed regions)")
print("  • + Cluster Centroids (gold stars with IDs)")
print("  • + All Cluster Info (boundaries + centroids)")
print("  • Clusters Only (colored by cluster)")
print("  • Clusters + Centroids (cluster colors + stars)")
print("\nOpen the HTML file in a browser and use the buttons at the top!")
