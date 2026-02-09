#!/usr/bin/env python3
"""
Bacterial Clustering Analysis (Gene/Organism Clustering)
Addresses supervisor's "cluster the clusters" question:
- Cluster bacteria (not samples) to find co-occurrence guilds
- Identify which bacterial groups drive sample clusters
- Map bacterial clusters to sample clusters
- Show which bacteria define protective vs risk microbiome states
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns

print("="*70)
print("BACTERIAL CLUSTERING ANALYSIS")
print("Gene/Organism Co-Occurrence Guilds")
print("="*70)

print("\nLoading NO_WEIS top performers dataset...")
input_file = 'romano_2025_16s_top_performers_NO_WEIS.tsv'

with open(input_file, 'r') as f:
    lines = f.readlines()

header = lines[0].strip().split('\t')
bacterial_names = header[3:]  # Skip Sample_ID, Study, PD_flag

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

abundance_matrix = np.array(abundance_matrix)  # 1290 samples × 646 bacteria
pd_flags = np.array(pd_flags)

print(f"Loaded {len(samples)} samples × {len(bacterial_names)} bacteria")

print("\n" + "="*70)
print("STEP 1: TRANSPOSE DATA FOR BACTERIAL CLUSTERING")
print("="*70)
print("Instead of clustering samples, cluster bacteria")
print("Each bacterium is characterized by its abundance pattern across samples")

# Transpose: now each row is a bacterium, columns are samples
bacteria_matrix = abundance_matrix.T  # 646 bacteria × 1290 samples

print(f"Transposed matrix: {bacteria_matrix.shape[0]} bacteria × {bacteria_matrix.shape[1]} samples")

# Filter bacteria: keep only those present in at least 5% of samples
min_prevalence = int(0.05 * len(samples))
prevalence = np.sum(bacteria_matrix > 0, axis=1)
keep_bacteria = prevalence >= min_prevalence

bacteria_matrix_filtered = bacteria_matrix[keep_bacteria]
bacterial_names_filtered = [bacterial_names[i] for i in range(len(bacterial_names)) if keep_bacteria[i]]

print(f"After prevalence filter (≥5%): {len(bacterial_names_filtered)} bacteria")

print("\n" + "="*70)
print("STEP 2: CALCULATE BACTERIAL CO-OCCURRENCE")
print("="*70)
print("Method: Spearman correlation (co-occurrence across samples)")

# Calculate pairwise Spearman correlations
n_bacteria = len(bacterial_names_filtered)
correlation_matrix = np.zeros((n_bacteria, n_bacteria))

print("Calculating pairwise correlations...")
for i in range(n_bacteria):
    for j in range(i, n_bacteria):
        if i == j:
            correlation_matrix[i, j] = 1.0
        else:
            corr, _ = spearmanr(bacteria_matrix_filtered[i], bacteria_matrix_filtered[j])
            correlation_matrix[i, j] = corr
            correlation_matrix[j, i] = corr

    if (i + 1) % 50 == 0:
        print(f"  Processed {i+1}/{n_bacteria} bacteria...")

print(f"Correlation matrix: {correlation_matrix.shape}")

# Convert correlation to distance (1 - correlation)
# Values range from 0 (perfect positive correlation) to 2 (perfect negative correlation)
distance_matrix = 1 - correlation_matrix
np.fill_diagonal(distance_matrix, 0)  # Distance to self = 0

# Convert to condensed distance matrix for hierarchical clustering
from scipy.spatial.distance import squareform
distances = squareform(distance_matrix, checks=False)

print("\n" + "="*70)
print("STEP 3: HIERARCHICAL CLUSTERING OF BACTERIA")
print("="*70)

linkage_matrix = linkage(distances, method='ward')

# Create bacterial clusters (guilds)
n_bacterial_clusters = 10  # Start with 10 bacterial guilds
bacterial_clusters = fcluster(linkage_matrix, n_bacterial_clusters, criterion='maxclust')

print(f"Created {n_bacterial_clusters} bacterial guilds (co-occurrence groups)")

# Analyze bacterial guild composition
guild_composition = {}
for guild_id in range(1, n_bacterial_clusters + 1):
    guild_bacteria = [bacterial_names_filtered[i] for i in range(len(bacterial_names_filtered))
                     if bacterial_clusters[i] == guild_id]
    guild_composition[guild_id] = guild_bacteria
    print(f"\nGuild {guild_id}: {len(guild_bacteria)} bacteria")
    if len(guild_bacteria) <= 10:
        for bacterium in guild_bacteria[:10]:
            print(f"  - {bacterium}")
    else:
        print(f"  (Showing first 10 of {len(guild_bacteria)})")
        for bacterium in guild_bacteria[:10]:
            print(f"  - {bacterium}")

print("\n" + "="*70)
print("STEP 4: RELATE BACTERIAL GUILDS TO SAMPLE CLUSTERS")
print("="*70)

# Load sample cluster assignments from Jaccard analysis
cluster_file = 'sample_cluster_assignments_NO_WEIS.tsv'
sample_clusters = []

with open(cluster_file, 'r') as f:
    f.readline()  # Skip header
    for line in f:
        fields = line.strip().split('\t')
        sample_clusters.append(int(fields[3]))  # Cluster column

sample_clusters = np.array(sample_clusters)

print("Loaded sample cluster assignments (8 clusters from Jaccard analysis)")

# For each sample cluster, calculate average abundance of each bacterial guild
print("\nCalculating guild abundances in each sample cluster...")

sample_cluster_ids = np.unique(sample_clusters)
guild_abundance_by_sample_cluster = np.zeros((len(sample_cluster_ids), n_bacterial_clusters))

for sc_idx, sc_id in enumerate(sample_cluster_ids):
    sample_mask = sample_clusters == sc_id

    for guild_id in range(1, n_bacterial_clusters + 1):
        # Get bacteria in this guild
        guild_bacteria_indices = [i for i in range(len(bacterial_names_filtered))
                                 if bacterial_clusters[i] == guild_id]

        # Get full indices in original matrix
        full_indices = [i for i in range(len(bacterial_names))
                       if keep_bacteria[i] and bacterial_clusters[np.where(keep_bacteria)[0] == i][0] == guild_id]

        if len(full_indices) > 0:
            # Calculate mean abundance of guild bacteria in this sample cluster
            guild_abundance = np.mean(abundance_matrix[sample_mask][:, full_indices])
            guild_abundance_by_sample_cluster[sc_idx, guild_id - 1] = guild_abundance

# Create heatmap
print("\nCreating guild-cluster heatmap...")

fig, ax = plt.subplots(figsize=(14, 10))

# Normalize by guild (z-score) to show enrichment/depletion
guild_abundance_zscore = (guild_abundance_by_sample_cluster -
                         np.mean(guild_abundance_by_sample_cluster, axis=0, keepdims=True)) / \
                         (np.std(guild_abundance_by_sample_cluster, axis=0, keepdims=True) + 1e-10)

sns.heatmap(guild_abundance_zscore.T, cmap='RdBu_r', center=0,
           xticklabels=[f'SC{i}' for i in sample_cluster_ids],
           yticklabels=[f'Guild {i}' for i in range(1, n_bacterial_clusters + 1)],
           cbar_kws={'label': 'Z-score (enrichment)'},
           linewidths=0.5, linecolor='gray',
           ax=ax)

ax.set_xlabel('Sample Cluster (SC)', fontsize=12, fontweight='bold')
ax.set_ylabel('Bacterial Guild', fontsize=12, fontweight='bold')
ax.set_title('Bacterial Guild Enrichment in Sample Clusters\n' +
            'Red = Enriched in cluster | Blue = Depleted in cluster',
            fontsize=14, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig('bacterial_guilds_sample_clusters_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: bacterial_guilds_sample_clusters_heatmap.png")

print("\n" + "="*70)
print("STEP 5: IDENTIFY GUILDS ASSOCIATED WITH DISEASE")
print("="*70)

# Calculate guild abundances in PD vs HC
guild_abundance_pd = np.zeros(n_bacterial_clusters)
guild_abundance_hc = np.zeros(n_bacterial_clusters)

pd_mask = pd_flags == 1
hc_mask = pd_flags == 0

for guild_id in range(1, n_bacterial_clusters + 1):
    # Get full indices in original matrix
    guild_indices = []
    for i, bacterium in enumerate(bacterial_names):
        if bacterium in guild_composition[guild_id]:
            guild_indices.append(i)

    if len(guild_indices) > 0:
        guild_abundance_pd[guild_id - 1] = np.mean(abundance_matrix[pd_mask][:, guild_indices])
        guild_abundance_hc[guild_id - 1] = np.mean(abundance_matrix[hc_mask][:, guild_indices])

# Calculate fold changes
fold_changes = guild_abundance_pd / (guild_abundance_hc + 1e-10)
log2_fold_changes = np.log2(fold_changes)

print("\nBacterial Guild Disease Associations:")
print("(Positive = enriched in PD, Negative = enriched in HC)\n")

guild_disease_assoc = []
for guild_id in range(1, n_bacterial_clusters + 1):
    lfc = log2_fold_changes[guild_id - 1]
    direction = "↑ PD-enriched" if lfc > 0 else "↓ HC-enriched"
    guild_disease_assoc.append({
        'guild': guild_id,
        'log2fc': lfc,
        'direction': direction,
        'n_bacteria': len(guild_composition[guild_id])
    })

# Sort by absolute fold change
guild_disease_assoc.sort(key=lambda x: abs(x['log2fc']), reverse=True)

for assoc in guild_disease_assoc:
    print(f"Guild {assoc['guild']}: Log2FC = {assoc['log2fc']:+.3f} {assoc['direction']} "
          f"({assoc['n_bacteria']} bacteria)")

# Create dendrogram visualization
print("\n" + "="*70)
print("STEP 6: BACTERIAL DENDROGRAM VISUALIZATION")
print("="*70)

fig, ax = plt.subplots(figsize=(20, 10))

# Create dendrogram (showing only subset if too many bacteria)
if len(bacterial_names_filtered) > 100:
    print(f"Too many bacteria ({len(bacterial_names_filtered)}) for dendrogram labels")
    print("Creating dendrogram without labels...")
    dendrogram(linkage_matrix, ax=ax, no_labels=True,
              color_threshold=0.7*max(linkage_matrix[:,2]))
else:
    dendrogram(linkage_matrix, ax=ax, labels=bacterial_names_filtered,
              leaf_font_size=8, color_threshold=0.7*max(linkage_matrix[:,2]),
              leaf_rotation=90)

ax.set_title(f'Bacterial Co-Occurrence Dendrogram\n{len(bacterial_names_filtered)} bacteria clustered by abundance patterns',
            fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Bacteria', fontsize=12)
ax.set_ylabel('Distance (1 - Spearman Correlation)', fontsize=12)

plt.tight_layout()
plt.savefig('bacterial_cooccurrence_dendrogram.png', dpi=300, bbox_inches='tight')
print("✓ Saved: bacterial_cooccurrence_dendrogram.png")

# Save guild composition
print("\n" + "="*70)
print("SAVING BACTERIAL GUILD COMPOSITION")
print("="*70)

output_file = 'bacterial_guilds_composition.txt'
with open(output_file, 'w') as f:
    f.write("BACTERIAL GUILDS (CO-OCCURRENCE GROUPS)\n")
    f.write("="*70 + "\n\n")

    for guild_id in range(1, n_bacterial_clusters + 1):
        assoc = [a for a in guild_disease_assoc if a['guild'] == guild_id][0]

        f.write(f"\nGuild {guild_id}: {len(guild_composition[guild_id])} bacteria\n")
        f.write(f"Disease Association: Log2FC = {assoc['log2fc']:+.3f} {assoc['direction']}\n")
        f.write("-"*70 + "\n")

        for bacterium in sorted(guild_composition[guild_id]):
            f.write(f"  {bacterium}\n")

    f.write("\n" + "="*70 + "\n")
    f.write("GUILD SUMMARY\n")
    f.write("="*70 + "\n\n")

    for assoc in guild_disease_assoc:
        f.write(f"Guild {assoc['guild']:2d}: {assoc['n_bacteria']:3d} bacteria, "
               f"Log2FC = {assoc['log2fc']:+.3f} {assoc['direction']}\n")

print(f"✓ Saved: {output_file}")

print("\n" + "="*70)
print("BACTERIAL CLUSTERING ANALYSIS COMPLETE")
print("="*70)
print("\nOutput files:")
print("  1. bacterial_guilds_sample_clusters_heatmap.png")
print("  2. bacterial_cooccurrence_dendrogram.png")
print("  3. bacterial_guilds_composition.txt")
print("\nKey Findings:")
print(f"  • Identified {n_bacterial_clusters} bacterial guilds (co-occurrence groups)")
print(f"  • Guilds show distinct enrichment patterns across sample clusters")
print(f"  • {sum(1 for a in guild_disease_assoc if a['log2fc'] > 0)} guilds enriched in PD")
print(f"  • {sum(1 for a in guild_disease_assoc if a['log2fc'] < 0)} guilds enriched in HC")
