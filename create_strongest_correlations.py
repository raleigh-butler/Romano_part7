import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.rcParams['figure.dpi'] = 300

# Load data
print("Loading data...")
metrics_16s = pd.read_csv('biomarker_metrics_16s.tsv', sep='\t')
metrics_smg = pd.read_csv('biomarker_metrics_smg.tsv', sep='\t')
data_16s = pd.read_csv('16s_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')
data_smg = pd.read_csv('smg_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')

# Colors
color_16s = '#0072b2'
color_smg = '#d55e00'

# =============================================================================
# 1. Find and Display Strongest Correlations - Biomarker Level
# =============================================================================
def find_strongest_correlations(metrics_df, dataset_name):
    """Find all pairwise correlations and rank by strength"""

    # Filter to biomarkers appearing >= 5 times
    filtered = metrics_df[metrics_df['frequency'] >= 5].copy()

    # Select numeric metrics
    metric_cols = ['frequency', 'avg_shap', 'avg_auc', 'avg_youden',
                   'shap_std', 'robustness', 'impact_score']

    correlations = []

    # Calculate all pairwise correlations
    for i, col1 in enumerate(metric_cols):
        for col2 in metric_cols[i+1:]:
            r, p = stats.pearsonr(filtered[col1], filtered[col2])
            correlations.append({
                'Metric 1': col1,
                'Metric 2': col2,
                'Correlation (r)': r,
                'P-value': p,
                'Abs Correlation': abs(r)
            })

    corr_df = pd.DataFrame(correlations).sort_values('Abs Correlation', ascending=False)

    print(f"\n{dataset_name} - Top 10 Strongest Correlations (Biomarker Metrics):")
    print("="*80)
    for idx, row in corr_df.head(10).iterrows():
        print(f"{row['Metric 1']} vs {row['Metric 2']}: r = {row['Correlation (r)']:.4f}, p = {row['P-value']:.2e}")

    return corr_df

corr_16s_bio = find_strongest_correlations(metrics_16s, "16S rRNA")
corr_smg_bio = find_strongest_correlations(metrics_smg, "SMG")

# =============================================================================
# 2. Find Strongest Correlations - Combination Level
# =============================================================================
def find_combination_correlations(df, dataset_name):
    """Find correlations in combination-level metrics"""

    metric_cols = ['auc', 'youdens_index', 'size', 'up_in_pd_count',
                   'down_in_pd_count']

    correlations = []

    for i, col1 in enumerate(metric_cols):
        for col2 in metric_cols[i+1:]:
            r, p = stats.pearsonr(df[col1], df[col2])
            correlations.append({
                'Metric 1': col1,
                'Metric 2': col2,
                'Correlation (r)': r,
                'P-value': p,
                'Abs Correlation': abs(r)
            })

    corr_df = pd.DataFrame(correlations).sort_values('Abs Correlation', ascending=False)

    print(f"\n{dataset_name} - Top Correlations (Combination Metrics):")
    print("="*80)
    for idx, row in corr_df.head(10).iterrows():
        print(f"{row['Metric 1']} vs {row['Metric 2']}: r = {row['Correlation (r)']:.4f}, p = {row['P-value']:.2e}")

    return corr_df

corr_16s_combo = find_combination_correlations(data_16s, "16S rRNA")
corr_smg_combo = find_combination_correlations(data_smg, "SMG")

# =============================================================================
# 3. Visualize Top 6 Strongest Correlations - 16S Biomarker Level
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(30, 18))
axes = axes.flatten()

filtered_16s = metrics_16s[metrics_16s['frequency'] >= 5]

for idx, (_, row) in enumerate(corr_16s_bio.head(6).iterrows()):
    ax = axes[idx]

    col1 = row['Metric 1']
    col2 = row['Metric 2']
    r = row['Correlation (r)']
    p = row['P-value']

    ax.scatter(filtered_16s[col1], filtered_16s[col2],
              s=120, c=color_16s, alpha=0.6, edgecolors='black', linewidth=1)

    # Add trendline
    z = np.polyfit(filtered_16s[col1], filtered_16s[col2], 1)
    p_line = np.poly1d(z)
    ax.plot(filtered_16s[col1], p_line(filtered_16s[col1]),
           "r--", alpha=0.8, linewidth=3)

    ax.set_xlabel(col1.replace('_', ' ').title(), fontsize=15, fontweight='bold')
    ax.set_ylabel(col2.replace('_', ' ').title(), fontsize=15, fontweight='bold')
    ax.set_title(f'r = {r:.4f}, p = {p:.2e}', fontsize=16, fontweight='bold')
    ax.grid(alpha=0.3)

fig.suptitle('16S rRNA: Top 6 Strongest Biomarker Metric Correlations\n(Biomarkers appearing ≥5 times)',
            fontsize=22, fontweight='bold', y=0.998)
plt.tight_layout()
plt.savefig('viz_16s_strongest_correlations.png', bbox_inches='tight', dpi=300)
print("\n✓ Saved: viz_16s_strongest_correlations.png")
plt.close()

# =============================================================================
# 4. Visualize Top 6 Strongest Correlations - SMG Biomarker Level
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(30, 18))
axes = axes.flatten()

filtered_smg = metrics_smg[metrics_smg['frequency'] >= 5]

for idx, (_, row) in enumerate(corr_smg_bio.head(6).iterrows()):
    ax = axes[idx]

    col1 = row['Metric 1']
    col2 = row['Metric 2']
    r = row['Correlation (r)']
    p = row['P-value']

    ax.scatter(filtered_smg[col1], filtered_smg[col2],
              s=120, c=color_smg, alpha=0.6, edgecolors='black', linewidth=1)

    # Add trendline
    z = np.polyfit(filtered_smg[col1], filtered_smg[col2], 1)
    p_line = np.poly1d(z)
    ax.plot(filtered_smg[col1], p_line(filtered_smg[col1]),
           "r--", alpha=0.8, linewidth=3)

    ax.set_xlabel(col1.replace('_', ' ').title(), fontsize=15, fontweight='bold')
    ax.set_ylabel(col2.replace('_', ' ').title(), fontsize=15, fontweight='bold')
    ax.set_title(f'r = {r:.4f}, p = {p:.2e}', fontsize=16, fontweight='bold')
    ax.grid(alpha=0.3)

fig.suptitle('Shotgun Metagenomics: Top 6 Strongest Biomarker Metric Correlations\n(Biomarkers appearing ≥5 times)',
            fontsize=22, fontweight='bold', y=0.998)
plt.tight_layout()
plt.savefig('viz_smg_strongest_correlations.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_smg_strongest_correlations.png")
plt.close()

# =============================================================================
# 5. Bar Chart of Correlation Strengths - Top 15
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(28, 12))

# 16S
top15_16s = corr_16s_bio.head(15)
labels_16s = [f"{row['Metric 1']} vs\n{row['Metric 2']}"
              for _, row in top15_16s.iterrows()]
colors_16s = ['#e74c3c' if r < 0 else '#2ecc71'
              for r in top15_16s['Correlation (r)']]

y_pos = np.arange(len(top15_16s))
axes[0].barh(y_pos, top15_16s['Correlation (r)'], color=colors_16s, alpha=0.7,
            edgecolor='black', linewidth=1)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(labels_16s, fontsize=10)
axes[0].set_xlabel('Pearson Correlation (r)', fontsize=16, fontweight='bold')
axes[0].set_title('16S rRNA: Top 15 Strongest Correlations\n(Green = Positive, Red = Negative)',
                 fontsize=18, fontweight='bold')
axes[0].axvline(x=0, color='black', linestyle='-', linewidth=1)
axes[0].invert_yaxis()
axes[0].grid(axis='x', alpha=0.3)

# Add correlation values
for i, (idx, row) in enumerate(top15_16s.iterrows()):
    x_pos = row['Correlation (r)'] + (0.02 if row['Correlation (r)'] > 0 else -0.02)
    ha = 'left' if row['Correlation (r)'] > 0 else 'right'
    axes[0].text(x_pos, i, f"{row['Correlation (r)']:.3f}",
                va='center', ha=ha, fontsize=10, fontweight='bold')

# SMG
top15_smg = corr_smg_bio.head(15)
labels_smg = [f"{row['Metric 1']} vs\n{row['Metric 2']}"
              for _, row in top15_smg.iterrows()]
colors_smg = ['#e74c3c' if r < 0 else '#2ecc71'
              for r in top15_smg['Correlation (r)']]

y_pos = np.arange(len(top15_smg))
axes[1].barh(y_pos, top15_smg['Correlation (r)'], color=colors_smg, alpha=0.7,
            edgecolor='black', linewidth=1)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(labels_smg, fontsize=10)
axes[1].set_xlabel('Pearson Correlation (r)', fontsize=16, fontweight='bold')
axes[1].set_title('Shotgun Metagenomics: Top 15 Strongest Correlations\n(Green = Positive, Red = Negative)',
                 fontsize=18, fontweight='bold')
axes[1].axvline(x=0, color='black', linestyle='-', linewidth=1)
axes[1].invert_yaxis()
axes[1].grid(axis='x', alpha=0.3)

# Add correlation values
for i, (idx, row) in enumerate(top15_smg.iterrows()):
    x_pos = row['Correlation (r)'] + (0.02 if row['Correlation (r)'] > 0 else -0.02)
    ha = 'left' if row['Correlation (r)'] > 0 else 'right'
    axes[1].text(x_pos, i, f"{row['Correlation (r)']:.3f}",
                va='center', ha=ha, fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('viz_correlation_strength_ranking.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_correlation_strength_ranking.png")
plt.close()

# Save correlation tables
corr_16s_bio.to_csv('correlations_16s_biomarkers.tsv', sep='\t', index=False)
corr_smg_bio.to_csv('correlations_smg_biomarkers.tsv', sep='\t', index=False)
corr_16s_combo.to_csv('correlations_16s_combinations.tsv', sep='\t', index=False)
corr_smg_combo.to_csv('correlations_smg_combinations.tsv', sep='\t', index=False)

print("\n✓ Saved correlation tables:")
print("  - correlations_16s_biomarkers.tsv")
print("  - correlations_smg_biomarkers.tsv")
print("  - correlations_16s_combinations.tsv")
print("  - correlations_smg_combinations.tsv")

print("\n" + "="*60)
print("Strongest correlation visualizations created successfully!")
print("="*60)
