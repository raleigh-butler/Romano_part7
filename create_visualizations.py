import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300

# Load data
print("Loading data...")
data_16s = pd.read_csv('16s_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')
data_smg = pd.read_csv('smg_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')

print(f"16S data: {len(data_16s)} combinations")
print(f"SMG data: {len(data_smg)} combinations")

# =============================================================================
# 1. Top 20 Combinations by AUC - Comparison between 16S and SMG
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# 16S top 20
top20_16s = data_16s.head(20).copy()
top20_16s['combo_label'] = [f"Rank {i+1}" for i in range(len(top20_16s))]
colors_16s = ['#d55e00' if x == 'PD-elevated' else '#0072b2' if x == 'Healthy-elevated' else '#999999'
              for x in top20_16s['predominant_direction']]

axes[0].barh(range(len(top20_16s)), top20_16s['auc'], color=colors_16s, alpha=0.7)
axes[0].set_yticks(range(len(top20_16s)))
axes[0].set_yticklabels(top20_16s['combo_label'], fontsize=9)
axes[0].set_xlabel('AUC', fontsize=12, fontweight='bold')
axes[0].set_title('16S: Top 20 Biomarker Combinations by AUC', fontsize=14, fontweight='bold')
axes[0].axvline(x=0.7, color='gray', linestyle='--', alpha=0.5, label='AUC = 0.7')
axes[0].invert_yaxis()
axes[0].set_xlim([0.75, 0.80])

# SMG top 20
top20_smg = data_smg.head(20).copy()
top20_smg['combo_label'] = [f"Rank {i+1}" for i in range(len(top20_smg))]
colors_smg = ['#d55e00' if x == 'PD-elevated' else '#0072b2' if x == 'Healthy-elevated' else '#999999'
              for x in top20_smg['predominant_direction']]

axes[1].barh(range(len(top20_smg)), top20_smg['auc'], color=colors_smg, alpha=0.7)
axes[1].set_yticks(range(len(top20_smg)))
axes[1].set_yticklabels(top20_smg['combo_label'], fontsize=9)
axes[1].set_xlabel('AUC', fontsize=12, fontweight='bold')
axes[1].set_title('SMG: Top 20 Biomarker Combinations by AUC', fontsize=14, fontweight='bold')
axes[1].axvline(x=0.6, color='gray', linestyle='--', alpha=0.5, label='AUC = 0.6')
axes[1].invert_yaxis()

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#d55e00', alpha=0.7, label='PD-elevated'),
                   Patch(facecolor='#0072b2', alpha=0.7, label='Healthy-elevated'),
                   Patch(facecolor='#999999', alpha=0.7, label='Mixed')]
fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=11)

plt.tight_layout()
plt.savefig('viz_1_top20_combinations_comparison.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_1_top20_combinations_comparison.png")
plt.close()

# =============================================================================
# 2. AUC vs Youden's Index - Effect Size Correlation
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 16S
for direction in data_16s['predominant_direction'].unique():
    subset = data_16s[data_16s['predominant_direction'] == direction]
    color = '#d55e00' if direction == 'PD-elevated' else '#0072b2' if direction == 'Healthy-elevated' else '#999999'
    axes[0].scatter(subset['auc'], subset['youdens_index'],
                   alpha=0.5, s=30, color=color, label=direction)

axes[0].set_xlabel('AUC (Effect Size)', fontsize=12, fontweight='bold')
axes[0].set_ylabel("Youden's Index", fontsize=12, fontweight='bold')
axes[0].set_title('16S: AUC vs Youden\'s Index', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# SMG
for direction in data_smg['predominant_direction'].unique():
    subset = data_smg[data_smg['predominant_direction'] == direction]
    color = '#d55e00' if direction == 'PD-elevated' else '#0072b2' if direction == 'Healthy-elevated' else '#999999'
    axes[1].scatter(subset['auc'], subset['youdens_index'],
                   alpha=0.5, s=30, color=color, label=direction)

axes[1].set_xlabel('AUC (Effect Size)', fontsize=12, fontweight='bold')
axes[1].set_ylabel("Youden's Index", fontsize=12, fontweight='bold')
axes[1].set_title('SMG: AUC vs Youden\'s Index', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('viz_2_auc_vs_youdens_correlation.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_2_auc_vs_youdens_correlation.png")
plt.close()

# =============================================================================
# 3. Combination Size vs AUC - Robustness Analysis
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 16S
for direction in data_16s['predominant_direction'].unique():
    subset = data_16s[data_16s['predominant_direction'] == direction]
    color = '#d55e00' if direction == 'PD-elevated' else '#0072b2' if direction == 'Healthy-elevated' else '#999999'
    axes[0].scatter(subset['size'], subset['auc'],
                   alpha=0.4, s=40, color=color, label=direction)

axes[0].set_xlabel('Combination Size (Number of Biomarkers)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('AUC', fontsize=12, fontweight='bold')
axes[0].set_title('16S: Combination Size vs AUC', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# SMG
for direction in data_smg['predominant_direction'].unique():
    subset = data_smg[data_smg['predominant_direction'] == direction]
    color = '#d55e00' if direction == 'PD-elevated' else '#0072b2' if direction == 'Healthy-elevated' else '#999999'
    axes[1].scatter(subset['size'], subset['auc'],
                   alpha=0.4, s=40, color=color, label=direction)

axes[1].set_xlabel('Combination Size (Number of Biomarkers)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('AUC', fontsize=12, fontweight='bold')
axes[1].set_title('SMG: Combination Size vs AUC', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('viz_3_combination_size_vs_auc.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_3_combination_size_vs_auc.png")
plt.close()

# =============================================================================
# 4. Direction Analysis - Distribution of Biomarker Directions
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 16S - Direction Distribution
direction_counts_16s = data_16s['predominant_direction'].value_counts()
colors = ['#d55e00' if 'PD' in x else '#0072b2' if 'Healthy' in x else '#999999' for x in direction_counts_16s.index]
axes[0,0].bar(range(len(direction_counts_16s)), direction_counts_16s.values, color=colors, alpha=0.7)
axes[0,0].set_xticks(range(len(direction_counts_16s)))
axes[0,0].set_xticklabels(direction_counts_16s.index, rotation=45, ha='right')
axes[0,0].set_ylabel('Count', fontsize=11, fontweight='bold')
axes[0,0].set_title('16S: Direction Distribution', fontsize=12, fontweight='bold')
axes[0,0].grid(axis='y', alpha=0.3)

# SMG - Direction Distribution
direction_counts_smg = data_smg['predominant_direction'].value_counts()
colors = ['#d55e00' if 'PD' in x else '#0072b2' if 'Healthy' in x else '#999999' for x in direction_counts_smg.index]
axes[0,1].bar(range(len(direction_counts_smg)), direction_counts_smg.values, color=colors, alpha=0.7)
axes[0,1].set_xticks(range(len(direction_counts_smg)))
axes[0,1].set_xticklabels(direction_counts_smg.index, rotation=45, ha='right')
axes[0,1].set_ylabel('Count', fontsize=11, fontweight='bold')
axes[0,1].set_title('SMG: Direction Distribution', fontsize=12, fontweight='bold')
axes[0,1].grid(axis='y', alpha=0.3)

# 16S - Up vs Down in PD
axes[1,0].scatter(data_16s['up_in_pd_count'], data_16s['down_in_pd_count'],
                 c=data_16s['auc'], cmap='viridis', alpha=0.6, s=50)
axes[1,0].plot([0, 15], [0, 15], 'k--', alpha=0.3, linewidth=1)
axes[1,0].set_xlabel('Biomarkers Up in PD', fontsize=11, fontweight='bold')
axes[1,0].set_ylabel('Biomarkers Down in PD', fontsize=11, fontweight='bold')
axes[1,0].set_title('16S: Up vs Down in PD', fontsize=12, fontweight='bold')
axes[1,0].grid(alpha=0.3)

# SMG - Up vs Down in PD
scatter = axes[1,1].scatter(data_smg['up_in_pd_count'], data_smg['down_in_pd_count'],
                            c=data_smg['auc'], cmap='viridis', alpha=0.6, s=50)
axes[1,1].plot([0, 15], [0, 15], 'k--', alpha=0.3, linewidth=1)
axes[1,1].set_xlabel('Biomarkers Up in PD', fontsize=11, fontweight='bold')
axes[1,1].set_ylabel('Biomarkers Down in PD', fontsize=11, fontweight='bold')
axes[1,1].set_title('SMG: Up vs Down in PD', fontsize=12, fontweight='bold')
axes[1,1].grid(alpha=0.3)

# Colorbar
cbar = plt.colorbar(scatter, ax=axes[1,1])
cbar.set_label('AUC', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('viz_4_direction_analysis.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_4_direction_analysis.png")
plt.close()

# =============================================================================
# 5. Top Biomarkers by Frequency (Top 50)
# =============================================================================
def extract_biomarkers(df):
    all_biomarkers = []
    for biomarker_list in df['biomarker_list']:
        biomarkers = biomarker_list.split(';')
        all_biomarkers.extend(biomarkers)
    return Counter(all_biomarkers)

biomarker_freq_16s = extract_biomarkers(data_16s.head(100))
biomarker_freq_smg = extract_biomarkers(data_smg.head(100))

fig, axes = plt.subplots(1, 2, figsize=(16, 10))

# 16S - Top 30 biomarkers
top_30_16s = dict(biomarker_freq_16s.most_common(30))
axes[0].barh(range(len(top_30_16s)), list(top_30_16s.values()), color='steelblue', alpha=0.7)
axes[0].set_yticks(range(len(top_30_16s)))
axes[0].set_yticklabels(list(top_30_16s.keys()), fontsize=9)
axes[0].set_xlabel('Frequency in Top 100 Combinations', fontsize=12, fontweight='bold')
axes[0].set_title('16S: Top 30 Biomarkers by Frequency', fontsize=14, fontweight='bold')
axes[0].invert_yaxis()
axes[0].grid(axis='x', alpha=0.3)

# SMG - Top 30 biomarkers
top_30_smg = dict(biomarker_freq_smg.most_common(30))
axes[1].barh(range(len(top_30_smg)), list(top_30_smg.values()), color='coral', alpha=0.7)
axes[1].set_yticks(range(len(top_30_smg)))
axes[1].set_yticklabels(list(top_30_smg.keys()), fontsize=9)
axes[1].set_xlabel('Frequency in Top 100 Combinations', fontsize=12, fontweight='bold')
axes[1].set_title('SMG: Top 30 Biomarkers by Frequency', fontsize=14, fontweight='bold')
axes[1].invert_yaxis()
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('viz_5_top_biomarkers_frequency.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_5_top_biomarkers_frequency.png")
plt.close()

# =============================================================================
# 6. Average Fold Change Distribution
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 16S
axes[0].hist(data_16s['avg_fold_change'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
axes[0].axvline(data_16s['avg_fold_change'].median(), color='red', linestyle='--',
               linewidth=2, label=f'Median: {data_16s["avg_fold_change"].median():.3f}')
axes[0].set_xlabel('Average Fold Change', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
axes[0].set_title('16S: Distribution of Average Fold Change', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# SMG
axes[1].hist(data_smg['avg_fold_change'], bins=50, color='coral', alpha=0.7, edgecolor='black')
axes[1].axvline(data_smg['avg_fold_change'].median(), color='red', linestyle='--',
               linewidth=2, label=f'Median: {data_smg["avg_fold_change"].median():.3f}')
axes[1].set_xlabel('Average Fold Change', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
axes[1].set_title('SMG: Distribution of Average Fold Change', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('viz_6_fold_change_distribution.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_6_fold_change_distribution.png")
plt.close()

print("\n" + "="*60)
print("All visualizations created successfully!")
print("="*60)
