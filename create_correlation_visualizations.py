import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.rcParams['figure.dpi'] = 300

# Load biomarker metrics
print("Loading biomarker metrics...")
metrics_16s = pd.read_csv('biomarker_metrics_16s.tsv', sep='\t')
metrics_smg = pd.read_csv('biomarker_metrics_smg.tsv', sep='\t')

print(f"16S: {len(metrics_16s)} biomarkers")
print(f"SMG: {len(metrics_smg)} biomarkers")

# Load combination data
data_16s = pd.read_csv('16s_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')
data_smg = pd.read_csv('smg_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')

# Color scheme
color_16s = '#0072b2'
color_smg = '#d55e00'

# =============================================================================
# 1. Pairwise Correlation Matrix - Biomarker Metrics
# =============================================================================
def create_correlation_matrix(metrics, title, filename, color):
    """Create correlation matrix for biomarker metrics"""

    # Select metrics to correlate (only numeric, frequency >= 5 for meaningful stats)
    freq_filtered = metrics[metrics['frequency'] >= 5].copy()

    corr_data = freq_filtered[['frequency', 'avg_shap', 'avg_auc', 'avg_youden',
                                'shap_std', 'robustness', 'impact_score']]

    # Calculate correlation matrix
    corr_matrix = corr_data.corr()

    fig, ax = plt.subplots(figsize=(14, 12))

    # Create heatmap with custom colormap
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')

    # Set ticks
    ax.set_xticks(np.arange(len(corr_matrix.columns)))
    ax.set_yticks(np.arange(len(corr_matrix.columns)))
    ax.set_xticklabels(corr_matrix.columns, fontsize=14, rotation=45, ha='right')
    ax.set_yticklabels(corr_matrix.columns, fontsize=14)

    # Add correlation values
    for i in range(len(corr_matrix.columns)):
        for j in range(len(corr_matrix.columns)):
            text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=13,
                          fontweight='bold')

    ax.set_title(title, fontsize=18, fontweight='bold', pad=20)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Correlation Coefficient', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✓ Saved: {filename}")
    plt.close()

create_correlation_matrix(metrics_16s,
                          '16S rRNA: Biomarker Metrics Correlation Matrix\n(Biomarkers appearing ≥5 times)',
                          'viz_16s_correlation_matrix.png',
                          color_16s)

create_correlation_matrix(metrics_smg,
                          'Shotgun Metagenomics: Biomarker Metrics Correlation Matrix\n(Biomarkers appearing ≥5 times)',
                          'viz_smg_correlation_matrix.png',
                          color_smg)

# =============================================================================
# 2. Multiple Correlation Scatterplots - 16S
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(30, 18))

freq_filtered_16s = metrics_16s[metrics_16s['frequency'] >= 5]

# Frequency vs Avg SHAP
axes[0,0].scatter(freq_filtered_16s['frequency'], freq_filtered_16s['avg_shap'],
                 s=100, c=color_16s, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_16s['frequency'], freq_filtered_16s['avg_shap'])
axes[0,0].set_xlabel('Frequency', fontsize=15, fontweight='bold')
axes[0,0].set_ylabel('Average SHAP Importance', fontsize=15, fontweight='bold')
axes[0,0].set_title(f'Frequency vs Avg SHAP\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[0,0].grid(alpha=0.3)
# Add trendline
z = np.polyfit(freq_filtered_16s['frequency'], freq_filtered_16s['avg_shap'], 1)
p_line = np.poly1d(z)
axes[0,0].plot(freq_filtered_16s['frequency'], p_line(freq_filtered_16s['frequency']),
              "r--", alpha=0.8, linewidth=2)

# Frequency vs Avg AUC
axes[0,1].scatter(freq_filtered_16s['frequency'], freq_filtered_16s['avg_auc'],
                 s=100, c=color_16s, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_16s['frequency'], freq_filtered_16s['avg_auc'])
axes[0,1].set_xlabel('Frequency', fontsize=15, fontweight='bold')
axes[0,1].set_ylabel('Average AUC', fontsize=15, fontweight='bold')
axes[0,1].set_title(f'Frequency vs Avg AUC\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[0,1].grid(alpha=0.3)
z = np.polyfit(freq_filtered_16s['frequency'], freq_filtered_16s['avg_auc'], 1)
p_line = np.poly1d(z)
axes[0,1].plot(freq_filtered_16s['frequency'], p_line(freq_filtered_16s['frequency']),
              "r--", alpha=0.8, linewidth=2)

# Avg SHAP vs Avg AUC
axes[0,2].scatter(freq_filtered_16s['avg_shap'], freq_filtered_16s['avg_auc'],
                 s=100, c=color_16s, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_16s['avg_shap'], freq_filtered_16s['avg_auc'])
axes[0,2].set_xlabel('Average SHAP Importance', fontsize=15, fontweight='bold')
axes[0,2].set_ylabel('Average AUC', fontsize=15, fontweight='bold')
axes[0,2].set_title(f'Avg SHAP vs Avg AUC\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[0,2].grid(alpha=0.3)
z = np.polyfit(freq_filtered_16s['avg_shap'], freq_filtered_16s['avg_auc'], 1)
p_line = np.poly1d(z)
axes[0,2].plot(freq_filtered_16s['avg_shap'], p_line(freq_filtered_16s['avg_shap']),
              "r--", alpha=0.8, linewidth=2)

# Robustness vs Avg AUC
axes[1,0].scatter(freq_filtered_16s['robustness'], freq_filtered_16s['avg_auc'],
                 s=100, c=color_16s, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_16s['robustness'], freq_filtered_16s['avg_auc'])
axes[1,0].set_xlabel('Robustness (SHAP Consistency)', fontsize=15, fontweight='bold')
axes[1,0].set_ylabel('Average AUC', fontsize=15, fontweight='bold')
axes[1,0].set_title(f'Robustness vs Avg AUC\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[1,0].grid(alpha=0.3)
z = np.polyfit(freq_filtered_16s['robustness'], freq_filtered_16s['avg_auc'], 1)
p_line = np.poly1d(z)
axes[1,0].plot(freq_filtered_16s['robustness'], p_line(freq_filtered_16s['robustness']),
              "r--", alpha=0.8, linewidth=2)

# Impact Score vs Avg AUC
axes[1,1].scatter(freq_filtered_16s['impact_score'], freq_filtered_16s['avg_auc'],
                 s=100, c=color_16s, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_16s['impact_score'], freq_filtered_16s['avg_auc'])
axes[1,1].set_xlabel('Impact Score', fontsize=15, fontweight='bold')
axes[1,1].set_ylabel('Average AUC', fontsize=15, fontweight='bold')
axes[1,1].set_title(f'Impact Score vs Avg AUC\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[1,1].grid(alpha=0.3)
z = np.polyfit(freq_filtered_16s['impact_score'], freq_filtered_16s['avg_auc'], 1)
p_line = np.poly1d(z)
axes[1,1].plot(freq_filtered_16s['impact_score'], p_line(freq_filtered_16s['impact_score']),
              "r--", alpha=0.8, linewidth=2)

# SHAP Std vs Frequency
axes[1,2].scatter(freq_filtered_16s['frequency'], freq_filtered_16s['shap_std'],
                 s=100, c=color_16s, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_16s['frequency'], freq_filtered_16s['shap_std'])
axes[1,2].set_xlabel('Frequency', fontsize=15, fontweight='bold')
axes[1,2].set_ylabel('SHAP Std Dev (Variability)', fontsize=15, fontweight='bold')
axes[1,2].set_title(f'Frequency vs SHAP Variability\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[1,2].grid(alpha=0.3)
z = np.polyfit(freq_filtered_16s['frequency'], freq_filtered_16s['shap_std'], 1)
p_line = np.poly1d(z)
axes[1,2].plot(freq_filtered_16s['frequency'], p_line(freq_filtered_16s['frequency']),
              "r--", alpha=0.8, linewidth=2)

fig.suptitle('16S rRNA: Biomarker Metric Correlations (n ≥ 5 appearances)',
             fontsize=22, fontweight='bold', y=0.998)
plt.tight_layout()
plt.savefig('viz_16s_correlations_multi.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_16s_correlations_multi.png")
plt.close()

# =============================================================================
# 3. Multiple Correlation Scatterplots - SMG
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(30, 18))

freq_filtered_smg = metrics_smg[metrics_smg['frequency'] >= 5]

# Frequency vs Avg SHAP
axes[0,0].scatter(freq_filtered_smg['frequency'], freq_filtered_smg['avg_shap'],
                 s=100, c=color_smg, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_smg['frequency'], freq_filtered_smg['avg_shap'])
axes[0,0].set_xlabel('Frequency', fontsize=15, fontweight='bold')
axes[0,0].set_ylabel('Average SHAP Importance', fontsize=15, fontweight='bold')
axes[0,0].set_title(f'Frequency vs Avg SHAP\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[0,0].grid(alpha=0.3)
z = np.polyfit(freq_filtered_smg['frequency'], freq_filtered_smg['avg_shap'], 1)
p_line = np.poly1d(z)
axes[0,0].plot(freq_filtered_smg['frequency'], p_line(freq_filtered_smg['frequency']),
              "r--", alpha=0.8, linewidth=2)

# Frequency vs Avg AUC
axes[0,1].scatter(freq_filtered_smg['frequency'], freq_filtered_smg['avg_auc'],
                 s=100, c=color_smg, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_smg['frequency'], freq_filtered_smg['avg_auc'])
axes[0,1].set_xlabel('Frequency', fontsize=15, fontweight='bold')
axes[0,1].set_ylabel('Average AUC', fontsize=15, fontweight='bold')
axes[0,1].set_title(f'Frequency vs Avg AUC\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[0,1].grid(alpha=0.3)
z = np.polyfit(freq_filtered_smg['frequency'], freq_filtered_smg['avg_auc'], 1)
p_line = np.poly1d(z)
axes[0,1].plot(freq_filtered_smg['frequency'], p_line(freq_filtered_smg['frequency']),
              "r--", alpha=0.8, linewidth=2)

# Avg SHAP vs Avg AUC
axes[0,2].scatter(freq_filtered_smg['avg_shap'], freq_filtered_smg['avg_auc'],
                 s=100, c=color_smg, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_smg['avg_shap'], freq_filtered_smg['avg_auc'])
axes[0,2].set_xlabel('Average SHAP Importance', fontsize=15, fontweight='bold')
axes[0,2].set_ylabel('Average AUC', fontsize=15, fontweight='bold')
axes[0,2].set_title(f'Avg SHAP vs Avg AUC\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[0,2].grid(alpha=0.3)
z = np.polyfit(freq_filtered_smg['avg_shap'], freq_filtered_smg['avg_auc'], 1)
p_line = np.poly1d(z)
axes[0,2].plot(freq_filtered_smg['avg_shap'], p_line(freq_filtered_smg['avg_shap']),
              "r--", alpha=0.8, linewidth=2)

# Robustness vs Avg AUC
axes[1,0].scatter(freq_filtered_smg['robustness'], freq_filtered_smg['avg_auc'],
                 s=100, c=color_smg, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_smg['robustness'], freq_filtered_smg['avg_auc'])
axes[1,0].set_xlabel('Robustness (SHAP Consistency)', fontsize=15, fontweight='bold')
axes[1,0].set_ylabel('Average AUC', fontsize=15, fontweight='bold')
axes[1,0].set_title(f'Robustness vs Avg AUC\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[1,0].grid(alpha=0.3)
z = np.polyfit(freq_filtered_smg['robustness'], freq_filtered_smg['avg_auc'], 1)
p_line = np.poly1d(z)
axes[1,0].plot(freq_filtered_smg['robustness'], p_line(freq_filtered_smg['robustness']),
              "r--", alpha=0.8, linewidth=2)

# Impact Score vs Avg AUC
axes[1,1].scatter(freq_filtered_smg['impact_score'], freq_filtered_smg['avg_auc'],
                 s=100, c=color_smg, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_smg['impact_score'], freq_filtered_smg['avg_auc'])
axes[1,1].set_xlabel('Impact Score', fontsize=15, fontweight='bold')
axes[1,1].set_ylabel('Average AUC', fontsize=15, fontweight='bold')
axes[1,1].set_title(f'Impact Score vs Avg AUC\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[1,1].grid(alpha=0.3)
z = np.polyfit(freq_filtered_smg['impact_score'], freq_filtered_smg['avg_auc'], 1)
p_line = np.poly1d(z)
axes[1,1].plot(freq_filtered_smg['impact_score'], p_line(freq_filtered_smg['impact_score']),
              "r--", alpha=0.8, linewidth=2)

# SHAP Std vs Frequency
axes[1,2].scatter(freq_filtered_smg['frequency'], freq_filtered_smg['shap_std'],
                 s=100, c=color_smg, alpha=0.6, edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(freq_filtered_smg['frequency'], freq_filtered_smg['shap_std'])
axes[1,2].set_xlabel('Frequency', fontsize=15, fontweight='bold')
axes[1,2].set_ylabel('SHAP Std Dev (Variability)', fontsize=15, fontweight='bold')
axes[1,2].set_title(f'Frequency vs SHAP Variability\nr = {r:.3f}, p = {p:.3e}', fontsize=16, fontweight='bold')
axes[1,2].grid(alpha=0.3)
z = np.polyfit(freq_filtered_smg['frequency'], freq_filtered_smg['shap_std'], 1)
p_line = np.poly1d(z)
axes[1,2].plot(freq_filtered_smg['frequency'], p_line(freq_filtered_smg['frequency']),
              "r--", alpha=0.8, linewidth=2)

fig.suptitle('Shotgun Metagenomics: Biomarker Metric Correlations (n ≥ 5 appearances)',
             fontsize=22, fontweight='bold', y=0.998)
plt.tight_layout()
plt.savefig('viz_smg_correlations_multi.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_smg_correlations_multi.png")
plt.close()

# =============================================================================
# 4. Combination-level Correlations
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(24, 20))

# 16S - AUC vs Youden's Index
axes[0,0].scatter(data_16s['auc'], data_16s['youdens_index'],
                 s=data_16s['size']*5, c=color_16s, alpha=0.6,
                 edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(data_16s['auc'], data_16s['youdens_index'])
axes[0,0].set_xlabel('AUC', fontsize=16, fontweight='bold')
axes[0,0].set_ylabel("Youden's Index", fontsize=16, fontweight='bold')
axes[0,0].set_title(f'16S: AUC vs Youden\'s Index\nr = {r:.3f}, p = {p:.3e}',
                   fontsize=17, fontweight='bold')
axes[0,0].grid(alpha=0.3)
z = np.polyfit(data_16s['auc'], data_16s['youdens_index'], 1)
p_line = np.poly1d(z)
axes[0,0].plot(data_16s['auc'], p_line(data_16s['auc']), "r--", alpha=0.8, linewidth=2)

# 16S - Size vs AUC
axes[0,1].scatter(data_16s['size'], data_16s['auc'],
                 s=100, c=color_16s, alpha=0.6,
                 edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(data_16s['size'], data_16s['auc'])
axes[0,1].set_xlabel('Combination Size', fontsize=16, fontweight='bold')
axes[0,1].set_ylabel('AUC', fontsize=16, fontweight='bold')
axes[0,1].set_title(f'16S: Combination Size vs AUC\nr = {r:.3f}, p = {p:.3e}',
                   fontsize=17, fontweight='bold')
axes[0,1].grid(alpha=0.3)
z = np.polyfit(data_16s['size'], data_16s['auc'], 1)
p_line = np.poly1d(z)
axes[0,1].plot(data_16s['size'], p_line(data_16s['size']), "r--", alpha=0.8, linewidth=2)

# SMG - AUC vs Youden's Index
axes[1,0].scatter(data_smg['auc'], data_smg['youdens_index'],
                 s=data_smg['size']*5, c=color_smg, alpha=0.6,
                 edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(data_smg['auc'], data_smg['youdens_index'])
axes[1,0].set_xlabel('AUC', fontsize=16, fontweight='bold')
axes[1,0].set_ylabel("Youden's Index", fontsize=16, fontweight='bold')
axes[1,0].set_title(f'SMG: AUC vs Youden\'s Index\nr = {r:.3f}, p = {p:.3e}',
                   fontsize=17, fontweight='bold')
axes[1,0].grid(alpha=0.3)
z = np.polyfit(data_smg['auc'], data_smg['youdens_index'], 1)
p_line = np.poly1d(z)
axes[1,0].plot(data_smg['auc'], p_line(data_smg['auc']), "r--", alpha=0.8, linewidth=2)

# SMG - Size vs AUC
axes[1,1].scatter(data_smg['size'], data_smg['auc'],
                 s=100, c=color_smg, alpha=0.6,
                 edgecolors='black', linewidth=0.5)
r, p = stats.pearsonr(data_smg['size'], data_smg['auc'])
axes[1,1].set_xlabel('Combination Size', fontsize=16, fontweight='bold')
axes[1,1].set_ylabel('AUC', fontsize=16, fontweight='bold')
axes[1,1].set_title(f'SMG: Combination Size vs AUC\nr = {r:.3f}, p = {p:.3e}',
                   fontsize=17, fontweight='bold')
axes[1,1].grid(alpha=0.3)
z = np.polyfit(data_smg['size'], data_smg['auc'], 1)
p_line = np.poly1d(z)
axes[1,1].plot(data_smg['size'], p_line(data_smg['size']), "r--", alpha=0.8, linewidth=2)

fig.suptitle('Combination-Level Metric Correlations',
             fontsize=22, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('viz_combination_correlations.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_combination_correlations.png")
plt.close()

print("\n" + "="*60)
print("All correlation visualizations created successfully!")
print("="*60)
