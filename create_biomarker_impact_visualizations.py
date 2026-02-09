import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.rcParams['figure.dpi'] = 300

# Load data
print("Loading data...")
data_16s = pd.read_csv('16s_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')
data_smg = pd.read_csv('smg_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')

print(f"16S data: {len(data_16s)} combinations")
print(f"SMG data: {len(data_smg)} combinations")

# Color scheme (colorblind-friendly)
color_16s = '#0072b2'
color_smg = '#d55e00'

# =============================================================================
# Extract biomarker-level metrics
# =============================================================================
def extract_biomarker_metrics(df, dataset_name):
    """Extract metrics for each biomarker across all combinations"""
    biomarker_data = defaultdict(lambda: {
        'frequency': 0,
        'total_shap': 0.0,
        'shap_values': [],
        'auc_values': [],
        'youden_values': [],
        'pd_elevated_count': 0,
        'healthy_elevated_count': 0,
        'mixed_count': 0
    })

    for idx, row in df.iterrows():
        # Get biomarkers in this combination
        biomarkers_list = row['biomarker_list'].split(';')

        # Parse SHAP importances
        shap_str = row['shap_importance']
        shap_dict = {}
        for part in shap_str.split(';'):
            if ':' in part:
                bio, imp = part.split(':')
                shap_dict[bio] = float(imp)

        # Update metrics for each biomarker
        for bio in biomarkers_list:
            biomarker_data[bio]['frequency'] += 1
            if bio in shap_dict:
                shap_val = shap_dict[bio]
                biomarker_data[bio]['total_shap'] += shap_val
                biomarker_data[bio]['shap_values'].append(shap_val)
            biomarker_data[bio]['auc_values'].append(row['auc'])
            biomarker_data[bio]['youden_values'].append(row['youdens_index'])

            # Track direction
            if row['predominant_direction'] == 'PD-elevated':
                biomarker_data[bio]['pd_elevated_count'] += 1
            elif row['predominant_direction'] == 'Healthy-elevated':
                biomarker_data[bio]['healthy_elevated_count'] += 1
            else:
                biomarker_data[bio]['mixed_count'] += 1

    # Calculate aggregate metrics
    results = []
    for bio, metrics in biomarker_data.items():
        avg_shap = metrics['total_shap'] / metrics['frequency'] if metrics['frequency'] > 0 else 0
        avg_auc = np.mean(metrics['auc_values']) if metrics['auc_values'] else 0
        avg_youden = np.mean(metrics['youden_values']) if metrics['youden_values'] else 0
        shap_std = np.std(metrics['shap_values']) if len(metrics['shap_values']) > 1 else 0

        # Robustness: consistency of SHAP values (lower std = more robust)
        robustness = 1 / (1 + shap_std) if shap_std > 0 else 1.0

        # Impact score: combination of frequency and average SHAP
        impact_score = metrics['frequency'] * avg_shap

        results.append({
            'biomarker': bio.replace('g__', ''),
            'frequency': metrics['frequency'],
            'avg_shap': avg_shap,
            'avg_auc': avg_auc,
            'avg_youden': avg_youden,
            'shap_std': shap_std,
            'robustness': robustness,
            'impact_score': impact_score,
            'pd_elevated_count': metrics['pd_elevated_count'],
            'healthy_elevated_count': metrics['healthy_elevated_count'],
            'mixed_count': metrics['mixed_count']
        })

    return pd.DataFrame(results).sort_values('impact_score', ascending=False)

print("\nExtracting biomarker metrics...")
biomarker_metrics_16s = extract_biomarker_metrics(data_16s, '16S')
biomarker_metrics_smg = extract_biomarker_metrics(data_smg, 'SMG')

print(f"16S: {len(biomarker_metrics_16s)} unique biomarkers")
print(f"SMG: {len(biomarker_metrics_smg)} unique biomarkers")

# =============================================================================
# 1. Impact Score vs Frequency - Top 30
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(28, 12))

# 16S
top30_16s = biomarker_metrics_16s.head(30)
y_pos = np.arange(len(top30_16s))
axes[0].barh(y_pos, top30_16s['impact_score'], color=color_16s, alpha=0.7)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(top30_16s['biomarker'], fontsize=11)
axes[0].set_xlabel('Impact Score (Frequency × Avg SHAP)', fontsize=16, fontweight='bold')
axes[0].set_title('16S rRNA: Top 30 Biomarkers by Impact Score', fontsize=18, fontweight='bold')
axes[0].invert_yaxis()
axes[0].grid(axis='x', alpha=0.3)

# Add frequency annotations
for i, (idx, row) in enumerate(top30_16s.iterrows()):
    axes[0].text(row['impact_score'] + 0.01, i, f"n={row['frequency']}",
                va='center', fontsize=10)

# SMG
top30_smg = biomarker_metrics_smg.head(30)
y_pos = np.arange(len(top30_smg))
axes[1].barh(y_pos, top30_smg['impact_score'], color=color_smg, alpha=0.7)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(top30_smg['biomarker'], fontsize=11)
axes[1].set_xlabel('Impact Score (Frequency × Avg SHAP)', fontsize=16, fontweight='bold')
axes[1].set_title('Shotgun Metagenomics: Top 30 Biomarkers by Impact Score', fontsize=18, fontweight='bold')
axes[1].invert_yaxis()
axes[1].grid(axis='x', alpha=0.3)

# Add frequency annotations
for i, (idx, row) in enumerate(top30_smg.iterrows()):
    axes[1].text(row['impact_score'] + 0.01, i, f"n={row['frequency']}",
                va='center', fontsize=10)

plt.tight_layout()
plt.savefig('viz_impact_score_top30.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_impact_score_top30.png")
plt.close()

# =============================================================================
# 2. Effect Size (Avg AUC) vs Impact Score - Scatter - SEPARATE IMAGES
# =============================================================================

# 16S - only show biomarkers with freq >= 5 for clarity
freq_threshold = 5
filtered_16s = biomarker_metrics_16s[biomarker_metrics_16s['frequency'] >= freq_threshold]

fig, ax = plt.subplots(figsize=(18, 14))

scatter = ax.scatter(filtered_16s['impact_score'], filtered_16s['avg_auc'],
                    s=filtered_16s['frequency']*15, c=filtered_16s['frequency'],
                    cmap='Blues', alpha=0.6, edgecolors='black', linewidth=1)
ax.set_xlabel('Impact Score', fontsize=18, fontweight='bold')
ax.set_ylabel('Average AUC (Effect Size)', fontsize=18, fontweight='bold')
ax.set_title(f'16S rRNA: Impact Score vs Effect Size\n(Biomarkers appearing ≥{freq_threshold} times, Bubble Size = Frequency)',
            fontsize=20, fontweight='bold', pad=20)
ax.grid(alpha=0.3)

# Annotate top 15
for idx, row in filtered_16s.head(15).iterrows():
    ax.annotate(row['biomarker'], (row['impact_score'], row['avg_auc']),
               fontsize=11, alpha=0.8, fontweight='bold')

cbar1 = plt.colorbar(scatter, ax=ax)
cbar1.set_label('Frequency', fontsize=15, fontweight='bold')

plt.tight_layout()
plt.savefig('viz_16s_effect_size_vs_impact.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_16s_effect_size_vs_impact.png")
plt.close()

# SMG
filtered_smg = biomarker_metrics_smg[biomarker_metrics_smg['frequency'] >= freq_threshold]

fig, ax = plt.subplots(figsize=(18, 14))

scatter = ax.scatter(filtered_smg['impact_score'], filtered_smg['avg_auc'],
                    s=filtered_smg['frequency']*15, c=filtered_smg['frequency'],
                    cmap='Oranges', alpha=0.6, edgecolors='black', linewidth=1)
ax.set_xlabel('Impact Score', fontsize=18, fontweight='bold')
ax.set_ylabel('Average AUC (Effect Size)', fontsize=18, fontweight='bold')
ax.set_title(f'Shotgun Metagenomics: Impact Score vs Effect Size\n(Biomarkers appearing ≥{freq_threshold} times, Bubble Size = Frequency)',
            fontsize=20, fontweight='bold', pad=20)
ax.grid(alpha=0.3)

# Annotate top 15
for idx, row in filtered_smg.head(15).iterrows():
    ax.annotate(row['biomarker'], (row['impact_score'], row['avg_auc']),
               fontsize=11, alpha=0.8, fontweight='bold')

cbar2 = plt.colorbar(scatter, ax=ax)
cbar2.set_label('Frequency', fontsize=15, fontweight='bold')

plt.tight_layout()
plt.savefig('viz_smg_effect_size_vs_impact.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_smg_effect_size_vs_impact.png")
plt.close()

# =============================================================================
# 3. Robustness vs Frequency - Top 30 by Frequency - SEPARATE IMAGES
# =============================================================================

# 16S - sort by frequency
top30_freq_16s = biomarker_metrics_16s.nlargest(30, 'frequency')

fig, ax = plt.subplots(figsize=(20, 14))

ax.scatter(top30_freq_16s['frequency'], top30_freq_16s['robustness'],
          s=top30_freq_16s['avg_shap']*1500, c=color_16s, alpha=0.6,
          edgecolors='black', linewidth=1)

for idx, row in top30_freq_16s.iterrows():
    ax.annotate(row['biomarker'], (row['frequency'], row['robustness']),
               fontsize=12, alpha=0.8, fontweight='bold')

ax.set_xlabel('Frequency (# of Combinations)', fontsize=18, fontweight='bold')
ax.set_ylabel('Robustness (SHAP Consistency)', fontsize=18, fontweight='bold')
ax.set_title('16S rRNA: Biomarker Robustness vs Frequency\n(Bubble Size = Average SHAP Importance)',
            fontsize=20, fontweight='bold', pad=20)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('viz_16s_robustness_vs_frequency.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_16s_robustness_vs_frequency.png")
plt.close()

# SMG
top30_freq_smg = biomarker_metrics_smg.nlargest(30, 'frequency')

fig, ax = plt.subplots(figsize=(20, 14))

ax.scatter(top30_freq_smg['frequency'], top30_freq_smg['robustness'],
          s=top30_freq_smg['avg_shap']*1500, c=color_smg, alpha=0.6,
          edgecolors='black', linewidth=1)

for idx, row in top30_freq_smg.iterrows():
    ax.annotate(row['biomarker'], (row['frequency'], row['robustness']),
               fontsize=12, alpha=0.8, fontweight='bold')

ax.set_xlabel('Frequency (# of Combinations)', fontsize=18, fontweight='bold')
ax.set_ylabel('Robustness (SHAP Consistency)', fontsize=18, fontweight='bold')
ax.set_title('Shotgun Metagenomics: Biomarker Robustness vs Frequency\n(Bubble Size = Average SHAP Importance)',
            fontsize=20, fontweight='bold', pad=20)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('viz_smg_robustness_vs_frequency.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_smg_robustness_vs_frequency.png")
plt.close()

# =============================================================================
# 4. Multi-metric comparison - Top 20 by Impact Score
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(28, 20))

# 16S - Top 20 by impact
top20_16s = biomarker_metrics_16s.head(20)

# Frequency
y_pos = np.arange(len(top20_16s))
axes[0,0].barh(y_pos, top20_16s['frequency'], color=color_16s, alpha=0.7)
axes[0,0].set_yticks(y_pos)
axes[0,0].set_yticklabels(top20_16s['biomarker'], fontsize=12)
axes[0,0].set_xlabel('Frequency', fontsize=15, fontweight='bold')
axes[0,0].set_title('16S: Top 20 by Impact - Frequency', fontsize=16, fontweight='bold')
axes[0,0].invert_yaxis()
axes[0,0].grid(axis='x', alpha=0.3)

# Avg SHAP
axes[0,1].barh(y_pos, top20_16s['avg_shap'], color=color_16s, alpha=0.7)
axes[0,1].set_yticks(y_pos)
axes[0,1].set_yticklabels(top20_16s['biomarker'], fontsize=12)
axes[0,1].set_xlabel('Average SHAP Importance', fontsize=15, fontweight='bold')
axes[0,1].set_title('16S: Top 20 by Impact - Avg SHAP', fontsize=16, fontweight='bold')
axes[0,1].invert_yaxis()
axes[0,1].grid(axis='x', alpha=0.3)

# Avg AUC
axes[1,0].barh(y_pos, top20_16s['avg_auc'], color=color_16s, alpha=0.7)
axes[1,0].set_yticks(y_pos)
axes[1,0].set_yticklabels(top20_16s['biomarker'], fontsize=12)
axes[1,0].set_xlabel('Average AUC (Effect Size)', fontsize=15, fontweight='bold')
axes[1,0].set_title('16S: Top 20 by Impact - Avg AUC', fontsize=16, fontweight='bold')
axes[1,0].invert_yaxis()
axes[1,0].grid(axis='x', alpha=0.3)

# Robustness
axes[1,1].barh(y_pos, top20_16s['robustness'], color=color_16s, alpha=0.7)
axes[1,1].set_yticks(y_pos)
axes[1,1].set_yticklabels(top20_16s['biomarker'], fontsize=12)
axes[1,1].set_xlabel('Robustness (SHAP Consistency)', fontsize=15, fontweight='bold')
axes[1,1].set_title('16S: Top 20 by Impact - Robustness', fontsize=16, fontweight='bold')
axes[1,1].invert_yaxis()
axes[1,1].grid(axis='x', alpha=0.3)

fig.suptitle('16S rRNA: Multi-Metric Analysis of Top 20 Biomarkers by Impact Score',
             fontsize=20, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('viz_16s_multimetric_top20.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_16s_multimetric_top20.png")
plt.close()

# Same for SMG
fig, axes = plt.subplots(2, 2, figsize=(28, 20))

top20_smg = biomarker_metrics_smg.head(20)

# Frequency
y_pos = np.arange(len(top20_smg))
axes[0,0].barh(y_pos, top20_smg['frequency'], color=color_smg, alpha=0.7)
axes[0,0].set_yticks(y_pos)
axes[0,0].set_yticklabels(top20_smg['biomarker'], fontsize=12)
axes[0,0].set_xlabel('Frequency', fontsize=15, fontweight='bold')
axes[0,0].set_title('SMG: Top 20 by Impact - Frequency', fontsize=16, fontweight='bold')
axes[0,0].invert_yaxis()
axes[0,0].grid(axis='x', alpha=0.3)

# Avg SHAP
axes[0,1].barh(y_pos, top20_smg['avg_shap'], color=color_smg, alpha=0.7)
axes[0,1].set_yticks(y_pos)
axes[0,1].set_yticklabels(top20_smg['biomarker'], fontsize=12)
axes[0,1].set_xlabel('Average SHAP Importance', fontsize=15, fontweight='bold')
axes[0,1].set_title('SMG: Top 20 by Impact - Avg SHAP', fontsize=16, fontweight='bold')
axes[0,1].invert_yaxis()
axes[0,1].grid(axis='x', alpha=0.3)

# Avg AUC
axes[1,0].barh(y_pos, top20_smg['avg_auc'], color=color_smg, alpha=0.7)
axes[1,0].set_yticks(y_pos)
axes[1,0].set_yticklabels(top20_smg['biomarker'], fontsize=12)
axes[1,0].set_xlabel('Average AUC (Effect Size)', fontsize=15, fontweight='bold')
axes[1,0].set_title('SMG: Top 20 by Impact - Avg AUC', fontsize=16, fontweight='bold')
axes[1,0].invert_yaxis()
axes[1,0].grid(axis='x', alpha=0.3)

# Robustness
axes[1,1].barh(y_pos, top20_smg['robustness'], color=color_smg, alpha=0.7)
axes[1,1].set_yticks(y_pos)
axes[1,1].set_yticklabels(top20_smg['biomarker'], fontsize=12)
axes[1,1].set_xlabel('Robustness (SHAP Consistency)', fontsize=15, fontweight='bold')
axes[1,1].set_title('SMG: Top 20 by Impact - Robustness', fontsize=16, fontweight='bold')
axes[1,1].invert_yaxis()
axes[1,1].grid(axis='x', alpha=0.3)

fig.suptitle('Shotgun Metagenomics: Multi-Metric Analysis of Top 20 Biomarkers by Impact Score',
             fontsize=20, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('viz_smg_multimetric_top20.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_smg_multimetric_top20.png")
plt.close()

# =============================================================================
# 5. Save detailed metrics tables
# =============================================================================
biomarker_metrics_16s.to_csv('biomarker_metrics_16s.tsv', sep='\t', index=False)
biomarker_metrics_smg.to_csv('biomarker_metrics_smg.tsv', sep='\t', index=False)
print("✓ Saved: biomarker_metrics_16s.tsv")
print("✓ Saved: biomarker_metrics_smg.tsv")

print("\n" + "="*60)
print("All biomarker impact visualizations created successfully!")
print("="*60)
