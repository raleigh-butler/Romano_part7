import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.rcParams['figure.dpi'] = 300

# Load data
print("Loading data...")
data_16s = pd.read_csv('16s_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')
data_smg = pd.read_csv('smg_multi_algorithm_pd_combinations_RF_SHAP.tsv', sep='\t')
metrics_16s = pd.read_csv('biomarker_metrics_16s.tsv', sep='\t')
metrics_smg = pd.read_csv('biomarker_metrics_smg.tsv', sep='\t')

print(f"16S: {len(data_16s)} combinations, {len(metrics_16s)} biomarkers")
print(f"SMG: {len(data_smg)} combinations, {len(metrics_smg)} biomarkers")

# =============================================================================
# 1. Biomarker Co-occurrence Heatmap - Top 20 biomarkers
# =============================================================================
def create_cooccurrence_heatmap(df, metrics_df, filename, title):
    """Create heatmap showing how often biomarkers appear together"""

    # Get top 20 biomarkers by frequency
    top20 = metrics_df.nlargest(20, 'frequency')['biomarker'].values

    # Initialize co-occurrence matrix
    cooccur_matrix = pd.DataFrame(0, index=top20, columns=top20)

    # Count co-occurrences
    for idx, row in df.iterrows():
        biomarkers = [b.replace('g__', '') for b in row['biomarker_list'].split(';')]
        # For each pair of biomarkers in this combination
        for i, bio1 in enumerate(top20):
            if bio1 in biomarkers:
                for bio2 in top20:
                    if bio2 in biomarkers:
                        cooccur_matrix.loc[bio1, bio2] += 1

    # Create heatmap
    fig, ax = plt.subplots(figsize=(18, 16))

    sns.heatmap(cooccur_matrix, annot=True, fmt='g', cmap='YlOrRd',
                square=True, linewidths=0.5, cbar_kws={'label': 'Co-occurrence Count'},
                ax=ax, annot_kws={'fontsize': 10})

    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
    ax.set_xlabel('Biomarker', fontsize=16, fontweight='bold')
    ax.set_ylabel('Biomarker', fontsize=16, fontweight='bold')

    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(rotation=0, fontsize=11)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✓ Saved: {filename}")
    plt.close()

create_cooccurrence_heatmap(data_16s, metrics_16s,
                            'viz_16s_biomarker_cooccurrence_heatmap.png',
                            '16S rRNA: Top 20 Biomarker Co-occurrence Heatmap')

create_cooccurrence_heatmap(data_smg, metrics_smg,
                            'viz_smg_biomarker_cooccurrence_heatmap.png',
                            'Shotgun Metagenomics: Top 20 Biomarker Co-occurrence Heatmap')

# =============================================================================
# 2. Performance Metrics Heatmap - Top 25 biomarkers
# =============================================================================
def create_performance_heatmap(metrics_df, filename, title):
    """Create heatmap showing various metrics for top biomarkers"""

    # Get top 25 by impact score
    top25 = metrics_df.nlargest(25, 'impact_score').copy()

    # Select and normalize metrics for visualization
    metrics_to_show = ['frequency', 'avg_shap', 'avg_auc', 'avg_youden',
                       'robustness', 'impact_score']

    heatmap_data = top25[metrics_to_show].copy()

    # Normalize each column to 0-1 for better visualization
    for col in metrics_to_show:
        min_val = heatmap_data[col].min()
        max_val = heatmap_data[col].max()
        if max_val > min_val:
            heatmap_data[col] = (heatmap_data[col] - min_val) / (max_val - min_val)

    heatmap_data.index = top25['biomarker'].values

    # Rename columns for display
    heatmap_data.columns = ['Frequency', 'Avg SHAP', 'Avg AUC', 'Avg Youden',
                            'Robustness', 'Impact Score']

    fig, ax = plt.subplots(figsize=(14, 18))

    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='RdYlGn',
                linewidths=0.5, cbar_kws={'label': 'Normalized Value (0-1)'},
                ax=ax, annot_kws={'fontsize': 10}, vmin=0, vmax=1)

    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
    ax.set_xlabel('Metric', fontsize=16, fontweight='bold')
    ax.set_ylabel('Biomarker', fontsize=16, fontweight='bold')

    plt.xticks(rotation=45, ha='right', fontsize=13)
    plt.yticks(rotation=0, fontsize=12)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✓ Saved: {filename}")
    plt.close()

create_performance_heatmap(metrics_16s,
                           'viz_16s_performance_metrics_heatmap.png',
                           '16S rRNA: Top 25 Biomarkers Performance Metrics\n(Normalized 0-1)')

create_performance_heatmap(metrics_smg,
                           'viz_smg_performance_metrics_heatmap.png',
                           'Shotgun Metagenomics: Top 25 Biomarkers Performance Metrics\n(Normalized 0-1)')

# =============================================================================
# 3. Rank-based Metrics Heatmap - How metrics change across top combinations
# =============================================================================
def create_rank_metrics_heatmap(df, filename, title):
    """Show how combination metrics vary by rank"""

    # Use top 30 combinations
    top30 = df.head(30).copy()

    # Select metrics
    metrics_cols = ['auc', 'youdens_index', 'size', 'up_in_pd_count',
                    'down_in_pd_count', 'avg_fold_change']

    heatmap_data = top30[metrics_cols].copy()

    # Normalize for better visualization
    for col in metrics_cols:
        min_val = heatmap_data[col].min()
        max_val = heatmap_data[col].max()
        if max_val > min_val:
            heatmap_data[col] = (heatmap_data[col] - min_val) / (max_val - min_val)

    # Set index as rank
    heatmap_data.index = [f"Rank {i+1}" for i in range(len(top30))]

    # Rename columns
    heatmap_data.columns = ['AUC', "Youden's Index", 'Size', 'Up in PD',
                            'Down in PD', 'Avg Fold Change']

    fig, ax = plt.subplots(figsize=(12, 18))

    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, cbar_kws={'label': 'Normalized Value (0-1)'},
                ax=ax, annot_kws={'fontsize': 9}, vmin=0, vmax=1)

    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
    ax.set_xlabel('Metric', fontsize=16, fontweight='bold')
    ax.set_ylabel('Combination Rank', fontsize=16, fontweight='bold')

    plt.xticks(rotation=45, ha='right', fontsize=13)
    plt.yticks(rotation=0, fontsize=11)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✓ Saved: {filename}")
    plt.close()

create_rank_metrics_heatmap(data_16s,
                            'viz_16s_rank_metrics_heatmap.png',
                            '16S rRNA: Top 30 Combination Metrics by Rank\n(Normalized 0-1)')

create_rank_metrics_heatmap(data_smg,
                            'viz_smg_rank_metrics_heatmap.png',
                            'Shotgun Metagenomics: Top 30 Combination Metrics by Rank\n(Normalized 0-1)')

# =============================================================================
# 4. SHAP Importance Heatmap - Top 15 combinations x Top biomarkers
# =============================================================================
def create_shap_heatmap(df, metrics_df, filename, title):
    """Show SHAP values for top biomarkers across top combinations"""

    # Get top 15 combinations
    top15_combos = df.head(15)

    # Get top 20 biomarkers
    top20_biomarkers = metrics_df.nlargest(20, 'frequency')['biomarker'].values

    # Initialize matrix
    shap_matrix = pd.DataFrame(0.0,
                               index=[f"Rank {i+1}" for i in range(15)],
                               columns=top20_biomarkers)

    # Fill matrix with SHAP values
    for idx, (combo_idx, combo_row) in enumerate(top15_combos.iterrows()):
        # Parse SHAP values
        shap_str = combo_row['shap_importance']
        shap_dict = {}
        for part in shap_str.split(';'):
            if ':' in part:
                bio, imp = part.split(':')
                bio_clean = bio.replace('g__', '')
                shap_dict[bio_clean] = float(imp)

        # Fill in SHAP values for this combination
        for bio in top20_biomarkers:
            if bio in shap_dict:
                shap_matrix.iloc[idx][bio] = shap_dict[bio]

    fig, ax = plt.subplots(figsize=(20, 12))

    sns.heatmap(shap_matrix, annot=True, fmt='.3f', cmap='viridis',
                linewidths=0.5, cbar_kws={'label': 'SHAP Importance'},
                ax=ax, annot_kws={'fontsize': 9})

    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
    ax.set_xlabel('Biomarker', fontsize=16, fontweight='bold')
    ax.set_ylabel('Combination Rank', fontsize=16, fontweight='bold')

    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(rotation=0, fontsize=13)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✓ Saved: {filename}")
    plt.close()

create_shap_heatmap(data_16s, metrics_16s,
                   'viz_16s_shap_importance_heatmap.png',
                   '16S rRNA: SHAP Importance Heatmap\n(Top 15 Combinations × Top 20 Biomarkers)')

create_shap_heatmap(data_smg, metrics_smg,
                   'viz_smg_shap_importance_heatmap.png',
                   'Shotgun Metagenomics: SHAP Importance Heatmap\n(Top 15 Combinations × Top 20 Biomarkers)')

# =============================================================================
# 5. Cross-Dataset Biomarker Comparison Heatmap
# =============================================================================
# Find common biomarkers
common_biomarkers = set(metrics_16s['biomarker']) & set(metrics_smg['biomarker'])
print(f"\nFound {len(common_biomarkers)} common biomarkers between datasets")

if len(common_biomarkers) >= 10:
    # Get metrics for common biomarkers that appear frequently in both
    common_16s = metrics_16s[metrics_16s['biomarker'].isin(common_biomarkers) &
                             (metrics_16s['frequency'] >= 3)].copy()
    common_smg = metrics_smg[metrics_smg['biomarker'].isin(common_biomarkers) &
                             (metrics_smg['frequency'] >= 3)].copy()

    shared = set(common_16s['biomarker']) & set(common_smg['biomarker'])

    if len(shared) >= 10:
        # Take top 15 by combined impact
        combined_impact = {}
        for bio in shared:
            impact_16s = common_16s[common_16s['biomarker'] == bio]['impact_score'].values[0]
            impact_smg = common_smg[common_smg['biomarker'] == bio]['impact_score'].values[0]
            combined_impact[bio] = impact_16s + impact_smg

        top_shared = sorted(combined_impact.items(), key=lambda x: x[1], reverse=True)[:15]
        top_shared_biomarkers = [b[0] for b in top_shared]

        # Create comparison matrix
        comparison_data = []
        for bio in top_shared_biomarkers:
            row_16s = common_16s[common_16s['biomarker'] == bio].iloc[0]
            row_smg = common_smg[common_smg['biomarker'] == bio].iloc[0]

            comparison_data.append({
                'Biomarker': bio,
                '16S Frequency': row_16s['frequency'],
                'SMG Frequency': row_smg['frequency'],
                '16S Avg SHAP': row_16s['avg_shap'],
                'SMG Avg SHAP': row_smg['avg_shap'],
                '16S Avg AUC': row_16s['avg_auc'],
                'SMG Avg AUC': row_smg['avg_auc'],
                '16S Impact': row_16s['impact_score'],
                'SMG Impact': row_smg['impact_score']
            })

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.set_index('Biomarker')

        # Normalize for visualization
        comparison_normalized = comparison_df.copy()
        for col in comparison_normalized.columns:
            min_val = comparison_normalized[col].min()
            max_val = comparison_normalized[col].max()
            if max_val > min_val:
                comparison_normalized[col] = (comparison_normalized[col] - min_val) / (max_val - min_val)

        fig, ax = plt.subplots(figsize=(16, 14))

        sns.heatmap(comparison_normalized, annot=True, fmt='.2f', cmap='RdYlGn',
                    linewidths=0.5, cbar_kws={'label': 'Normalized Value (0-1)'},
                    ax=ax, annot_kws={'fontsize': 10}, vmin=0, vmax=1)

        ax.set_title('Cross-Dataset Biomarker Comparison: 16S vs SMG\n(Biomarkers appearing in both datasets)',
                    fontsize=20, fontweight='bold', pad=20)
        ax.set_xlabel('Metric', fontsize=16, fontweight='bold')
        ax.set_ylabel('Biomarker', fontsize=16, fontweight='bold')

        plt.xticks(rotation=45, ha='right', fontsize=12)
        plt.yticks(rotation=0, fontsize=12)

        plt.tight_layout()
        plt.savefig('viz_cross_dataset_comparison_heatmap.png', bbox_inches='tight', dpi=300)
        print("✓ Saved: viz_cross_dataset_comparison_heatmap.png")
        plt.close()

# =============================================================================
# 6. Direction-Stratified Correlation Heatmap
# =============================================================================
def create_direction_correlation_heatmap(metrics_df, df, filename, title):
    """Correlation matrix separated by biomarker direction tendency"""

    # Categorize biomarkers by their predominant association
    biomarker_directions = {}
    for bio in metrics_df['biomarker'].values:
        bio_row = metrics_df[metrics_df['biomarker'] == bio].iloc[0]
        if bio_row['pd_elevated_count'] > bio_row['healthy_elevated_count']:
            biomarker_directions[bio] = 'PD-associated'
        elif bio_row['healthy_elevated_count'] > bio_row['pd_elevated_count']:
            biomarker_directions[bio] = 'Healthy-associated'
        else:
            biomarker_directions[bio] = 'Mixed'

    metrics_df['association'] = metrics_df['biomarker'].map(biomarker_directions)

    # Create correlation matrices for each group
    fig, axes = plt.subplots(1, 3, figsize=(28, 8))

    groups = ['PD-associated', 'Healthy-associated', 'Mixed']
    for idx, group in enumerate(groups):
        group_data = metrics_df[metrics_df['association'] == group]

        if len(group_data) >= 3:
            # Select metrics
            corr_data = group_data[['frequency', 'avg_shap', 'avg_auc',
                                    'robustness', 'impact_score']]

            if len(corr_data) >= 3:
                corr_matrix = corr_data.corr()

                sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
                           vmin=-1, vmax=1, square=True, linewidths=0.5,
                           ax=axes[idx], annot_kws={'fontsize': 11},
                           cbar_kws={'label': 'Correlation'})

                axes[idx].set_title(f'{group}\n(n={len(group_data)} biomarkers)',
                                   fontsize=15, fontweight='bold')
                axes[idx].set_xticklabels(corr_matrix.columns, rotation=45, ha='right', fontsize=11)
                axes[idx].set_yticklabels(corr_matrix.columns, rotation=0, fontsize=11)

    fig.suptitle(title, fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✓ Saved: {filename}")
    plt.close()

create_direction_correlation_heatmap(metrics_16s, data_16s,
                                     'viz_16s_direction_correlation_heatmap.png',
                                     '16S rRNA: Correlation by Biomarker Association Type')

create_direction_correlation_heatmap(metrics_smg, data_smg,
                                     'viz_smg_direction_correlation_heatmap.png',
                                     'Shotgun Metagenomics: Correlation by Biomarker Association Type')

print("\n" + "="*60)
print("All heatmap visualizations created successfully!")
print("="*60)
