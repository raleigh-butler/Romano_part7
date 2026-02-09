import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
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
color_map = {
    'PD-elevated': '#d55e00',
    'Healthy-elevated': '#0072b2',
    'Mixed': '#999999'
}

# =============================================================================
# 1. Top 15 16S Combinations with Full Biomarker Lists
# =============================================================================
top_n = 15
top15_16s = data_16s.head(top_n).copy()

fig, ax = plt.subplots(figsize=(28, 18))

y_positions = np.arange(len(top15_16s))

# Create bars colored by direction
colors = [color_map[direction] for direction in top15_16s['predominant_direction']]
bars = ax.barh(y_positions, top15_16s['auc'], color=colors, alpha=0.7, height=0.6)

# Add AUC values at the end of bars
for i, (idx, row) in enumerate(top15_16s.iterrows()):
    ax.text(row['auc'] + 0.002, i, f"{row['auc']:.4f}",
            va='center', fontsize=14, fontweight='bold')

# Create y-axis labels with rank, biomarkers, and key metrics
y_labels = []
for i, (idx, row) in enumerate(top15_16s.iterrows()):
    biomarkers = row['biomarker_list'].replace('g__', '').replace(';', ', ')
    youden = row['youdens_index']
    size = row['size']
    direction = row['direction_summary (num biomarkers changing direction)']

    label = f"Rank {i+1} (n={size}, Y={youden:.3f})\n{biomarkers}\n({direction})"
    y_labels.append(label)

ax.set_yticks(y_positions)
ax.set_yticklabels(y_labels, fontsize=11)
ax.set_xlabel('AUC', fontsize=18, fontweight='bold')
ax.set_title('16S rRNA: Top 15 Biomarker Combinations with Full Lists\n(Random Forest with SHAP)',
             fontsize=22, fontweight='bold', pad=20)
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)
ax.set_xlim([0.75, max(top15_16s['auc']) + 0.01])

# Legend
legend_patches = [mpatches.Patch(color=color, alpha=0.7, label=label)
                  for label, color in color_map.items()]
ax.legend(handles=legend_patches, loc='lower right', fontsize=14)

plt.tight_layout()
plt.savefig('viz_top15_16s_full_biomarkers.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_top15_16s_full_biomarkers.png")
plt.close()

# =============================================================================
# 2. Top 15 SMG Combinations with Full Biomarker Lists
# =============================================================================
top15_smg = data_smg.head(top_n).copy()

fig, ax = plt.subplots(figsize=(28, 18))

y_positions = np.arange(len(top15_smg))

# Create bars colored by direction
colors = [color_map[direction] for direction in top15_smg['predominant_direction']]
bars = ax.barh(y_positions, top15_smg['auc'], color=colors, alpha=0.7, height=0.6)

# Add AUC values at the end of bars
for i, (idx, row) in enumerate(top15_smg.iterrows()):
    ax.text(row['auc'] + 0.002, i, f"{row['auc']:.4f}",
            va='center', fontsize=14, fontweight='bold')

# Create y-axis labels with rank, biomarkers, and key metrics
y_labels = []
for i, (idx, row) in enumerate(top15_smg.iterrows()):
    biomarkers = row['biomarker_list'].replace('g__', '').replace(';', ', ')
    youden = row['youdens_index']
    size = row['size']
    direction = row['direction_summary (num biomarkers changing direction)']

    label = f"Rank {i+1} (n={size}, Y={youden:.3f})\n{biomarkers}\n({direction})"
    y_labels.append(label)

ax.set_yticks(y_positions)
ax.set_yticklabels(y_labels, fontsize=11)
ax.set_xlabel('AUC', fontsize=18, fontweight='bold')
ax.set_title('Shotgun Metagenomics: Top 15 Biomarker Combinations with Full Lists\n(Random Forest with SHAP)',
             fontsize=22, fontweight='bold', pad=20)
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

# Legend
legend_patches = [mpatches.Patch(color=color, alpha=0.7, label=label)
                  for label, color in color_map.items()]
ax.legend(handles=legend_patches, loc='lower right', fontsize=14)

plt.tight_layout()
plt.savefig('viz_top15_smg_full_biomarkers.png', bbox_inches='tight', dpi=300)
print("✓ Saved: viz_top15_smg_full_biomarkers.png")
plt.close()

# =============================================================================
# 3. Top 10 combinations for each - detailed view with more metrics
# =============================================================================
def create_detailed_table_viz(data, top_n, filename, title):
    """Create a detailed table visualization showing full biomarker info"""
    top_data = data.head(top_n).copy()

    fig, ax = plt.subplots(figsize=(32, 18))
    ax.axis('tight')
    ax.axis('off')

    # Prepare table data
    table_data = []
    for i, (idx, row) in enumerate(top_data.iterrows()):
        biomarkers = row['biomarker_list'].replace('g__', '')
        # Split into multiple lines if too long
        if len(biomarkers) > 80:
            words = biomarkers.split(';')
            lines = []
            current_line = []
            current_length = 0
            for word in words:
                if current_length + len(word) > 80 and current_line:
                    lines.append(';'.join(current_line))
                    current_line = [word]
                    current_length = len(word)
                else:
                    current_line.append(word)
                    current_length += len(word) + 1
            if current_line:
                lines.append(';'.join(current_line))
            biomarkers = '\n'.join(lines)

        table_data.append([
            f"{i+1}",
            biomarkers,
            f"{row['size']}",
            f"{row['auc']:.4f}",
            f"{row['youdens_index']:.3f}",
            row['predominant_direction'],
            row['direction_summary (num biomarkers changing direction)']
        ])

    # Column headers
    headers = ['Rank', 'Biomarker Combination', 'Size', 'AUC', "Youden's\nIndex",
               'Direction', 'Up/Down Summary']

    # Create table
    table = ax.table(cellText=table_data, colLabels=headers,
                    cellLoc='left', loc='center',
                    colWidths=[0.05, 0.45, 0.05, 0.08, 0.08, 0.12, 0.17])

    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 3.0)

    # Style header
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#404040')
        cell.set_text_props(weight='bold', color='white', fontsize=14)

    # Color rows by direction
    for i in range(len(table_data)):
        direction = table_data[i][5]
        color = color_map.get(direction, '#ffffff')
        for j in range(len(headers)):
            cell = table[(i+1, j)]
            cell.set_facecolor(color)
            cell.set_alpha(0.15)
            if j == 1:  # Biomarker column
                cell.set_text_props(fontsize=11)

    ax.set_title(title, fontsize=24, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✓ Saved: {filename}")
    plt.close()

create_detailed_table_viz(data_16s, 10,
                          'viz_top10_16s_detailed_table.png',
                          '16S rRNA: Top 10 Biomarker Combinations - Detailed View')

create_detailed_table_viz(data_smg, 10,
                          'viz_top10_smg_detailed_table.png',
                          'Shotgun Metagenomics: Top 10 Biomarker Combinations - Detailed View')

# =============================================================================
# 4. Top 10 from each with SHAP importance breakdown - TWO PER FILE
# =============================================================================
def create_dual_shap_viz(row1, row2, rank1, rank2, filename, dataset_name):
    """Show two combinations with SHAP importance for each biomarker"""

    fig, axes = plt.subplots(2, 1, figsize=(24, 18))

    for idx, (row, rank, ax) in enumerate([(row1, rank1, axes[0]), (row2, rank2, axes[1])]):
        # Parse SHAP importance
        shap_str = row['shap_importance']
        shap_parts = shap_str.split(';')
        biomarkers = []
        importances = []
        for part in shap_parts:
            if ':' in part:
                bio, imp = part.split(':')
                biomarkers.append(bio.replace('g__', ''))
                importances.append(float(imp))

        # Create horizontal bar chart
        y_pos = np.arange(len(biomarkers))
        colors_bar = ['#0072b2' if imp > np.median(importances) else '#999999'
                      for imp in importances]

        ax.barh(y_pos, importances, color=colors_bar, alpha=0.7, height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(biomarkers, fontsize=13)
        ax.set_xlabel('SHAP Importance', fontsize=17, fontweight='bold')

        # More detailed title
        title = f"Rank {rank}: AUC = {row['auc']:.4f} | Youden's Index = {row['youdens_index']:.3f} | "
        title += f"Direction: {row['predominant_direction']}\n"
        title += f"Biomarker Changes: {row['direction_summary (num biomarkers changing direction)']}"

        ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)

        # Add values
        for j, (bio, imp) in enumerate(zip(biomarkers, importances)):
            ax.text(imp + 0.001, j, f'{imp:.4f}', va='center', fontsize=12, fontweight='bold')

    fig.suptitle(f'{dataset_name}: SHAP Importance Breakdown',
                 fontsize=20, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✓ Saved: {filename}")
    plt.close()

# Create dual SHAP visualizations for top 10 of each (5 files per dataset)
print("\nCreating SHAP breakdown visualizations (2 combinations per file)...")

# 16S - 5 files with 2 combinations each
for i in range(5):
    idx1 = i * 2
    idx2 = i * 2 + 1
    create_dual_shap_viz(data_16s.iloc[idx1], data_16s.iloc[idx2],
                        idx1+1, idx2+1,
                        f'viz_16s_ranks{idx1+1:02d}_{idx2+1:02d}_shap.png',
                        '16S rRNA')

# SMG - 5 files with 2 combinations each
for i in range(5):
    idx1 = i * 2
    idx2 = i * 2 + 1
    create_dual_shap_viz(data_smg.iloc[idx1], data_smg.iloc[idx2],
                        idx1+1, idx2+1,
                        f'viz_smg_ranks{idx1+1:02d}_{idx2+1:02d}_shap.png',
                        'Shotgun Metagenomics')

print("\n" + "="*60)
print("All biomarker-detailed visualizations created successfully!")
print("="*60)
