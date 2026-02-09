#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def load_effect_size_data(enhanced_file):
    """Load effect size data from enhanced biomarker scores"""
    print(f"Loading effect size data from {enhanced_file}...")
    df = pd.read_csv(enhanced_file, sep='\t')

    # Create dictionary mapping biomarker -> effect_size
    effect_size_dict = {}
    for idx, row in df.iterrows():
        biomarker = row['Biomarker'].replace('g__', '')
        effect_size = row['Mean_Effect_Size']
        effect_size_dict[biomarker] = effect_size

    print(f"Loaded effect size data for {len(effect_size_dict)} biomarkers")
    return effect_size_dict

def create_scatterplot_data(file_path, effect_size_dict):
    """Extract biomarker data from the file with effect sizes"""

    print(f"\nProcessing {file_path}...")
    df = pd.read_csv(file_path, sep='\t')

    biomarker_data = {}

    # Iterate through columns in groups of 3 (COUNT, Biomarker, FAMILY)
    for i in range(0, len(df.columns), 3):
        if i + 2 >= len(df.columns):
            break

        count_col = df.columns[i]
        biomarker_col = df.columns[i + 1]

        # Determine category type from column name
        if 'Healthy' in biomarker_col:
            category_type = 'Healthy'
        elif 'PD' in biomarker_col:
            category_type = 'PD'
        elif 'Mixed' in biomarker_col:
            category_type = 'Mixed'
        else:
            continue

        # Skip Mixed categories
        if category_type == 'Mixed':
            continue

        # Process each row in this category
        for idx, row in df.iterrows():
            biomarker = row[biomarker_col]
            count = row[count_col]

            if pd.notna(biomarker) and pd.notna(count):
                # Process biomarker
                if biomarker not in biomarker_data:
                    biomarker_data[biomarker] = {
                        'Healthy': 0,
                        'PD': 0,
                        'effect_size': None
                    }
                biomarker_data[biomarker][category_type] += int(count)

                # Get effect size - try with and without g__ prefix
                biomarker_clean = biomarker.replace('g__', '')
                if biomarker_clean in effect_size_dict:
                    biomarker_data[biomarker]['effect_size'] = effect_size_dict[biomarker_clean]
                elif biomarker in effect_size_dict:
                    biomarker_data[biomarker]['effect_size'] = effect_size_dict[biomarker]

    return biomarker_data

def create_static_plot(biomarker_data, prefix):
    """Create static matplotlib scatterplot colored by effect size"""

    print(f"\nCreating static biomarker scatterplot for {prefix}...")
    biomarkers = []
    healthy_counts = []
    pd_counts = []
    effect_sizes = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker.replace('g__', ''))
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])
        effect_sizes.append(counts['effect_size'] if counts['effect_size'] is not None else 0)

    # Determine color scale range
    valid_effects = [e for e in effect_sizes if e != 0]
    if valid_effects:
        max_abs = max(abs(min(valid_effects)), abs(max(valid_effects)))
        vmin, vmax = -max_abs, max_abs
    else:
        vmin, vmax = -0.5, 0.5

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 9), dpi=300)

    # Create scatter plot
    scatter = ax.scatter(pd_counts, healthy_counts,
                        c=effect_sizes,
                        cmap='RdBu_r',  # Red = PD-elevated (positive), Blue = Healthy-elevated (negative)
                        vmin=vmin, vmax=vmax,
                        s=100,
                        edgecolors='black',
                        linewidth=1,
                        alpha=0.8)

    # Add diagonal line
    max_val = max(max(pd_counts), max(healthy_counts))
    ax.plot([0, max_val], [0, max_val], 'k--', linewidth=1, alpha=0.5, label='Equal counts')

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label('Effect Size\n(Negative = Healthy-elevated\nPositive = PD-elevated)',
                   rotation=270, labelpad=30, fontsize=10)

    # Set labels and title
    ax.set_xlabel('PD-Associated Count', fontsize=12, fontweight='bold')
    ax.set_ylabel('Healthy-Associated Count', fontsize=12, fontweight='bold')
    ax.set_title(f'{prefix} Biomarkers: Colored by Effect Size (Healthy vs PD Difference)',
                fontsize=14, fontweight='bold', pad=20)

    # Add statistics text box
    with_scores = sum(1 for s in effect_sizes if s != 0)
    stats_text = f'Total biomarkers: {len(biomarkers)}\n'
    stats_text += f'With effect size data: {with_scores}\n'
    if with_scores > 0:
        stats_text += f'Effect size range: {min(valid_effects):.4f} to {max(valid_effects):.4f}'

    ax.text(0.98, 0.02, stats_text,
           transform=ax.transAxes,
           fontsize=9,
           verticalalignment='bottom',
           horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', edgecolor='black', linewidth=1))

    # Add legend
    ax.legend(loc='upper left', fontsize=9)

    # Set grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

    # Adjust layout
    plt.tight_layout()

    # Save figure
    output_file = f'{prefix}_biomarkers_effectsize_scatterplot_static.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved {output_file}")
    plt.close()

# Load effect size data from Romano_part2
effect_size_dict = load_effect_size_data('../../Romano_part2/high_performer_enhanced_biomarker_scores.tsv')

# Process 16S NO_WEIS data
print("\n" + "="*60)
print("Processing 16S NO_WEIS data")
print("="*60)
biomarker_data_16s = create_scatterplot_data(
    '16S_biomarkers_by_category_taxa_with_family_NO_WEIS.tsv',
    effect_size_dict
)

print(f"\n16S NO_WEIS: {len(biomarker_data_16s)} biomarkers")
create_static_plot(biomarker_data_16s, '16S_NO_WEIS')

# Process SMG data
print("\n" + "="*60)
print("Processing SMG data")
print("="*60)
biomarker_data_smg = create_scatterplot_data(
    'SMG_biomarkers_by_category_taxa_with_family.tsv',
    effect_size_dict
)

print(f"\nSMG: {len(biomarker_data_smg)} biomarkers")
create_static_plot(biomarker_data_smg, 'SMG')

print("\n" + "="*60)
print("Complete!")
print("="*60)
print("\nCreated files:")
print("  - 16S_NO_WEIS_biomarkers_effectsize_scatterplot_static.png")
print("  - SMG_biomarkers_effectsize_scatterplot_static.png")
