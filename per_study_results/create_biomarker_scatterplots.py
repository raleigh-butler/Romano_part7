#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def create_scatterplot(file_path, title, output_file):
    """Create scatterplot of biomarkers by Healthy vs PD counts"""

    print(f"\nProcessing {file_path}...")
    df = pd.read_csv(file_path, sep='\t')

    # Dictionary to store counts for each biomarker
    biomarker_data = {}

    # Iterate through columns in groups of 3 (COUNT, Biomarker, FAMILY)
    for i in range(0, len(df.columns), 3):
        if i + 1 >= len(df.columns):
            break

        count_col = df.columns[i]
        biomarker_col = df.columns[i + 1]

        # Determine category type from column name
        category_name = biomarker_col

        if 'Healthy' in category_name:
            category_type = 'Healthy'
        elif 'PD' in category_name:
            category_type = 'PD'
        elif 'Mixed' in category_name:
            category_type = 'Mixed'
        else:
            continue

        # Skip Mixed categories for now
        if category_type == 'Mixed':
            continue

        # Process each row in this category
        for idx, row in df.iterrows():
            biomarker = row[biomarker_col]
            count = row[count_col]

            if pd.notna(biomarker) and pd.notna(count):
                if biomarker not in biomarker_data:
                    biomarker_data[biomarker] = {'Healthy': 0, 'PD': 0}

                biomarker_data[biomarker][category_type] += int(count)

    # Convert to lists for plotting
    biomarkers = []
    healthy_counts = []
    pd_counts = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker)
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])

    print(f"Found {len(biomarkers)} unique biomarkers")

    # Create scatterplot
    plt.figure(figsize=(12, 10))

    # Color code points based on which category is dominant
    colors = []
    for h, p in zip(healthy_counts, pd_counts):
        if h > p:
            colors.append('green')
        elif p > h:
            colors.append('red')
        else:
            colors.append('gray')  # Equal counts

    # Create scatter plot
    scatter = plt.scatter(pd_counts, healthy_counts, c=colors, alpha=0.6, s=100, edgecolors='black', linewidth=0.5)

    # Add labels for top biomarkers (highest total counts)
    total_counts = [h + p for h, p in zip(healthy_counts, pd_counts)]
    top_indices = sorted(range(len(total_counts)), key=lambda i: total_counts[i], reverse=True)[:15]

    for idx in top_indices:
        plt.annotate(biomarkers[idx].replace('g__', ''),
                    (pd_counts[idx], healthy_counts[idx]),
                    fontsize=8, alpha=0.7,
                    xytext=(5, 5), textcoords='offset points')

    # Add diagonal line (y=x) to show where counts are equal
    max_val = max(max(pd_counts), max(healthy_counts))
    plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1, label='Equal counts')

    plt.xlabel('PD-Associated Count', fontsize=14, fontweight='bold')
    plt.ylabel('Healthy-Associated Count', fontsize=14, fontweight='bold')
    plt.title(title, fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', edgecolor='black', label='Healthy-dominant'),
        Patch(facecolor='red', edgecolor='black', label='PD-dominant'),
        Patch(facecolor='gray', edgecolor='black', label='Equal')
    ]
    plt.legend(handles=legend_elements, loc='upper left', fontsize=12)

    # Add statistics
    healthy_dominant = sum(1 for c in colors if c == 'green')
    pd_dominant = sum(1 for c in colors if c == 'red')
    equal = sum(1 for c in colors if c == 'gray')

    stats_text = f'Total biomarkers: {len(biomarkers)}\n'
    stats_text += f'Healthy-dominant: {healthy_dominant}\n'
    stats_text += f'PD-dominant: {pd_dominant}\n'
    stats_text += f'Equal: {equal}'

    plt.text(0.98, 0.02, stats_text, transform=plt.gca().transAxes,
            fontsize=10, verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved scatterplot to {output_file}")

    return biomarker_data

# Create scatterplots
print("Creating biomarker scatterplots...")

biomarkers_16s = create_scatterplot(
    '16S_biomarkers_by_category_taxa_with_family.tsv',
    '16S Biomarkers: Healthy vs PD Association',
    '16S_biomarkers_scatterplot.png'
)

biomarkers_smg = create_scatterplot(
    'SMG_biomarkers_by_category_taxa_with_family.tsv',
    'SMG Biomarkers: Healthy vs PD Association',
    'SMG_biomarkers_scatterplot.png'
)

print("\n=== Summary ===")
print(f"16S biomarkers plotted: {len(biomarkers_16s)}")
print(f"SMG biomarkers plotted: {len(biomarkers_smg)}")
print("\nScatterplots saved:")
print("  - 16S_biomarkers_scatterplot.png")
print("  - SMG_biomarkers_scatterplot.png")
