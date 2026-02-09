#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def extract_biomarker_families(file_path, top_n=20):
    """Extract biomarkers with their families and total counts"""

    print(f"\nProcessing {file_path}...")
    df = pd.read_csv(file_path, sep='\t')

    biomarker_data = {}

    # Iterate through columns in groups of 3 (COUNT, Biomarker, FAMILY)
    for i in range(0, len(df.columns), 3):
        if i + 2 >= len(df.columns):
            break

        count_col = df.columns[i]
        biomarker_col = df.columns[i + 1]
        family_col = df.columns[i + 2]

        # Skip Mixed categories
        if 'Mixed' in biomarker_col:
            continue

        # Process each row in this category
        for idx, row in df.iterrows():
            biomarker = row[biomarker_col]
            count = row[count_col]
            family = row[family_col]

            if pd.notna(biomarker) and pd.notna(count):
                biomarker_clean = biomarker.replace('g__', '')

                if biomarker_clean not in biomarker_data:
                    biomarker_data[biomarker_clean] = {
                        'total_count': 0,
                        'family': family if pd.notna(family) else 'Unknown'
                    }
                biomarker_data[biomarker_clean]['total_count'] += int(count)

    # Sort by total count and get top N
    sorted_biomarkers = sorted(biomarker_data.items(),
                              key=lambda x: x[1]['total_count'],
                              reverse=True)[:top_n]

    print(f"Found {len(biomarker_data)} unique biomarkers, returning top {top_n}")

    return sorted_biomarkers

def create_family_chart(data_16s, data_smg):
    """Create a chart showing taxonomic families for top biomarkers"""

    print("\nCreating taxonomic family chart...")

    # Create figure with two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10), dpi=300)

    # Process 16S data
    biomarkers_16s = [item[0] for item in data_16s]
    families_16s = [item[1]['family'] for item in data_16s]
    counts_16s = [item[1]['total_count'] for item in data_16s]

    # Create color map based on family
    unique_families = list(set(families_16s + [item[1]['family'] for item in data_smg]))
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_families)))
    family_color_map = {family: colors[i] for i, family in enumerate(unique_families)}

    colors_16s = [family_color_map[family] for family in families_16s]

    # Plot 16S
    y_pos_16s = np.arange(len(biomarkers_16s))
    bars1 = ax1.barh(y_pos_16s, counts_16s, color=colors_16s, edgecolor='black', linewidth=0.5)
    ax1.set_yticks(y_pos_16s)
    ax1.set_yticklabels(biomarkers_16s, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel('Total Count Across Studies', fontsize=11, fontweight='bold')
    ax1.set_title('Top 20 16S Biomarkers by Taxonomic Family', fontsize=13, fontweight='bold', pad=15)
    ax1.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.5)

    # Add family labels to bars
    for i, (bar, family) in enumerate(zip(bars1, families_16s)):
        width = bar.get_width()
        ax1.text(width + 2, bar.get_y() + bar.get_height()/2,
                family, ha='left', va='center', fontsize=7, style='italic')

    # Process SMG data
    biomarkers_smg = [item[0] for item in data_smg]
    families_smg = [item[1]['family'] for item in data_smg]
    counts_smg = [item[1]['total_count'] for item in data_smg]

    colors_smg = [family_color_map[family] for family in families_smg]

    # Plot SMG
    y_pos_smg = np.arange(len(biomarkers_smg))
    bars2 = ax2.barh(y_pos_smg, counts_smg, color=colors_smg, edgecolor='black', linewidth=0.5)
    ax2.set_yticks(y_pos_smg)
    ax2.set_yticklabels(biomarkers_smg, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel('Total Count Across Studies', fontsize=11, fontweight='bold')
    ax2.set_title('Top 20 SMG Biomarkers by Taxonomic Family', fontsize=13, fontweight='bold', pad=15)
    ax2.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.5)

    # Add family labels to bars
    for i, (bar, family) in enumerate(zip(bars2, families_smg)):
        width = bar.get_width()
        ax2.text(width + 2, bar.get_y() + bar.get_height()/2,
                family, ha='left', va='center', fontsize=7, style='italic')

    # Adjust layout
    plt.tight_layout()

    # Save figure
    output_file = 'top_biomarkers_taxonomic_families.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved {output_file}")
    plt.close()

    # Create a second version showing family distribution as a summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8), dpi=300)

    # Count families for 16S
    family_counts_16s = {}
    for family in families_16s:
        family_counts_16s[family] = family_counts_16s.get(family, 0) + 1

    sorted_families_16s = sorted(family_counts_16s.items(), key=lambda x: x[1], reverse=True)
    families_list_16s = [f[0] for f in sorted_families_16s]
    counts_list_16s = [f[1] for f in sorted_families_16s]
    colors_list_16s = [family_color_map[f] for f in families_list_16s]

    ax1.bar(range(len(families_list_16s)), counts_list_16s, color=colors_list_16s,
           edgecolor='black', linewidth=0.5)
    ax1.set_xticks(range(len(families_list_16s)))
    ax1.set_xticklabels(families_list_16s, rotation=45, ha='right', fontsize=9)
    ax1.set_ylabel('Number of Top Biomarkers', fontsize=11, fontweight='bold')
    ax1.set_title('Taxonomic Family Distribution\n(Top 20 16S Biomarkers)',
                 fontsize=12, fontweight='bold', pad=15)
    ax1.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)

    # Count families for SMG
    family_counts_smg = {}
    for family in families_smg:
        family_counts_smg[family] = family_counts_smg.get(family, 0) + 1

    sorted_families_smg = sorted(family_counts_smg.items(), key=lambda x: x[1], reverse=True)
    families_list_smg = [f[0] for f in sorted_families_smg]
    counts_list_smg = [f[1] for f in sorted_families_smg]
    colors_list_smg = [family_color_map[f] for f in families_list_smg]

    ax2.bar(range(len(families_list_smg)), counts_list_smg, color=colors_list_smg,
           edgecolor='black', linewidth=0.5)
    ax2.set_xticks(range(len(families_list_smg)))
    ax2.set_xticklabels(families_list_smg, rotation=45, ha='right', fontsize=9)
    ax2.set_ylabel('Number of Top Biomarkers', fontsize=11, fontweight='bold')
    ax2.set_title('Taxonomic Family Distribution\n(Top 20 SMG Biomarkers)',
                 fontsize=12, fontweight='bold', pad=15)
    ax2.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)

    plt.tight_layout()

    output_file2 = 'top_biomarkers_family_summary.png'
    plt.savefig(output_file2, dpi=300, bbox_inches='tight')
    print(f"Saved {output_file2}")
    plt.close()

# Extract top biomarkers with families
print("="*60)
print("Extracting Top Biomarkers with Taxonomic Families")
print("="*60)

data_16s = extract_biomarker_families(
    '16S_biomarkers_by_category_taxa_with_family_NO_WEIS.tsv',
    top_n=20
)

data_smg = extract_biomarker_families(
    'SMG_biomarkers_by_category_taxa_with_family.tsv',
    top_n=20
)

# Print top biomarkers
print("\n16S Top 20 Biomarkers:")
for i, (biomarker, data) in enumerate(data_16s, 1):
    print(f"  {i:2d}. {biomarker:30s} | Family: {data['family']:30s} | Count: {data['total_count']}")

print("\nSMG Top 20 Biomarkers:")
for i, (biomarker, data) in enumerate(data_smg, 1):
    print(f"  {i:2d}. {biomarker:30s} | Family: {data['family']:30s} | Count: {data['total_count']}")

# Create visualization
create_family_chart(data_16s, data_smg)

print("\n" + "="*60)
print("Complete!")
print("="*60)
print("\nCreated files:")
print("  - top_biomarkers_taxonomic_families.png")
print("  - top_biomarkers_family_summary.png")
