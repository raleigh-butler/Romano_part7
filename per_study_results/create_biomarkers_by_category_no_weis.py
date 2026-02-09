#!/usr/bin/env python3
import pandas as pd
from collections import Counter

print("Reading 16S_&_SMG_per-study_analysis_for_optimized_Youdens_Index_16S_NO_WEIS.tsv...")
df = pd.read_csv('16S_&_SMG_per-study_analysis_for_optimized_Youdens_Index_16S_NO_WEIS.tsv', sep='\t')

print(f"Total rows in NO_WEIS file: {len(df)}")

# Dictionary to hold biomarkers by category
category_biomarkers = {}

# Process each row
for idx, row in df.iterrows():
    category = row['Direction & AUC Strength']
    biomarker_list = row['biomarker_list']

    if pd.notna(biomarker_list) and pd.notna(category):
        # Split biomarkers
        biomarkers = biomarker_list.split(';')

        # Initialize category if not exists
        if category not in category_biomarkers:
            category_biomarkers[category] = []

        # Add all biomarkers for this category
        category_biomarkers[category].extend(biomarkers)

print(f"\nFound {len(category_biomarkers)} categories")

# Sort categories
sorted_categories = sorted(category_biomarkers.keys())

# Read taxonomy file for family information
print("\nReading taxonomy_16S.tsv for family information...")
tax_df = pd.read_csv('taxonomy_16S.tsv', sep='\t')
family_mapping = dict(zip(tax_df['Biomarker'], tax_df['Family']))
print(f"Loaded {len(family_mapping)} family mappings")

# Create results dataframe
max_biomarkers = max(len(set(biomarkers)) for biomarkers in category_biomarkers.values())
print(f"Maximum unique biomarkers in any category: {max_biomarkers}")

# Build the dataframe
result_data = {}

for category in sorted_categories:
    # Count biomarkers in this category
    biomarker_counts = Counter(category_biomarkers[category])
    sorted_biomarkers = sorted(biomarker_counts.items(), key=lambda x: (-x[1], x[0]))

    # Create columns for this category
    count_col = f"COUNT: {category}"
    biomarker_col = category
    family_col = f"{category}_FAMILY"

    result_data[count_col] = []
    result_data[biomarker_col] = []
    result_data[family_col] = []

    # Fill in the data
    for biomarker, count in sorted_biomarkers:
        result_data[count_col].append(count)
        result_data[biomarker_col].append(biomarker)

        # Get family from taxonomy
        family = family_mapping.get(biomarker, 'Unknown')
        result_data[family_col].append(family)

# Make all columns same length by padding with empty strings
max_len = max(len(v) for v in result_data.values())
for col in result_data:
    while len(result_data[col]) < max_len:
        result_data[col].append('')

# Create dataframe
result_df = pd.DataFrame(result_data)

# Save to file
output_file = '16S_biomarkers_by_category_taxa_with_family_NO_WEIS.tsv'
result_df.to_csv(output_file, sep='\t', index=False)

print(f"\n=== Summary ===")
print(f"Created {output_file}")
print(f"Categories: {len(sorted_categories)}")
print(f"Rows: {len(result_df)}")
print(f"Columns: {len(result_df.columns)}")

# Print category breakdown
print("\nCategory breakdown:")
for category in sorted_categories:
    unique_biomarkers = len(set(category_biomarkers[category]))
    total_occurrences = len(category_biomarkers[category])
    print(f"  {category}: {unique_biomarkers} unique biomarkers, {total_occurrences} total occurrences")
