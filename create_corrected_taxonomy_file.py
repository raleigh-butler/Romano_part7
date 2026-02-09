#!/usr/bin/env python3
"""
Create Corrected Taxonomy Spreadsheet
====================================

Creates a new TSV file combining SMG and 16S biomarker data with corrected taxonomy
information for use in Numbers or Excel.
"""

import pandas as pd
from taxonomy_corrections import apply_taxonomy_corrections

def create_combined_corrected_file():
    """Create combined SMG and 16S file with corrected taxonomy"""

    print("=== CREATING CORRECTED TAXONOMY FILE ===\n")

    # Load the existing taxonomy files
    print("1. Loading SMG biomarker taxonomy data...")
    smg_df = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_part7/smg_biomarker_frequency_analysis_with_taxonomy.tsv', sep='\t')
    print(f"   Loaded {len(smg_df)} SMG biomarkers")

    print("2. Loading 16S biomarker taxonomy data...")
    s16s_df = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_part7/16s_biomarker_frequency_analysis_with_taxonomy.tsv', sep='\t')
    print(f"   Loaded {len(s16s_df)} 16S biomarkers")

    # Apply taxonomy corrections
    print("\n3. Applying taxonomy corrections to SMG data...")
    smg_corrected = apply_taxonomy_corrections(smg_df)

    print("4. Applying taxonomy corrections to 16S data...")
    s16s_corrected = apply_taxonomy_corrections(s16s_df)

    # Add data source column
    smg_corrected['data_source'] = 'SMG'
    s16s_corrected['data_source'] = '16S'

    # Combine the datasets
    print("\n5. Combining SMG and 16S data...")
    combined_df = pd.concat([smg_corrected, s16s_corrected], ignore_index=True)

    # Reorder columns for better organization
    column_order = [
        'data_source', 'biomarker', 'genus_clean', 'frequency', 'percentage',
        'kingdom', 'phylum', 'class', 'order', 'family'
    ]
    combined_df = combined_df[column_order]

    # Sort by data source, then by frequency (descending)
    combined_df = combined_df.sort_values(['data_source', 'frequency'], ascending=[True, False])

    # Save the corrected combined file
    output_file = '/Users/raleigh/Desktop/FIG/Romano_part7/smg_16s_top_combo_markers_taxonomy_corrected.tsv'
    combined_df.to_csv(output_file, sep='\t', index=False)

    print(f"\n6. Combined file saved to: smg_16s_top_combo_markers_taxonomy_corrected.tsv")
    print(f"   Total biomarkers: {len(combined_df)}")
    print(f"   SMG biomarkers: {len(combined_df[combined_df['data_source'] == 'SMG'])}")
    print(f"   16S biomarkers: {len(combined_df[combined_df['data_source'] == '16S'])}")

    # Check for any remaining unknown values
    unknown_count = (combined_df == 'Unknown').sum().sum()
    if unknown_count > 0:
        print(f"\n   Note: {unknown_count} 'Unknown' values remain (likely for MAG/CAG entries)")
    else:
        print("\n   ✓ All taxonomy fields have been filled!")

    # Display summary of corrections made
    print("\n=== CORRECTIONS SUMMARY ===")
    corrections_made = []

    # Check SMG corrections
    for biomarker in ['g__Firmicutes', 'g__Clostridiales', 'g__Intestinimonas']:
        if biomarker in smg_corrected['biomarker'].values:
            corrections_made.append(f"SMG: {biomarker}")

    # Check 16S corrections
    for biomarker in ['g__Gemmiger', 'g__Scatomorpha', 'g__Limiplasma', 'g__Fusobacterium_A', 'g__Haemophilus_D', 'g__Blautia_A']:
        if biomarker in s16s_corrected['biomarker'].values:
            corrections_made.append(f"16S: {biomarker}")

    print(f"Taxonomy corrected for {len(corrections_made)} biomarkers:")
    for correction in corrections_made:
        print(f"  - {correction}")

    print(f"\nThe corrected file is ready for import into Numbers or Excel!")

    return combined_df

if __name__ == "__main__":
    create_combined_corrected_file()