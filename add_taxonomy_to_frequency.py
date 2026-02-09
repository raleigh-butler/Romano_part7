#!/usr/bin/env python3
"""
Add Taxonomy Information to Biomarker Frequency Analysis
=======================================================

Uses ETE3 toolkit to add taxonomical information to biomarker frequency files.
Removes "g__" prefix from biomarker names before taxonomy lookup.
"""

import pandas as pd
from ete3 import NCBITaxa
import time
import warnings
warnings.filterwarnings('ignore')

def get_taxonomy_info(genus_name):
    """
    Get taxonomical information for a genus name using ETE3

    Args:
        genus_name: Genus name (without g__ prefix)

    Returns:
        dict: Taxonomy information
    """
    ncbi = NCBITaxa()

    try:
        # Search for the genus name
        name2taxid = ncbi.get_name_translator([genus_name])

        if genus_name in name2taxid:
            taxid = name2taxid[genus_name][0]

            # Get lineage
            lineage = ncbi.get_lineage(taxid)

            # Get names for lineage
            names = ncbi.get_taxid_translator(lineage)

            # Extract specific taxonomic levels
            taxonomy_info = {
                'kingdom': 'Unknown',
                'phylum': 'Unknown',
                'class': 'Unknown',
                'order': 'Unknown',
                'family': 'Unknown',
                'genus': genus_name
            }

            # Get ranks for each taxid in lineage
            ranks = ncbi.get_rank(lineage)

            for taxid in lineage:
                rank = ranks.get(taxid, '')
                name = names.get(taxid, '')

                if rank in taxonomy_info:
                    taxonomy_info[rank] = name

            return taxonomy_info

        else:
            print(f"Warning: Could not find taxonomy for '{genus_name}'")
            return {
                'kingdom': 'Unknown',
                'phylum': 'Unknown',
                'class': 'Unknown',
                'order': 'Unknown',
                'family': 'Unknown',
                'genus': genus_name
            }

    except Exception as e:
        print(f"Error looking up taxonomy for '{genus_name}': {e}")
        return {
            'kingdom': 'Unknown',
            'phylum': 'Unknown',
            'class': 'Unknown',
            'order': 'Unknown',
            'family': 'Unknown',
            'genus': genus_name
        }

def add_taxonomy_to_frequency_file(input_file, output_file):
    """
    Add taxonomy information to biomarker frequency file

    Args:
        input_file: Input TSV file with biomarker frequencies
        output_file: Output TSV file with added taxonomy
    """
    print(f"Processing: {input_file}")

    # Read the frequency analysis file
    df = pd.read_csv(input_file, sep='\t')
    print(f"Loaded {len(df)} biomarkers")

    # Initialize NCBI taxonomy database
    print("Initializing NCBI taxonomy database...")
    ncbi = NCBITaxa()

    # Add taxonomy columns
    taxonomy_data = []

    print("Looking up taxonomy information...")
    for idx, row in df.iterrows():
        biomarker = row['biomarker']

        # Remove g__ prefix for taxonomy lookup
        genus_name = biomarker.replace('g__', '')

        print(f"  {idx+1}/{len(df)}: {genus_name}")

        # Get taxonomy info
        taxonomy_info = get_taxonomy_info(genus_name)

        # Combine original data with taxonomy
        combined_data = {
            'biomarker': biomarker,
            'genus_clean': genus_name,
            'frequency': row['frequency'],
            'percentage': row['percentage'],
            'kingdom': taxonomy_info['kingdom'],
            'phylum': taxonomy_info['phylum'],
            'class': taxonomy_info['class'],
            'order': taxonomy_info['order'],
            'family': taxonomy_info['family']
        }

        taxonomy_data.append(combined_data)

    # Create new dataframe with taxonomy
    result_df = pd.DataFrame(taxonomy_data)

    # Reorder columns for better readability
    column_order = ['biomarker', 'genus_clean', 'frequency', 'percentage',
                   'kingdom', 'phylum', 'class', 'order', 'family']
    result_df = result_df[column_order]

    # Save enhanced file
    result_df.to_csv(output_file, sep='\t', index=False)

    print(f"Enhanced file saved to: {output_file}")
    print(f"Added taxonomy information for {len(result_df)} biomarkers")

    return result_df

def main():
    """Main function to process both frequency files"""
    print("=== ADDING TAXONOMY TO BIOMARKER FREQUENCY ANALYSIS ===\n")

    start_time = time.time()

    # Process SMG file
    print("1. Processing SMG biomarker frequency file...")
    smg_result = add_taxonomy_to_frequency_file(
        '/Users/raleigh/Desktop/FIG/Romano_part7/smg_biomarker_frequency_analysis.tsv',
        '/Users/raleigh/Desktop/FIG/Romano_part7/smg_biomarker_frequency_analysis_with_taxonomy.tsv'
    )

    print("\n" + "="*80 + "\n")

    # Process 16s file
    print("2. Processing 16s biomarker frequency file...")
    s16s_result = add_taxonomy_to_frequency_file(
        '/Users/raleigh/Desktop/FIG/Romano_part7/16s_biomarker_frequency_analysis.tsv',
        '/Users/raleigh/Desktop/FIG/Romano_part7/16s_biomarker_frequency_analysis_with_taxonomy.tsv'
    )

    elapsed_time = time.time() - start_time
    print(f"\n=== TAXONOMY ENHANCEMENT COMPLETE ===")
    print(f"Total time: {elapsed_time:.1f}s")
    print("\nFiles created:")
    print("- smg_biomarker_frequency_analysis_with_taxonomy.tsv")
    print("- 16s_biomarker_frequency_analysis_with_taxonomy.tsv")

    # Show sample of enhanced data
    print(f"\nSample SMG data with taxonomy:")
    print(smg_result.head(5).to_string(index=False))

if __name__ == "__main__":
    main()