#!/usr/bin/env python3
"""
Add Taxonomical Information to Frequency Files
==============================================

This script adds NCBI taxonomy information to the biomarker frequency files.
It fetches taxonomical hierarchy for each genus-level biomarker.
"""

import pandas as pd
import requests
import time
from xml.etree import ElementTree as ET

def get_ncbi_taxonomy(genus_name):
    """
    Get taxonomical information for a genus from NCBI

    Args:
        genus_name: Genus name (without g__ prefix)

    Returns:
        Dictionary with taxonomical levels
    """
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    try:
        # Step 1: Search for the taxon ID
        search_url = f"{base_url}esearch.fcgi"
        search_params = {
            'db': 'taxonomy',
            'term': f'"{genus_name}"[Scientific Name] AND genus[Rank]',
            'retmode': 'xml'
        }

        search_response = requests.get(search_url, params=search_params)
        search_root = ET.fromstring(search_response.content)

        # Get the first taxon ID
        id_elements = search_root.findall('.//Id')
        if not id_elements:
            print(f"No taxonomy found for: {genus_name}")
            return create_empty_taxonomy()

        taxon_id = id_elements[0].text

        # Step 2: Fetch detailed taxonomy information
        fetch_url = f"{base_url}efetch.fcgi"
        fetch_params = {
            'db': 'taxonomy',
            'id': taxon_id,
            'retmode': 'xml'
        }

        fetch_response = requests.get(fetch_url, params=fetch_params)
        fetch_root = ET.fromstring(fetch_response.content)

        # Extract taxonomical hierarchy
        taxonomy = create_empty_taxonomy()

        # Get lineage information
        lineage_elements = fetch_root.findall('.//LineageEx/Taxon')

        for taxon in lineage_elements:
            rank_elem = taxon.find('Rank')
            name_elem = taxon.find('ScientificName')

            if rank_elem is not None and name_elem is not None:
                rank = rank_elem.text
                name = name_elem.text

                if rank in taxonomy:
                    taxonomy[rank] = name

        # Also get the genus name from the main record
        sci_name_elem = fetch_root.find('.//TaxaSet/Taxon/ScientificName')
        if sci_name_elem is not None:
            taxonomy['genus'] = sci_name_elem.text

        print(f"✓ Found taxonomy for: {genus_name}")
        return taxonomy

    except Exception as e:
        print(f"✗ Error fetching taxonomy for {genus_name}: {e}")
        return create_empty_taxonomy()

def create_empty_taxonomy():
    """Create empty taxonomy dictionary"""
    return {
        'domain': 'Unknown',
        'kingdom': 'Unknown',
        'phylum': 'Unknown',
        'class': 'Unknown',
        'order': 'Unknown',
        'family': 'Unknown',
        'genus': 'Unknown'
    }

def add_taxonomy_to_freq_file(input_file, output_file):
    """
    Add taxonomy information to a frequency file

    Args:
        input_file: Input frequency TSV file
        output_file: Output file with taxonomy added
    """
    print(f"\nProcessing {input_file}...")

    # Read frequency file
    df = pd.read_csv(input_file, sep='\t')

    # Initialize taxonomy columns
    taxonomy_levels = ['domain', 'kingdom', 'phylum', 'class', 'order', 'family', 'genus']
    for level in taxonomy_levels:
        df[level] = 'Unknown'

    # Process each biomarker
    for idx, row in df.iterrows():
        biomarker = row['biomarker']

        # Remove g__ prefix
        genus_name = biomarker.replace('g__', '')

        print(f"Fetching taxonomy for: {genus_name}")

        # Get taxonomy from NCBI
        taxonomy = get_ncbi_taxonomy(genus_name)

        # Update dataframe
        for level in taxonomy_levels:
            df.at[idx, level] = taxonomy[level]

        # Rate limiting - be respectful to NCBI
        time.sleep(0.5)

    # Reorder columns: biomarker, frequency, percentage, then taxonomy levels
    column_order = ['biomarker', 'frequency', 'percentage'] + taxonomy_levels
    df = df[column_order]

    # Save enhanced file
    df.to_csv(output_file, sep='\t', index=False)
    print(f"✓ Enhanced file saved: {output_file}")

    return df

def main():
    """Main function to process both frequency files"""
    print("=== ADDING TAXONOMY TO FREQUENCY FILES ===\n")

    # Process SMG frequency file
    smg_enhanced = add_taxonomy_to_freq_file(
        'new_smg_multi_algo_v2_freq.tsv',
        'new_smg_multi_algo_v2_freq.tsv'  # Overwrite original
    )

    # Process 16S frequency file
    s16s_enhanced = add_taxonomy_to_freq_file(
        'new_16s_multi_algo_v2_freq.tsv',
        'new_16s_multi_algo_v2_freq.tsv'  # Overwrite original
    )

    print(f"\n=== TAXONOMY ENHANCEMENT COMPLETE ===")
    print("Enhanced files:")
    print("- new_smg_multi_algo_v2_freq.tsv (with taxonomy)")
    print("- new_16s_multi_algo_v2_freq.tsv (with taxonomy)")
    print("\nNew columns added:")
    print("- domain, kingdom, phylum, class, order, family, genus")

if __name__ == "__main__":
    main()