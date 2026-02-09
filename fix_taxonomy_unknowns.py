#!/usr/bin/env python3
"""
Fix Unknown Taxonomy Entries
============================

This script targets specific biomarkers that should have taxonomy data
but returned "Unknown" due to API issues or naming variations.
"""

import pandas as pd
import requests
import time
from xml.etree import ElementTree as ET

def get_ncbi_taxonomy_robust(genus_name):
    """
    Robust taxonomy search with multiple strategies

    Args:
        genus_name: Genus name to search

    Returns:
        Dictionary with taxonomical levels or None if not found
    """
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    # Skip obviously problematic names
    skip_names = ['CAG-83', 'UBA4285', 'CAG-41', 'Clostridium_A', 'Alistipes_A',
                  'Firmicutes', 'Clostridiales', 'Copromonas', 'Limiplasma',
                  'Scatomorpha', 'Faecalibacillus']

    if genus_name in skip_names:
        print(f"Skipping problematic name: {genus_name}")
        return None

    search_terms = [
        f'"{genus_name}"[Scientific Name] AND genus[Rank]',
        f'{genus_name}[Scientific Name]',
        f'"{genus_name}"[All Names]',
        f'{genus_name} genus',
    ]

    for search_term in search_terms:
        try:
            print(f"Trying search: {search_term}")

            # Step 1: Search for taxon ID
            search_url = f"{base_url}esearch.fcgi"
            search_params = {
                'db': 'taxonomy',
                'term': search_term,
                'retmode': 'xml',
                'retmax': 5
            }

            search_response = requests.get(search_url, params=search_params, timeout=10)

            # Add delay between requests
            time.sleep(2.0)

            # Check if response is valid XML
            if not search_response.content.strip().startswith(b'<?xml'):
                print(f"Non-XML response, skipping...")
                continue

            search_root = ET.fromstring(search_response.content)

            # Get taxon IDs
            id_elements = search_root.findall('.//Id')
            if not id_elements:
                continue

            # Try each returned ID
            for id_elem in id_elements[:3]:  # Try up to 3 IDs
                taxon_id = id_elem.text

                # Step 2: Fetch taxonomy details
                fetch_url = f"{base_url}efetch.fcgi"
                fetch_params = {
                    'db': 'taxonomy',
                    'id': taxon_id,
                    'retmode': 'xml'
                }

                fetch_response = requests.get(fetch_url, params=fetch_params, timeout=10)

                # Add delay between requests
                time.sleep(2.0)

                if not fetch_response.content.strip().startswith(b'<?xml'):
                    continue

                fetch_root = ET.fromstring(fetch_response.content)

                # Check if this is actually a genus
                rank_elem = fetch_root.find('.//TaxaSet/Taxon/Rank')
                if rank_elem is not None and rank_elem.text == 'genus':

                    # Extract taxonomy
                    taxonomy = {
                        'domain': 'Unknown',
                        'kingdom': 'Unknown',
                        'phylum': 'Unknown',
                        'class': 'Unknown',
                        'order': 'Unknown',
                        'family': 'Unknown',
                        'genus': 'Unknown'
                    }

                    # Get lineage
                    lineage_elements = fetch_root.findall('.//LineageEx/Taxon')
                    for taxon in lineage_elements:
                        rank_elem = taxon.find('Rank')
                        name_elem = taxon.find('ScientificName')

                        if rank_elem is not None and name_elem is not None:
                            rank = rank_elem.text
                            name = name_elem.text

                            if rank in taxonomy:
                                taxonomy[rank] = name

                    # Get genus name
                    sci_name_elem = fetch_root.find('.//TaxaSet/Taxon/ScientificName')
                    if sci_name_elem is not None:
                        taxonomy['genus'] = sci_name_elem.text

                    print(f"✓ Found taxonomy for {genus_name}: {taxonomy['phylum']}")
                    return taxonomy

        except Exception as e:
            print(f"Error with search term '{search_term}': {e}")
            continue

    print(f"✗ Could not find taxonomy for: {genus_name}")
    return None

def fix_unknowns_in_file(file_path):
    """Fix unknown taxonomy entries in a frequency file"""
    print(f"\nFixing unknowns in: {file_path}")

    # Load file
    df = pd.read_csv(file_path, sep='\t')

    # Find rows with unknown taxonomy
    unknown_mask = df['domain'] == 'Unknown'
    unknown_biomarkers = df[unknown_mask]['biomarker'].tolist()

    print(f"Found {len(unknown_biomarkers)} biomarkers with unknown taxonomy")

    # Fix each unknown biomarker
    for biomarker in unknown_biomarkers:
        genus_name = biomarker.replace('g__', '')
        print(f"\nProcessing: {genus_name}")

        taxonomy = get_ncbi_taxonomy_robust(genus_name)

        if taxonomy:
            # Update the dataframe
            mask = df['biomarker'] == biomarker
            for level, value in taxonomy.items():
                df.loc[mask, level] = value
            print(f"✓ Updated taxonomy for {genus_name}")

        # Longer rate limiting to avoid NCBI blocking
        time.sleep(3.0)

    # Save updated file
    df.to_csv(file_path, sep='\t', index=False)
    print(f"✓ Updated file saved: {file_path}")

    # Report results
    remaining_unknowns = (df['domain'] == 'Unknown').sum()
    print(f"Remaining unknowns: {remaining_unknowns}")

    return df

def main():
    """Fix both frequency files"""
    print("=== FIXING UNKNOWN TAXONOMY ENTRIES ===\n")

    # Fix SMG file
    fix_unknowns_in_file('new_smg_multi_algo_v2_freq.tsv')

    # Fix 16S file
    fix_unknowns_in_file('new_16s_multi_algo_v2_freq.tsv')

    print(f"\n=== TAXONOMY FIXING COMPLETE ===")

if __name__ == "__main__":
    main()