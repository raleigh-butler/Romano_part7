#!/usr/bin/env python3
"""
Verify Taxonomy Against Authoritative Databases
==============================================

This script provides methods to verify microbial taxonomy against
authoritative sources like NCBI Taxonomy and GTDB.
"""

import requests
import time
import pandas as pd
from urllib.parse import quote

def query_ncbi_taxonomy(genus_name):
    """
    Query NCBI Taxonomy database for a genus

    Args:
        genus_name: Name of the genus (e.g., "Bifidobacterium")

    Returns:
        Dictionary with taxonomy information or None if not found
    """

    # Clean the genus name (remove g__ prefix if present)
    clean_name = genus_name.replace('g__', '').strip()

    try:
        # Search for the taxon ID
        search_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        search_params = {
            'db': 'taxonomy',
            'term': f'"{clean_name}"[Scientific Name]',
            'retmode': 'json'
        }

        search_response = requests.get(search_url, params=search_params, timeout=10)
        search_data = search_response.json()

        if not search_data.get('esearchresult', {}).get('idlist'):
            print(f"  ❌ {clean_name}: Not found in NCBI")
            return None

        taxid = search_data['esearchresult']['idlist'][0]

        # Get detailed taxonomy information
        fetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        fetch_params = {
            'db': 'taxonomy',
            'id': taxid,
            'retmode': 'xml'
        }

        fetch_response = requests.get(fetch_url, params=fetch_params, timeout=10)

        # Basic parsing of XML response
        xml_content = fetch_response.text

        print(f"  ✅ {clean_name}: Found in NCBI (TaxID: {taxid})")

        # Extract lineage information (basic parsing)
        taxonomy_info = {
            'genus': clean_name,
            'taxid': taxid,
            'source': 'NCBI',
            'xml_data': xml_content[:500] + '...' if len(xml_content) > 500 else xml_content
        }

        return taxonomy_info

    except Exception as e:
        print(f"  ❌ {clean_name}: Error querying NCBI - {str(e)}")
        return None

def verify_biomarker_taxonomy(biomarker_list):
    """
    Verify taxonomy for a list of biomarkers

    Args:
        biomarker_list: List of biomarker names

    Returns:
        Dictionary with verification results
    """

    print("=== VERIFYING TAXONOMY AGAINST NCBI ===\n")

    verification_results = {}

    for i, biomarker in enumerate(biomarker_list):
        print(f"{i+1:2d}. Verifying {biomarker}...")

        # Query NCBI
        ncbi_result = query_ncbi_taxonomy(biomarker)
        verification_results[biomarker] = ncbi_result

        # Be respectful to NCBI servers
        time.sleep(0.5)

    return verification_results

def check_problematic_biomarkers():
    """Check the biomarkers that had 'Unknown' or questionable taxonomy"""

    # Biomarkers that were previously "Unknown" or clearly wrong
    problematic_biomarkers = [
        'Eubacterium',
        'Clostridiales',
        'Firmicutes',
        'Escherichia',
        'Bifidobacterium',
        'Alistipes',
        'Collinsella',
        'UBA4285',
        'Blautia_A',
        'CAG-83',
        'CAG-41',
        'Fusobacterium_A',
        'Haemophilus_D'
    ]

    print(f"Checking {len(problematic_biomarkers)} problematic biomarkers against NCBI...\n")

    results = verify_biomarker_taxonomy(problematic_biomarkers)

    print(f"\n=== VERIFICATION SUMMARY ===")
    found_count = sum(1 for r in results.values() if r is not None)
    print(f"Found in NCBI: {found_count}/{len(problematic_biomarkers)}")

    return results

if __name__ == "__main__":
    results = check_problematic_biomarkers()

    # Save results for manual review
    print(f"\nSaving verification results to taxonomy_verification_results.txt...")

    with open('/Users/raleigh/Desktop/FIG/Romano_part7/taxonomy_verification_results.txt', 'w') as f:
        f.write("NCBI Taxonomy Verification Results\n")
        f.write("=" * 50 + "\n\n")

        for biomarker, result in results.items():
            f.write(f"Biomarker: {biomarker}\n")
            if result:
                f.write(f"  Status: Found\n")
                f.write(f"  NCBI TaxID: {result['taxid']}\n")
                f.write(f"  Source: {result['source']}\n")
            else:
                f.write(f"  Status: Not found or error\n")
            f.write("\n")

    print("Results saved. Please review taxonomy_verification_results.txt")
    print("\nFor proper taxonomy verification, we should:")
    print("1. Review NCBI results")
    print("2. Cross-check with GTDB (gtdb.ecogenomic.org)")
    print("3. Verify against original research papers")
    print("4. Check if genus names are current (not synonyms)")