#!/usr/bin/env python3
"""
Get Detailed NCBI Taxonomy Lineages
===================================

Retrieves complete taxonomic lineages from NCBI for verified genera.
"""

import requests
import xml.etree.ElementTree as ET
import time

def get_detailed_ncbi_taxonomy(genus_name, taxid):
    """
    Get detailed taxonomy lineage from NCBI for a given TaxID

    Args:
        genus_name: Name of the genus
        taxid: NCBI Taxonomy ID

    Returns:
        Dictionary with complete lineage
    """

    try:
        # Get detailed taxonomy information
        fetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        fetch_params = {
            'db': 'taxonomy',
            'id': taxid,
            'retmode': 'xml'
        }

        fetch_response = requests.get(fetch_url, params=fetch_params, timeout=10)

        # Parse XML
        root = ET.fromstring(fetch_response.text)

        # Find the taxon
        taxon = root.find('.//Taxon')
        if taxon is None:
            return None

        # Extract basic info
        scientific_name = taxon.find('ScientificName').text if taxon.find('ScientificName') is not None else genus_name
        rank = taxon.find('Rank').text if taxon.find('Rank') is not None else 'unknown'

        # Extract lineage
        lineage_ex = taxon.find('LineageEx')
        taxonomy = {
            'genus': scientific_name,
            'rank': rank,
            'kingdom': 'Unknown',
            'phylum': 'Unknown',
            'class': 'Unknown',
            'order': 'Unknown',
            'family': 'Unknown'
        }

        if lineage_ex is not None:
            for taxon_elem in lineage_ex.findall('Taxon'):
                sci_name = taxon_elem.find('ScientificName').text
                taxon_rank = taxon_elem.find('Rank').text

                # Map ranks to our taxonomy structure
                if taxon_rank in ['superkingdom', 'kingdom']:
                    taxonomy['kingdom'] = sci_name
                elif taxon_rank == 'phylum':
                    taxonomy['phylum'] = sci_name
                elif taxon_rank == 'class':
                    taxonomy['class'] = sci_name
                elif taxon_rank == 'order':
                    taxonomy['order'] = sci_name
                elif taxon_rank == 'family':
                    taxonomy['family'] = sci_name

        return taxonomy

    except Exception as e:
        print(f"Error getting detailed taxonomy for {genus_name}: {e}")
        return None

def verify_ncbi_taxonomies():
    """Get NCBI taxonomy for verified genera"""

    # Verified genera from NCBI with their TaxIDs
    verified_genera = {
        'Eubacterium': '1730',
        'Escherichia': '561',
        'Bifidobacterium': '1678',
        'Alistipes': '239759',
        'Collinsella': '102106'
    }

    print("=== RETRIEVING DETAILED NCBI TAXONOMIES ===\n")

    ncbi_taxonomies = {}

    for genus, taxid in verified_genera.items():
        print(f"Getting taxonomy for {genus} (TaxID: {taxid})...")

        taxonomy = get_detailed_ncbi_taxonomy(genus, taxid)
        if taxonomy:
            ncbi_taxonomies[genus] = taxonomy
            print(f"  ✅ Retrieved: {taxonomy['kingdom']} → {taxonomy['phylum']} → {taxonomy['class']} → {taxonomy['order']} → {taxonomy['family']}")
        else:
            print(f"  ❌ Failed to retrieve detailed taxonomy")

        time.sleep(0.5)  # Be respectful to NCBI servers

    return ncbi_taxonomies

if __name__ == "__main__":
    taxonomies = verify_ncbi_taxonomies()

    # Save results
    print(f"\n=== SAVING NCBI TAXONOMY RESULTS ===")

    with open('/Users/raleigh/Desktop/FIG/Romano_part7/ncbi_verified_taxonomies.txt', 'w') as f:
        f.write("NCBI Verified Taxonomies\n")
        f.write("=" * 50 + "\n\n")

        for genus, taxonomy in taxonomies.items():
            f.write(f"{genus}:\n")
            f.write(f"  Rank: {taxonomy['rank']}\n")
            f.write(f"  Kingdom: {taxonomy['kingdom']}\n")
            f.write(f"  Phylum: {taxonomy['phylum']}\n")
            f.write(f"  Class: {taxonomy['class']}\n")
            f.write(f"  Order: {taxonomy['order']}\n")
            f.write(f"  Family: {taxonomy['family']}\n\n")

    print("\nNCBI taxonomies saved to: ncbi_verified_taxonomies.txt")
    print("\nFor the genera NOT found in NCBI (UBA4285, CAG-*, etc.):")
    print("- These are likely metagenome-assembled genomes")
    print("- Check GTDB database (gtdb.ecogenomic.org)")
    print("- Review original research papers where they were described")
    print("- They may be provisional names pending formal description")