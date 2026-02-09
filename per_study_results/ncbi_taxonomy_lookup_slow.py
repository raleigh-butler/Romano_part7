#!/usr/bin/env python3
import pandas as pd
import requests
import xml.etree.ElementTree as ET
import time

def query_ncbi_taxonomy(genus_name, delay=1.0):
    """Query NCBI taxonomy database for genus family information with longer delay"""
    try:
        # Clean the genus name
        clean_name = genus_name.replace('g__', '').strip()

        # Remove GTDB suffixes like _A, _B, _C, etc.
        base_name = clean_name.split('_')[0]

        # Skip obvious GTDB placeholder names
        if base_name.startswith(('CAG-', 'UBA', 'UMGS', 'RUG')):
            print(f"  Skipping GTDB placeholder: {genus_name}")
            return "Unknown"

        print(f"  Querying NCBI for: {base_name} (from {genus_name})")

        # Step 1: Search for the taxon ID
        search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        search_params = {
            'db': 'taxonomy',
            'term': f"{base_name}[Scientific Name]",
            'retmode': 'json'
        }

        search_response = requests.get(search_url, params=search_params)
        search_response.raise_for_status()
        search_data = search_response.json()

        if 'esearchresult' not in search_data or 'idlist' not in search_data['esearchresult']:
            print(f"    No results found for {base_name}")
            return "Unknown"

        id_list = search_data['esearchresult']['idlist']
        if not id_list:
            print(f"    No taxonomy ID found for {base_name}")
            return "Unknown"

        taxon_id = id_list[0]
        time.sleep(delay)  # Rate limiting with configurable delay

        # Step 2: Fetch the taxonomy information
        fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        fetch_params = {
            'db': 'taxonomy',
            'id': taxon_id,
            'retmode': 'xml'
        }

        fetch_response = requests.get(fetch_url, params=fetch_params)
        fetch_response.raise_for_status()

        # Parse XML
        root = ET.fromstring(fetch_response.content)

        # Find family in the lineage
        lineage = root.find('.//Lineage')
        if lineage is not None:
            lineage_text = lineage.text
            # Look for family names (usually end with 'aceae')
            for taxon in lineage_text.split('; '):
                if taxon.endswith('aceae') or taxon.endswith('idae'):
                    print(f"    Found family: {taxon}")
                    return taxon

        # Alternative: check LineageEx for explicit rank="family"
        for taxon in root.findall('.//LineageEx/Taxon'):
            rank = taxon.find('Rank')
            if rank is not None and rank.text == 'family':
                family_name = taxon.find('ScientificName')
                if family_name is not None:
                    print(f"    Found family: {family_name.text}")
                    return family_name.text

        print(f"    No family found for {base_name}")
        return "Unknown"

    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 429:
            print(f"    Rate limit hit for {genus_name}, waiting {delay*2}s...")
            time.sleep(delay * 2)
            return "Unknown"
        else:
            print(f"    HTTP error for {genus_name}: {e}")
            return "Unknown"
    except Exception as e:
        print(f"    Error querying {genus_name}: {e}")
        return "Unknown"

# Read the taxonomy file
print("Reading taxonomy_16S.tsv...")
df = pd.read_csv('taxonomy_16S.tsv', sep='\t')

# Count unknowns
unknown_count = (df['Family'] == 'Unknown').sum()
print(f"\nFound {unknown_count} unknown families to query\n")

# Query NCBI for unknowns with 1 second delay
updates = 0
for idx, row in df.iterrows():
    if row['Family'] == 'Unknown':
        print(f"Processing row {idx+1}: {row['Biomarker']}")
        family = query_ncbi_taxonomy(row['Biomarker'], delay=1.0)
        if family != 'Unknown':
            df.at[idx, 'Family'] = family
            updates += 1
        time.sleep(1.0)  # Additional delay between requests

print(f"\n\nSuccessfully found {updates} new families")

# Save the updated file
output_file = 'taxonomy_16S.tsv'
df.to_csv(output_file, sep='\t', index=False)
print(f"Updated file saved to {output_file}")
