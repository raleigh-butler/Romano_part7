#!/usr/bin/env python3
"""
Correct Taxonomy in Sheet1-Table1.tsv
====================================

This script corrects the extensive taxonomy errors in the Sheet1-Table1.tsv file.
Many biomarkers have completely wrong taxonomy assignments.
"""

import pandas as pd

# Comprehensive taxonomy database for correct assignments
CORRECT_TAXONOMY = {
    # SMG biomarkers
    'Bifidobacterium': {
        'kingdom': 'Bacteria',
        'phylum': 'Actinomycetota',
        'class': 'Actinomycetes',
        'order': 'Bifidobacteriales',
        'family': 'Bifidobacteriaceae'
    },
    'Streptococcus': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Bacilli',
        'order': 'Lactobacillales',
        'family': 'Streptococcaceae'
    },
    'Lactobacillus': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Bacilli',
        'order': 'Lactobacillales',
        'family': 'Lactobacillaceae'
    },
    'Eubacterium': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Eubacteriaceae'
    },
    'Anaerostipes': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Firmicutes': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Incertae_sedis',
        'order': 'Incertae_sedis',
        'family': 'Incertae_sedis'
    },
    'Alistipes': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacteroidota',
        'class': 'Bacteroidia',
        'order': 'Bacteroidales',
        'family': 'Rikenellaceae'
    },
    'Collinsella': {
        'kingdom': 'Bacteria',
        'phylum': 'Actinomycetota',
        'class': 'Coriobacteriia',
        'order': 'Coriobacteriales',
        'family': 'Coriobacteriaceae'
    },
    'Clostridiales': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Clostridiales',
        'family': 'Incertae_sedis'
    },
    'Clostridium': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Clostridiaceae'
    },
    'Ruminococcus': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Oscillospiraceae'
    },
    'Prevotella': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacteroidota',
        'class': 'Bacteroidia',
        'order': 'Bacteroidales',
        'family': 'Prevotellaceae'
    },
    'Oscillibacter': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Oscillospiraceae'
    },
    'Bacteroides': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacteroidota',
        'class': 'Bacteroidia',
        'order': 'Bacteroidales',
        'family': 'Bacteroidaceae'
    },
    'Hungatella': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Intestinimonas': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Erysipelotrichaceae'
    },
    'Dialister': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Negativicutes',
        'order': 'Veillonellales',
        'family': 'Veillonellaceae'
    },
    'Eisenbergiella': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Flavonifractor': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Oscillospiraceae'
    },
    'Roseburia': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Blautia': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Coprococcus': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Parabacteroides': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacteroidota',
        'class': 'Bacteroidia',
        'order': 'Bacteroidales',
        'family': 'Tannerellaceae'
    },
    'Akkermansia': {
        'kingdom': 'Bacteria',
        'phylum': 'Verrucomicrobiota',
        'class': 'Verrucomicrobiia',
        'order': 'Verrucomicrobiales',
        'family': 'Akkermansiaceae'
    },
    'Barnesiella': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacteroidota',
        'class': 'Bacteroidia',
        'order': 'Bacteroidales',
        'family': 'Barnesiellaceae'
    },
    'Fusicatenibacter': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Eggerthella': {
        'kingdom': 'Bacteria',
        'phylum': 'Actinomycetota',
        'class': 'Coriobacteriia',
        'order': 'Eggerthellales',
        'family': 'Eggerthellaceae'
    },
    'Dorea': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Escherichia': {
        'kingdom': 'Bacteria',
        'phylum': 'Pseudomonadota',
        'class': 'Gammaproteobacteria',
        'order': 'Enterobacterales',
        'family': 'Enterobacteriaceae'
    },
    'Odoribacter': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacteroidota',
        'class': 'Bacteroidia',
        'order': 'Bacteroidales',
        'family': 'Odoribacteraceae'
    },

    # 16S biomarkers
    'Ruthenibacterium': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Oscillospiraceae'
    },
    'UBA4285': {
        'kingdom': 'Bacteria',
        'phylum': 'Incertae_sedis',
        'class': 'Incertae_sedis',
        'order': 'Incertae_sedis',
        'family': 'Incertae_sedis'
    },
    'Faecalibacterium': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Oscillospiraceae'
    },
    'Copromonas': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Blautia_A': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Gemmiger': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Oscillospiraceae'
    },
    'Mesosutterella': {
        'kingdom': 'Bacteria',
        'phylum': 'Pseudomonadota',
        'class': 'Betaproteobacteria',
        'order': 'Burkholderiales',
        'family': 'Sutterellaceae'
    },
    'Agathobacter': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Limosilactobacillus': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Bacilli',
        'order': 'Lactobacillales',
        'family': 'Lactobacillaceae'
    },
    'Agathobaculum': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Butyricicoccaceae'
    },
    'Scatomorpha': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Lachnospiraceae'
    },
    'Limiplasma': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Lachnospiraceae'
    },
    'Ventrimonas': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'Lachnospira': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    },
    'CAG-83': {
        'kingdom': 'Bacteria',
        'phylum': 'Incertae_sedis',
        'class': 'Incertae_sedis',
        'order': 'Incertae_sedis',
        'family': 'Incertae_sedis'
    },
    'Fusobacterium_A': {
        'kingdom': 'Bacteria',
        'phylum': 'Fusobacteriota',
        'class': 'Fusobacteriia',
        'order': 'Fusobacteriales',
        'family': 'Fusobacteriaceae'
    },
    'Dysosmobacter': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Oscillospiraceae'
    },
    'CAG-41': {
        'kingdom': 'Bacteria',
        'phylum': 'Incertae_sedis',
        'class': 'Incertae_sedis',
        'order': 'Incertae_sedis',
        'family': 'Incertae_sedis'
    },
    'Haemophilus_D': {
        'kingdom': 'Bacteria',
        'phylum': 'Pseudomonadota',
        'class': 'Gammaproteobacteria',
        'order': 'Pasteurellales',
        'family': 'Pasteurellaceae'
    },
    'Enterocloster': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae'
    }
}

def correct_taxonomy_in_sheet1():
    """Correct the taxonomy in Sheet1-Table1.tsv"""

    print("=== CORRECTING SHEET1-TABLE1.TSV TAXONOMY ===\n")

    # Read the original file
    input_file = '/Users/raleigh/Desktop/FIG/Romano_part7/smg_16s_top_combo_markers_taxonomy/Sheet1-Table1.tsv'
    df = pd.read_csv(input_file, sep='\t')

    print(f"1. Loaded original file with {len(df)} rows")

    # Create a corrected copy
    df_corrected = df.copy()
    corrections_made = []

    print("2. Correcting SMG biomarker taxonomy...")
    # Correct SMG biomarkers (columns 3-7: kingdom, phylum, class, order, family)
    for idx, row in df_corrected.iterrows():
        biomarker = row['SMG_top_combo_top_biomarkers']
        if pd.notna(biomarker) and biomarker in CORRECT_TAXONOMY:
            correct_tax = CORRECT_TAXONOMY[biomarker]

            # Update SMG taxonomy columns
            df_corrected.at[idx, 'kingdom'] = correct_tax['kingdom']
            df_corrected.at[idx, 'phylum'] = correct_tax['phylum']
            df_corrected.at[idx, 'class'] = correct_tax['class']
            df_corrected.at[idx, 'order'] = correct_tax['order']
            df_corrected.at[idx, 'family'] = correct_tax['family']

            corrections_made.append(f"SMG: {biomarker}")

    print("3. Correcting 16S biomarker taxonomy...")
    # Correct 16S biomarkers (columns 12-16: kingdom.1, phylum.1, class.1, order.1, family.1)
    for idx, row in df_corrected.iterrows():
        biomarker = row['16S_top_combo_top_biomarkers']
        if pd.notna(biomarker) and biomarker in CORRECT_TAXONOMY:
            correct_tax = CORRECT_TAXONOMY[biomarker]

            # Update 16S taxonomy columns
            df_corrected.at[idx, 'kingdom.1'] = correct_tax['kingdom']
            df_corrected.at[idx, 'phylum.1'] = correct_tax['phylum']
            df_corrected.at[idx, 'class.1'] = correct_tax['class']
            df_corrected.at[idx, 'order.1'] = correct_tax['order']
            df_corrected.at[idx, 'family.1'] = correct_tax['family']

            corrections_made.append(f"16S: {biomarker}")

    # Save the corrected file
    output_file = '/Users/raleigh/Desktop/FIG/Romano_part7/smg_16s_top_combo_markers_taxonomy/Sheet1-Table1_corrected.tsv'
    df_corrected.to_csv(output_file, sep='\t', index=False)

    print(f"4. Corrected file saved to: Sheet1-Table1_corrected.tsv")
    print(f"   Total corrections made: {len(corrections_made)}")

    print(f"\n=== CORRECTIONS SUMMARY ===")
    print(f"Taxonomy corrected for {len(set(corrections_made))} biomarkers:")
    for correction in sorted(set(corrections_made)):
        print(f"  - {correction}")

    return df_corrected

if __name__ == "__main__":
    correct_taxonomy_in_sheet1()