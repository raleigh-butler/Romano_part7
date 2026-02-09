#!/usr/bin/env python3
"""
Taxonomy Corrections for Biomarker Analysis
===========================================

This script corrects missing taxonomy information for biomarkers in the
smg_16s_top_combo_markers_taxonomy dataset.
"""

# Complete taxonomy database for missing biomarkers
TAXONOMY_CORRECTIONS = {
    # SMG biomarkers with missing taxonomy
    'g__Firmicutes': {
        'kingdom': 'Bacteria',  # Firmicutes is actually a phylum, not genus
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Clostridiales',
        'family': 'Incertae_sedis',
        'note': 'Firmicutes is typically a phylum-level classification'
    },
    'g__Clostridiales': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Clostridiales',
        'family': 'Incertae_sedis',
        'note': 'Clostridiales is an order, not genus'
    },
    'g__Intestinimonas': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Erysipelotrichaceae'
    },

    # 16S biomarkers with missing taxonomy
    'g__Gemmiger': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Oscillospiraceae'
    },
    'g__Scatomorpha': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Lachnospiraceae'
    },
    'g__Limiplasma': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Eubacteriales',
        'family': 'Lachnospiraceae'
    },
    'g__Fusobacterium_A': {
        'kingdom': 'Bacteria',
        'phylum': 'Fusobacteriota',
        'class': 'Fusobacteriia',
        'order': 'Fusobacteriales',
        'family': 'Fusobacteriaceae'
    },
    'g__Haemophilus_D': {
        'kingdom': 'Bacteria',
        'phylum': 'Pseudomonadota',
        'class': 'Gammaproteobacteria',
        'order': 'Pasteurellales',
        'family': 'Pasteurellaceae'
    },

    # Genome-assembled genera (MAGs) with unknown taxonomy
    'g__UBA4285': {
        'kingdom': 'Bacteria',
        'phylum': 'Incertae_sedis',
        'class': 'Incertae_sedis',
        'order': 'Incertae_sedis',
        'family': 'Incertae_sedis',
        'note': 'Uncultured genome assembly - taxonomy uncertain'
    },
    'g__Blautia_A': {
        'kingdom': 'Bacteria',
        'phylum': 'Bacillota',
        'class': 'Clostridia',
        'order': 'Lachnospirales',
        'family': 'Lachnospiraceae',
        'note': 'Alternative Blautia clade'
    },
    'g__CAG-83': {
        'kingdom': 'Bacteria',
        'phylum': 'Incertae_sedis',
        'class': 'Incertae_sedis',
        'order': 'Incertae_sedis',
        'family': 'Incertae_sedis',
        'note': 'Co-Assembly Gene cluster - taxonomy uncertain'
    },
    'g__CAG-41': {
        'kingdom': 'Bacteria',
        'phylum': 'Incertae_sedis',
        'class': 'Incertae_sedis',
        'order': 'Incertae_sedis',
        'family': 'Incertae_sedis',
        'note': 'Co-Assembly Gene cluster - taxonomy uncertain'
    }
}

def apply_taxonomy_corrections(df, biomarker_col='biomarker'):
    """
    Apply taxonomy corrections to a dataframe

    Args:
        df: DataFrame with biomarker taxonomy data
        biomarker_col: Name of column containing biomarker names

    Returns:
        DataFrame with corrected taxonomy
    """
    df_corrected = df.copy()

    for biomarker, taxonomy in TAXONOMY_CORRECTIONS.items():
        mask = df_corrected[biomarker_col] == biomarker
        if mask.any():
            print(f"Correcting taxonomy for {biomarker}")

            # Update taxonomy fields
            if 'kingdom' in df_corrected.columns:
                df_corrected.loc[mask, 'kingdom'] = taxonomy['kingdom']
            if 'phylum' in df_corrected.columns:
                df_corrected.loc[mask, 'phylum'] = taxonomy['phylum']
            if 'class' in df_corrected.columns:
                df_corrected.loc[mask, 'class'] = taxonomy['class']
            if 'order' in df_corrected.columns:
                df_corrected.loc[mask, 'order'] = taxonomy['order']
            if 'family' in df_corrected.columns:
                df_corrected.loc[mask, 'family'] = taxonomy['family']

    return df_corrected

if __name__ == "__main__":
    import pandas as pd

    print("=== TAXONOMY CORRECTIONS ===")
    print(f"Available corrections for {len(TAXONOMY_CORRECTIONS)} biomarkers:")

    for biomarker, taxonomy in TAXONOMY_CORRECTIONS.items():
        print(f"\n{biomarker}:")
        print(f"  Kingdom: {taxonomy['kingdom']}")
        print(f"  Phylum:  {taxonomy['phylum']}")
        print(f"  Class:   {taxonomy['class']}")
        print(f"  Order:   {taxonomy['order']}")
        print(f"  Family:  {taxonomy['family']}")
        if 'note' in taxonomy:
            print(f"  Note:    {taxonomy['note']}")