#!/usr/bin/env python3
import pandas as pd

print("Reading updated taxonomy_16S.tsv...")
tax_16s = pd.read_csv('taxonomy_16S.tsv', sep='\t')
# Create a mapping dictionary: biomarker -> family
mapping_16s = dict(zip(tax_16s['Biomarker'], tax_16s['Family']))
print(f"Loaded {len(mapping_16s)} 16S taxonomy mappings")

# Update 16S biomarkers file
print("\nUpdating 16S_biomarkers_by_category_taxa_with_family.tsv...")
df_16s = pd.read_csv('16S_biomarkers_by_category_taxa_with_family.tsv', sep='\t')

# Update all FAMILY columns (every 3rd column starting from column 2)
updates_16s = 0
for i in range(2, len(df_16s.columns), 3):  # FAMILY columns are at positions 2, 5, 8, 11, etc.
    col_name = df_16s.columns[i]
    biomarker_col = df_16s.columns[i-1]  # Biomarker column is one before FAMILY

    if 'FAMILY' in col_name or 'Family' in col_name:
        for idx, row in df_16s.iterrows():
            biomarker = row[biomarker_col]
            if pd.notna(biomarker) and biomarker in mapping_16s:
                old_family = row[col_name]
                new_family = mapping_16s[biomarker]
                if old_family != new_family:
                    df_16s.at[idx, col_name] = new_family
                    updates_16s += 1

print(f"Updated {updates_16s} family entries in 16S file")
df_16s.to_csv('16S_biomarkers_by_category_taxa_with_family.tsv', sep='\t', index=False)
print("Saved updated 16S_biomarkers_by_category_taxa_with_family.tsv")

# For SMG, read the multi-algo taxonomy file
print("\nReading SMG taxonomy from new_smg_16s_taxonomy_multi_algo_v2.tsv...")
tax_multi = pd.read_csv('../new_smg_16s_taxonomy_multi_algo_v2.tsv', sep='\t', skiprows=1)

# The SMG columns are the first set (before the empty column separator)
# Find where the empty column is
empty_col_idx = None
for i, col in enumerate(tax_multi.columns):
    if col == '' or pd.isna(col) or str(col).strip() == '':
        empty_col_idx = i
        break

if empty_col_idx:
    smg_data = tax_multi.iloc[:, :empty_col_idx]
    # Assuming structure: biomarker, phylum, class, order, family, genus, species, sample_id, family_again
    # Based on previous code, family was at index 8
    if len(smg_data.columns) > 8:
        mapping_smg = dict(zip(smg_data.iloc[:, 0], smg_data.iloc[:, 8]))
    else:
        # Fallback: try column 4 which is typically family
        mapping_smg = dict(zip(smg_data.iloc[:, 0], smg_data.iloc[:, 4]))
else:
    # No separator found, assume first 9 columns are SMG
    smg_data = tax_multi.iloc[:, :9]
    if len(smg_data.columns) > 8:
        mapping_smg = dict(zip(smg_data.iloc[:, 0], smg_data.iloc[:, 8]))
    else:
        mapping_smg = dict(zip(smg_data.iloc[:, 0], smg_data.iloc[:, 4]))

print(f"Loaded {len(mapping_smg)} SMG taxonomy mappings")

# Update SMG biomarkers file
print("\nUpdating SMG_biomarkers_by_category_taxa_with_family.tsv...")
df_smg = pd.read_csv('SMG_biomarkers_by_category_taxa_with_family.tsv', sep='\t')

updates_smg = 0
for i in range(2, len(df_smg.columns), 3):  # FAMILY columns
    col_name = df_smg.columns[i]
    biomarker_col = df_smg.columns[i-1]

    if 'FAMILY' in col_name or 'Family' in col_name:
        for idx, row in df_smg.iterrows():
            biomarker = row[biomarker_col]
            if pd.notna(biomarker) and biomarker in mapping_smg:
                old_family = row[col_name]
                new_family = mapping_smg[biomarker]
                if old_family != new_family:
                    df_smg.at[idx, col_name] = new_family
                    updates_smg += 1

print(f"Updated {updates_smg} family entries in SMG file")
df_smg.to_csv('SMG_biomarkers_by_category_taxa_with_family.tsv', sep='\t', index=False)
print("Saved updated SMG_biomarkers_by_category_taxa_with_family.tsv")

print("\n=== Summary ===")
print(f"16S: Updated {updates_16s} family entries")
print(f"SMG: Updated {updates_smg} family entries")
