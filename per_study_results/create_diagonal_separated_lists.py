#!/usr/bin/env python3
import pandas as pd

def load_impact_and_metadata(impact_file, enhanced_file):
    """Load impact scores and enhanced metadata"""
    print(f"Loading impact scores and metadata...")

    # Load basic impact scores (all biomarkers)
    impact_df = pd.read_csv(impact_file, sep='\t')
    impact_dict = {}
    for idx, row in impact_df.iterrows():
        biomarker = row['Biomarker'].replace('g__', '')
        impact_dict[biomarker] = {
            'impact_score': row['Impact_Score'],
            'direction': row['Direction'],
            'n_studies': row['N_Studies'],
            'weighted_consistency': row['Weighted_Consistency']
        }

    # Load enhanced scores (has effect size data)
    enhanced_df = pd.read_csv(enhanced_file, sep='\t')
    for idx, row in enhanced_df.iterrows():
        biomarker = row['Biomarker'].replace('g__', '')
        if biomarker in impact_dict:
            impact_dict[biomarker]['effect_size'] = row['Mean_Effect_Size']
        else:
            # Add if not in basic impact scores
            impact_dict[biomarker] = {
                'impact_score': row['Impact_Score'],
                'direction': row['Direction_Symbol'],
                'n_studies': row['N_Studies'],
                'weighted_consistency': row['Weighted_Consistency'],
                'effect_size': row['Mean_Effect_Size']
            }

    print(f"Loaded metadata for {len(impact_dict)} biomarkers")
    return impact_dict

def create_scatterplot_data(file_path, impact_dict):
    """Extract biomarker data from category file"""

    print(f"\nProcessing {file_path}...")
    df = pd.read_csv(file_path, sep='\t')

    biomarker_data = {}

    # Iterate through columns in groups of 3 (COUNT, Biomarker, FAMILY)
    for i in range(0, len(df.columns), 3):
        if i + 2 >= len(df.columns):
            break

        count_col = df.columns[i]
        biomarker_col = df.columns[i + 1]

        # Determine category type
        if 'Healthy' in biomarker_col:
            category_type = 'Healthy'
        elif 'PD' in biomarker_col:
            category_type = 'PD'
        elif 'Mixed' in biomarker_col:
            category_type = 'Mixed'
        else:
            continue

        # Skip Mixed
        if category_type == 'Mixed':
            continue

        # Process each row
        for idx, row in df.iterrows():
            biomarker = row[biomarker_col]
            count = row[count_col]

            if pd.notna(biomarker) and pd.notna(count):
                if biomarker not in biomarker_data:
                    biomarker_data[biomarker] = {'Healthy': 0, 'PD': 0}
                biomarker_data[biomarker][category_type] += int(count)

    return biomarker_data

def create_separated_list(biomarker_data, metadata_dict, prefix):
    """Separate biomarkers by which side of diagonal they fall on"""

    print(f"\nCreating separated list for {prefix}...")

    healthy_dominant = []
    pd_dominant = []

    for biomarker, counts in biomarker_data.items():
        biomarker_clean = biomarker.replace('g__', '')

        # Get metadata
        metadata = metadata_dict.get(biomarker_clean, {})
        impact_score = metadata.get('impact_score', '')
        effect_size = metadata.get('effect_size', '')
        robustness = metadata.get('weighted_consistency', '')

        total_count = counts['Healthy'] + counts['PD']

        entry = {
            'Biomarker': biomarker,
            'Healthy_Count': counts['Healthy'],
            'PD_Count': counts['PD'],
            'Total_Count': total_count,
            'Impact_Score': impact_score,
            'Effect_Size': effect_size,
            'Robustness': robustness
        }

        # Separate by which side of diagonal
        # Above diagonal: Healthy > PD (Healthy-dominant)
        # Below diagonal: PD > Healthy (PD-dominant)
        if counts['Healthy'] > counts['PD']:
            healthy_dominant.append(entry)
        elif counts['PD'] > counts['Healthy']:
            pd_dominant.append(entry)
        # Skip if equal

    # Sort by total count
    healthy_dominant.sort(key=lambda x: x['Total_Count'], reverse=True)
    pd_dominant.sort(key=lambda x: x['Total_Count'], reverse=True)

    print(f"  Healthy-dominant: {len(healthy_dominant)}")
    print(f"  PD-dominant: {len(pd_dominant)}")

    return healthy_dominant, pd_dominant

def create_combined_tsv(healthy_list, pd_list, output_file):
    """Create TSV with both lists side by side"""

    max_len = max(len(healthy_list), len(pd_list))

    data = {
        'Healthy_Biomarker': [],
        'Healthy_Healthy_Count': [],
        'Healthy_PD_Count': [],
        'Healthy_Total_Count': [],
        'Healthy_Impact_Score': [],
        'Healthy_Effect_Size': [],
        'Healthy_Robustness': [],
        'PD_Biomarker': [],
        'PD_Healthy_Count': [],
        'PD_PD_Count': [],
        'PD_Total_Count': [],
        'PD_Impact_Score': [],
        'PD_Effect_Size': [],
        'PD_Robustness': []
    }

    for i in range(max_len):
        # Healthy-dominant entries
        if i < len(healthy_list):
            data['Healthy_Biomarker'].append(healthy_list[i]['Biomarker'])
            data['Healthy_Healthy_Count'].append(healthy_list[i]['Healthy_Count'])
            data['Healthy_PD_Count'].append(healthy_list[i]['PD_Count'])
            data['Healthy_Total_Count'].append(healthy_list[i]['Total_Count'])
            data['Healthy_Impact_Score'].append(healthy_list[i]['Impact_Score'])
            data['Healthy_Effect_Size'].append(healthy_list[i]['Effect_Size'])
            data['Healthy_Robustness'].append(healthy_list[i]['Robustness'])
        else:
            data['Healthy_Biomarker'].append('')
            data['Healthy_Healthy_Count'].append('')
            data['Healthy_PD_Count'].append('')
            data['Healthy_Total_Count'].append('')
            data['Healthy_Impact_Score'].append('')
            data['Healthy_Effect_Size'].append('')
            data['Healthy_Robustness'].append('')

        # PD-dominant entries
        if i < len(pd_list):
            data['PD_Biomarker'].append(pd_list[i]['Biomarker'])
            data['PD_Healthy_Count'].append(pd_list[i]['Healthy_Count'])
            data['PD_PD_Count'].append(pd_list[i]['PD_Count'])
            data['PD_Total_Count'].append(pd_list[i]['Total_Count'])
            data['PD_Impact_Score'].append(pd_list[i]['Impact_Score'])
            data['PD_Effect_Size'].append(pd_list[i]['Effect_Size'])
            data['PD_Robustness'].append(pd_list[i]['Robustness'])
        else:
            data['PD_Biomarker'].append('')
            data['PD_Healthy_Count'].append('')
            data['PD_PD_Count'].append('')
            data['PD_Total_Count'].append('')
            data['PD_Impact_Score'].append('')
            data['PD_Effect_Size'].append('')
            data['PD_Robustness'].append('')

    result_df = pd.DataFrame(data)
    result_df.to_csv(output_file, sep='\t', index=False)
    print(f"\nCreated {output_file}")
    print(f"Total rows: {len(result_df)}")

# Load metadata
metadata_dict = load_impact_and_metadata(
    '../../Romano_part2/biomarker_impact_scores.tsv',
    '../../Romano_part2/high_performer_enhanced_biomarker_scores.tsv'
)

# Process 16S NO_WEIS
print("\n" + "="*60)
print("Processing 16S NO_WEIS")
print("="*60)
biomarker_data_16s = create_scatterplot_data(
    '16S_biomarkers_by_category_taxa_with_family_NO_WEIS.tsv',
    metadata_dict
)
healthy_16s, pd_16s = create_separated_list(biomarker_data_16s, metadata_dict, '16S_NO_WEIS')

# Process SMG
print("\n" + "="*60)
print("Processing SMG")
print("="*60)
biomarker_data_smg = create_scatterplot_data(
    'SMG_biomarkers_by_category_taxa_with_family.tsv',
    metadata_dict
)
healthy_smg, pd_smg = create_separated_list(biomarker_data_smg, metadata_dict, 'SMG')

# Create combined TSVs
print("\n" + "="*60)
print("Creating output files")
print("="*60)
create_combined_tsv(healthy_16s, pd_16s, '16S_NO_WEIS_Diagonal_Separated_Biomarkers.tsv')
create_combined_tsv(healthy_smg, pd_smg, 'SMG_Diagonal_Separated_Biomarkers.tsv')

print("\n" + "="*60)
print("Complete!")
print("="*60)
print("\nCreated files:")
print("  - 16S_NO_WEIS_Diagonal_Separated_Biomarkers.tsv")
print("  - SMG_Diagonal_Separated_Biomarkers.tsv")
