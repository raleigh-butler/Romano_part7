#!/usr/bin/env python3
import pandas as pd

def extract_biomarker_categories(file_path):
    """Extract Healthy-dominant and PD-dominant biomarkers from file"""

    print(f"\nProcessing {file_path}...")
    df = pd.read_csv(file_path, sep='\t')

    biomarker_data = {}

    # Iterate through columns in groups of 3 (COUNT, Biomarker, FAMILY)
    for i in range(0, len(df.columns), 3):
        if i + 1 >= len(df.columns):
            break

        count_col = df.columns[i]
        biomarker_col = df.columns[i + 1]

        # Determine category type from column name
        category_name = biomarker_col

        if 'Healthy' in category_name:
            category_type = 'Healthy'
        elif 'PD' in category_name:
            category_type = 'PD'
        elif 'Mixed' in category_name:
            category_type = 'Mixed'
        else:
            continue

        # Skip Mixed categories
        if category_type == 'Mixed':
            continue

        # Process each row in this category
        for idx, row in df.iterrows():
            biomarker = row[biomarker_col]
            count = row[count_col]

            if pd.notna(biomarker) and pd.notna(count):
                if biomarker not in biomarker_data:
                    biomarker_data[biomarker] = {'Healthy': 0, 'PD': 0}
                biomarker_data[biomarker][category_type] += int(count)

    # Separate into Healthy-dominant and PD-dominant
    healthy_dominant = []
    pd_dominant = []
    equal = []

    for biomarker, counts in biomarker_data.items():
        if counts['Healthy'] > counts['PD']:
            healthy_dominant.append({
                'biomarker': biomarker,
                'healthy_count': counts['Healthy'],
                'pd_count': counts['PD']
            })
        elif counts['PD'] > counts['Healthy']:
            pd_dominant.append({
                'biomarker': biomarker,
                'healthy_count': counts['Healthy'],
                'pd_count': counts['PD']
            })
        else:
            equal.append({
                'biomarker': biomarker,
                'healthy_count': counts['Healthy'],
                'pd_count': counts['PD']
            })

    # Sort by total count (descending)
    healthy_dominant.sort(key=lambda x: x['healthy_count'] + x['pd_count'], reverse=True)
    pd_dominant.sort(key=lambda x: x['healthy_count'] + x['pd_count'], reverse=True)
    equal.sort(key=lambda x: x['healthy_count'] + x['pd_count'], reverse=True)

    print(f"  Healthy-dominant: {len(healthy_dominant)}")
    print(f"  PD-dominant: {len(pd_dominant)}")
    print(f"  Equal: {len(equal)}")

    return healthy_dominant, pd_dominant, equal

# Extract from 16S NO_WEIS
print("="*60)
print("16S NO_WEIS Data")
print("="*60)
s16_healthy, s16_pd, s16_equal = extract_biomarker_categories(
    '16S_biomarkers_by_category_taxa_with_family_NO_WEIS.tsv'
)

# Extract from SMG
print("\n" + "="*60)
print("SMG Data")
print("="*60)
smg_healthy, smg_pd, smg_equal = extract_biomarker_categories(
    'SMG_biomarkers_by_category_taxa_with_family.tsv'
)

# Create combined TSV
print("\n" + "="*60)
print("Creating combined TSV...")
print("="*60)

# Determine max length for each category
max_len = max(
    len(s16_healthy),
    len(s16_pd),
    len(smg_healthy),
    len(smg_pd)
)

# Build data structure
data = {
    '16S_Healthy_Biomarker': [],
    '16S_Healthy_Count': [],
    '16S_Healthy_PD_Count': [],
    '16S_PD_Biomarker': [],
    '16S_PD_Healthy_Count': [],
    '16S_PD_Count': [],
    'SMG_Healthy_Biomarker': [],
    'SMG_Healthy_Count': [],
    'SMG_Healthy_PD_Count': [],
    'SMG_PD_Biomarker': [],
    'SMG_PD_Healthy_Count': [],
    'SMG_PD_Count': []
}

for i in range(max_len):
    # 16S Healthy
    if i < len(s16_healthy):
        data['16S_Healthy_Biomarker'].append(s16_healthy[i]['biomarker'])
        data['16S_Healthy_Count'].append(s16_healthy[i]['healthy_count'])
        data['16S_Healthy_PD_Count'].append(s16_healthy[i]['pd_count'])
    else:
        data['16S_Healthy_Biomarker'].append('')
        data['16S_Healthy_Count'].append('')
        data['16S_Healthy_PD_Count'].append('')

    # 16S PD
    if i < len(s16_pd):
        data['16S_PD_Biomarker'].append(s16_pd[i]['biomarker'])
        data['16S_PD_Healthy_Count'].append(s16_pd[i]['healthy_count'])
        data['16S_PD_Count'].append(s16_pd[i]['pd_count'])
    else:
        data['16S_PD_Biomarker'].append('')
        data['16S_PD_Healthy_Count'].append('')
        data['16S_PD_Count'].append('')

    # SMG Healthy
    if i < len(smg_healthy):
        data['SMG_Healthy_Biomarker'].append(smg_healthy[i]['biomarker'])
        data['SMG_Healthy_Count'].append(smg_healthy[i]['healthy_count'])
        data['SMG_Healthy_PD_Count'].append(smg_healthy[i]['pd_count'])
    else:
        data['SMG_Healthy_Biomarker'].append('')
        data['SMG_Healthy_Count'].append('')
        data['SMG_Healthy_PD_Count'].append('')

    # SMG PD
    if i < len(smg_pd):
        data['SMG_PD_Biomarker'].append(smg_pd[i]['biomarker'])
        data['SMG_PD_Healthy_Count'].append(smg_pd[i]['healthy_count'])
        data['SMG_PD_Count'].append(smg_pd[i]['pd_count'])
    else:
        data['SMG_PD_Biomarker'].append('')
        data['SMG_PD_Healthy_Count'].append('')
        data['SMG_PD_Count'].append('')

# Create DataFrame
result_df = pd.DataFrame(data)

# Save to TSV
output_file = 'Healthy_vs_PD_Biomarker_Lists.tsv'
result_df.to_csv(output_file, sep='\t', index=False)

print(f"\nCreated {output_file}")
print(f"Total rows: {len(result_df)}")
print(f"\nColumns:")
print(f"  16S NO_WEIS Healthy-dominant: {len(s16_healthy)} biomarkers")
print(f"  16S NO_WEIS PD-dominant: {len(s16_pd)} biomarkers")
print(f"  SMG Healthy-dominant: {len(smg_healthy)} biomarkers")
print(f"  SMG PD-dominant: {len(smg_pd)} biomarkers")
