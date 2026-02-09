#!/usr/bin/env python3
"""
Add Direction Column to Biomarker Results
=========================================

This script adds a 'direction' column to existing biomarker combination results,
indicating whether each biomarker is elevated ('Up') or reduced ('Down') in
PD patients compared to healthy controls.

For each biomarker combination, it calculates the mean fold change and determines
the predominant direction of the biomarkers in that combination.
"""

import pandas as pd
import numpy as np
from scipy import stats

def calculate_biomarker_directions(data_file, results_file, output_file, data_type="SMG"):
    """
    Calculate biomarker directions and add to results

    Args:
        data_file: Path to the raw data file (SMG or 16S)
        results_file: Path to the multi-algorithm results file
        output_file: Path for the enhanced output file
        data_type: "SMG" or "16S" for labeling
    """

    print(f"=== ADDING DIRECTION ANALYSIS FOR {data_type} BIOMARKERS ===\n")

    # Load the data
    print(f"1. Loading {data_type} data...")
    if data_type == "SMG":
        data = pd.read_csv(data_file, sep='\t')
    else:  # 16S data requires merging
        part1 = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_part7/romano_2025_16s_comprehensive_part1_top_performers.tsv', sep='\t')
        part2 = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_part7/romano_2025_16s_comprehensive_part2_top_performers.tsv', sep='\t')
        data = pd.merge(part1, part2, on=['Sample_ID', 'Study_2', 'PD_flag'], how='inner')

    print(f"   Loaded {len(data)} samples, {len(data.columns)} columns")

    # Filter for the same studies used in analysis
    WS_TP_STUDIES = ['Tan', 'Zhang', 'Weis', 'Jo', 'Nishiwaki', 'Aho', 'Petrov', 'Qian']

    # Check which study column exists
    study_col = 'Study_2' if 'Study_2' in data.columns else 'Study'
    print(f"   Using study column: {study_col}")

    filtered_data = data[data[study_col].isin(WS_TP_STUDIES)].copy()
    print(f"   Filtered to {len(filtered_data)} samples from WS_TP studies")

    # Separate PD and healthy control samples
    pd_samples = filtered_data[filtered_data['PD_flag'] == 1]
    hc_samples = filtered_data[filtered_data['PD_flag'] == 0]

    print(f"   PD samples: {len(pd_samples)}")
    print(f"   Healthy control samples: {len(hc_samples)}")

    # Get biomarker columns (exclude metadata)
    metadata_cols = ['Sample_ID', study_col, 'PD_flag']
    biomarker_cols = [col for col in filtered_data.columns if col not in metadata_cols]
    print(f"   Biomarker columns: {len(biomarker_cols)}")

    # Calculate mean levels for each biomarker
    print("2. Calculating biomarker directions...")
    biomarker_directions = {}
    biomarker_fold_changes = {}

    for biomarker in biomarker_cols:
        # Get numeric data, filling NaN with 0
        pd_values = pd.to_numeric(pd_samples[biomarker], errors='coerce').fillna(0)
        hc_values = pd.to_numeric(hc_samples[biomarker], errors='coerce').fillna(0)

        # Calculate means
        pd_mean = np.mean(pd_values)
        hc_mean = np.mean(hc_values)

        # Calculate fold change (with small pseudocount to avoid division by zero)
        fold_change = (pd_mean + 1e-10) / (hc_mean + 1e-10)

        # Determine direction
        if fold_change > 1.0:
            direction = "Up"
        else:
            direction = "Down"

        biomarker_directions[biomarker] = direction
        biomarker_fold_changes[biomarker] = fold_change

    print(f"   Calculated directions for {len(biomarker_directions)} biomarkers")

    # Load results file
    print("3. Loading biomarker combination results...")
    results = pd.read_csv(results_file, sep='\t')
    print(f"   Loaded {len(results)} biomarker combinations")

    # Add direction information
    print("4. Adding direction information to combinations...")
    enhanced_results = results.copy()

    # Initialize new columns
    enhanced_results['direction_summary'] = ''
    enhanced_results['up_count'] = 0
    enhanced_results['down_count'] = 0
    enhanced_results['predominant_direction'] = ''
    enhanced_results['avg_fold_change'] = 0.0

    for idx, row in enhanced_results.iterrows():
        biomarkers = row['biomarker_list'].split(';')

        # Count directions
        up_count = 0
        down_count = 0
        fold_changes = []

        for biomarker in biomarkers:
            biomarker = biomarker.strip()
            if biomarker in biomarker_directions:
                if biomarker_directions[biomarker] == "Up":
                    up_count += 1
                else:
                    down_count += 1
                fold_changes.append(biomarker_fold_changes[biomarker])

        # Calculate summary metrics
        total_biomarkers = len(biomarkers)
        avg_fold_change = np.mean(fold_changes) if fold_changes else 1.0

        # Determine predominant direction
        if up_count > down_count:
            predominant = "Up"
        elif down_count > up_count:
            predominant = "Down"
        else:
            predominant = "Mixed"

        # Create direction summary
        direction_summary = f"{up_count}↑/{down_count}↓"

        # Update the row
        enhanced_results.at[idx, 'direction_summary'] = direction_summary
        enhanced_results.at[idx, 'up_count'] = up_count
        enhanced_results.at[idx, 'down_count'] = down_count
        enhanced_results.at[idx, 'predominant_direction'] = predominant
        enhanced_results.at[idx, 'avg_fold_change'] = round(avg_fold_change, 3)

    # Reorder columns for better readability
    output_cols = ['rank', 'biomarker_list', 'size', 'method', 'auc',
                   'predominant_direction', 'direction_summary', 'up_count', 'down_count', 'avg_fold_change']

    # Only include columns that exist
    available_cols = [col for col in output_cols if col in enhanced_results.columns]
    enhanced_results = enhanced_results[available_cols]

    # Save enhanced results
    enhanced_results.to_csv(output_file, sep='\t', index=False)

    print(f"5. Enhanced results saved to: {output_file}")
    print(f"   Added direction information for {len(enhanced_results)} combinations")

    # Print summary statistics
    print(f"\n=== DIRECTION SUMMARY ===")
    direction_counts = enhanced_results['predominant_direction'].value_counts()
    for direction, count in direction_counts.items():
        print(f"   {direction}: {count} combinations ({count/len(enhanced_results)*100:.1f}%)")

    return enhanced_results

def main():
    """Process both SMG and 16S results"""

    # Process SMG results
    print("Processing SMG biomarker results...\n")
    smg_enhanced = calculate_biomarker_directions(
        data_file='/Users/raleigh/Desktop/FIG/Romano_part7/romano_2025_smg_extracted_16s_with_study_top_performers.tsv',
        results_file='/Users/raleigh/Desktop/FIG/Romano_part7/new_smg_multi_algorithm_results.tsv',
        output_file='/Users/raleigh/Desktop/FIG/Romano_part7/smg_multi_algorithm_results_with_direction.tsv',
        data_type="SMG"
    )

    print("\n" + "="*80 + "\n")

    # Process 16S results
    print("Processing 16S biomarker results...\n")
    s16s_enhanced = calculate_biomarker_directions(
        data_file=None,  # Will use part1/part2 merging
        results_file='/Users/raleigh/Desktop/FIG/Romano_part7/new_16s_multi_algorithm_results.tsv',
        output_file='/Users/raleigh/Desktop/FIG/Romano_part7/16s_multi_algorithm_results_with_direction.tsv',
        data_type="16S"
    )

    print(f"\n=== PROCESSING COMPLETE ===")
    print("Enhanced results files created:")
    print("- smg_multi_algorithm_results_with_direction.tsv")
    print("- 16s_multi_algorithm_results_with_direction.tsv")
    print("\nNew columns added:")
    print("- predominant_direction: Overall direction (Up/Down/Mixed)")
    print("- direction_summary: Count format (e.g., '8↑/2↓')")
    print("- up_count: Number of biomarkers elevated in PD")
    print("- down_count: Number of biomarkers reduced in PD")
    print("- avg_fold_change: Average fold change across biomarkers")

if __name__ == "__main__":
    main()