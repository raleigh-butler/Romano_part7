#!/usr/bin/env python3
"""
Biomarker Frequency Analysis
===========================

Analyzes the frequency of biomarkers appearing in optimal combinations
from the multi-algorithm analysis results.

Creates spreadsheets showing:
- Biomarker name
- Number of times it appears in optimal combinations
- Percentage of total combinations

Results sorted by frequency (highest first).
"""

import pandas as pd
from collections import Counter
import sys

def analyze_biomarker_frequency(input_file, output_file):
    """
    Analyze biomarker frequency from multi-algorithm results

    Args:
        input_file: Path to TSV file with biomarker combinations
        output_file: Path for output frequency analysis TSV
    """
    print(f"Analyzing biomarker frequency from: {input_file}")

    # Read the results file
    try:
        df = pd.read_csv(input_file, sep='\t')
        print(f"Loaded {len(df)} combinations")
    except Exception as e:
        print(f"Error reading {input_file}: {e}")
        return

    # Extract all biomarkers from biomarker_list column
    all_biomarkers = []

    for biomarker_list in df['biomarker_list']:
        # Split by semicolon and add to master list
        biomarkers = [bio.strip() for bio in biomarker_list.split(';')]
        all_biomarkers.extend(biomarkers)

    print(f"Total biomarker instances: {len(all_biomarkers)}")

    # Count frequency of each biomarker
    biomarker_counts = Counter(all_biomarkers)
    total_combinations = len(df)

    # Create results dataframe
    results = []
    for biomarker, count in biomarker_counts.items():
        percentage = (count / total_combinations) * 100
        results.append({
            'biomarker': biomarker,
            'frequency': count,
            'percentage': round(percentage, 2)
        })

    # Sort by frequency (descending)
    results = sorted(results, key=lambda x: x['frequency'], reverse=True)
    results_df = pd.DataFrame(results)

    # Save results
    results_df.to_csv(output_file, sep='\t', index=False)

    print(f"Frequency analysis saved to: {output_file}")
    print(f"Found {len(results)} unique biomarkers")

    # Display top 20 most frequent biomarkers
    print(f"\nTop 20 most frequent biomarkers:")
    print("=" * 60)
    for i, result in enumerate(results[:20]):
        print(f"{i+1:2d}. {result['biomarker']:<40} {result['frequency']:3d} ({result['percentage']:5.1f}%)")

    return results_df

def main():
    """Main function to analyze both SMG and 16s results"""
    print("=== BIOMARKER FREQUENCY ANALYSIS ===\n")

    # Analyze SMG results
    print("1. Analyzing SMG biomarker frequencies...")
    smg_results = analyze_biomarker_frequency(
        '/Users/raleigh/Desktop/FIG/Romano_part7/new_smg_multi_algorithm_results.tsv',
        '/Users/raleigh/Desktop/FIG/Romano_part7/smg_biomarker_frequency_analysis.tsv'
    )

    print("\n" + "="*80 + "\n")

    # Analyze 16s results
    print("2. Analyzing 16s biomarker frequencies...")
    s16s_results = analyze_biomarker_frequency(
        '/Users/raleigh/Desktop/FIG/Romano_part7/new_16s_multi_algorithm_results.tsv',
        '/Users/raleigh/Desktop/FIG/Romano_part7/16s_biomarker_frequency_analysis.tsv'
    )

    print("\n=== ANALYSIS COMPLETE ===")
    print("Output files created:")
    print("- smg_biomarker_frequency_analysis.tsv")
    print("- 16s_biomarker_frequency_analysis.tsv")

if __name__ == "__main__":
    main()