#!/usr/bin/env python3
"""
NEW MULTI-ALGORITHM 16S Biomarker Combination Discovery
=======================================================

Multi-algorithm approach implemented:
1. Random Forest for feature importance
2. Gradient Boosting for gradient boosting performance
3. Neural Networks for pattern recognition
4. Ensemble methods for robust predictions
5. Multiple combination generation strategies

Focus: Generate 50+ combinations using diverse selection methods
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from itertools import combinations
import random
import time
import warnings
warnings.filterwarnings('ignore')

# Configuration
CONFIG = {
    'combinations_per_size': 6,  # Generate 6 different combinations per size
    'min_size': 3,
    'max_size': 15,
    'auc_threshold': 0.50,
    'cv_folds': 5,
    'random_state': 42
}

WS_TP_STUDIES = ['Tan', 'Zhang', 'Weis', 'Jo', 'Nishiwaki', 'Aho', 'Petrov', 'Qian']
RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

class NewMultiAlgorithmSelector:
    """New clean multi-algorithm biomarker selector"""

    def __init__(self, config=None):
        self.config = config or CONFIG
        self.scaler = StandardScaler()

    def generate_diverse_combinations(self, biomarker_names, feature_importance_scores):
        """Generate diverse combinations using multiple strategies"""
        print("Generating diverse biomarker combinations...")

        # Sort biomarkers by importance
        sorted_indices = np.argsort(feature_importance_scores)[::-1]
        all_combinations = []

        for size in range(self.config['min_size'], min(self.config['max_size'] + 1, len(biomarker_names))):
            size_combinations = []

            # Strategy 1: Top consecutive biomarkers
            top_combo = [biomarker_names[i] for i in sorted_indices[:size]]
            size_combinations.append(('top_consecutive', top_combo))

            # Strategy 2: Every 2nd from top biomarkers
            if len(sorted_indices) >= size * 2:
                every_2nd = [biomarker_names[i] for i in sorted_indices[::2][:size]]
                size_combinations.append(('every_2nd', every_2nd))

            # Strategy 3: Mix of top and middle-ranked
            if len(sorted_indices) >= size + 10:
                top_half = size // 2
                bottom_half = size - top_half
                mixed_indices = list(sorted_indices[:top_half]) + list(sorted_indices[10:10+bottom_half])
                mixed_combo = [biomarker_names[i] for i in mixed_indices]
                size_combinations.append(('mixed_ranks', mixed_combo))

            # Strategy 4: Random high-performing (3 versions)
            if len(sorted_indices) >= size + 5:
                for rand_idx in range(3):
                    random_indices = random.sample(list(sorted_indices[:min(30, len(sorted_indices))]), size)
                    random_combo = [biomarker_names[i] for i in random_indices]
                    size_combinations.append((f'random_{rand_idx+1}', random_combo))

            all_combinations.extend(size_combinations)

        print(f"Generated {len(all_combinations)} diverse combinations")
        return all_combinations

    def test_combination_with_algorithms(self, X, y, biomarker_names, combination_biomarkers):
        """Test a single combination with all algorithms"""
        # Get indices for this combination
        combo_indices = [biomarker_names.index(bio) for bio in combination_biomarkers if bio in biomarker_names]
        if len(combo_indices) != len(combination_biomarkers):
            return []  # Skip if not all biomarkers found

        X_subset = X[:, combo_indices]
        if X_subset.shape[1] == 0:
            return []

        cv = StratifiedKFold(n_splits=self.config['cv_folds'], shuffle=True, random_state=RANDOM_STATE)
        results = []

        # Algorithm 1: Random Forest
        try:
            rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
            rf_scores = cross_val_score(rf, X_subset, y, cv=cv, scoring='roc_auc')
            rf_mean = np.mean(rf_scores)

            if rf_mean > self.config['auc_threshold']:
                results.append({
                    'biomarkers': combination_biomarkers,
                    'auc': rf_mean,
                    'std': np.std(rf_scores),
                    'size': len(combination_biomarkers),
                    'method': 'RandomForest',
                    'algorithm': 'RF'
                })
        except Exception:
            pass

        # Algorithm 2: Gradient Boosting
        try:
            gb = GradientBoostingClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=RANDOM_STATE)
            gb_scores = cross_val_score(gb, X_subset, y, cv=cv, scoring='roc_auc')
            gb_mean = np.mean(gb_scores)

            if gb_mean > self.config['auc_threshold']:
                results.append({
                    'biomarkers': combination_biomarkers,
                    'auc': gb_mean,
                    'std': np.std(gb_scores),
                    'size': len(combination_biomarkers),
                    'method': 'GradientBoosting',
                    'algorithm': 'GB'
                })
        except Exception:
            pass

        # Algorithm 3: Neural Network
        try:
            nn = MLPClassifier(hidden_layer_sizes=(50, 25), max_iter=500, alpha=0.01,
                              random_state=RANDOM_STATE, early_stopping=True)
            nn_scores = cross_val_score(nn, X_subset, y, cv=cv, scoring='roc_auc')
            nn_mean = np.mean(nn_scores)

            if nn_mean > self.config['auc_threshold']:
                results.append({
                    'biomarkers': combination_biomarkers,
                    'auc': nn_mean,
                    'std': np.std(nn_scores),
                    'size': len(combination_biomarkers),
                    'method': 'NeuralNetwork',
                    'algorithm': 'NN'
                })
        except Exception:
            pass

        # Algorithm 4: Ensemble
        try:
            rf_ens = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
            gb_ens = GradientBoostingClassifier(n_estimators=50, random_state=RANDOM_STATE)
            et_ens = ExtraTreesClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)

            ensemble = VotingClassifier(
                estimators=[('rf', rf_ens), ('gb', gb_ens), ('et', et_ens)],
                voting='soft'
            )
            ens_scores = cross_val_score(ensemble, X_subset, y, cv=cv, scoring='roc_auc')
            ens_mean = np.mean(ens_scores)

            if ens_mean > self.config['auc_threshold']:
                results.append({
                    'biomarkers': combination_biomarkers,
                    'auc': ens_mean,
                    'std': np.std(ens_scores),
                    'size': len(combination_biomarkers),
                    'method': 'Ensemble',
                    'algorithm': 'ENS'
                })
        except Exception:
            pass

        return results

    def find_optimal_combinations(self, X, y, biomarker_names):
        """Main function to find optimal combinations"""
        print("=== NEW MULTI-ALGORITHM 16S ANALYSIS ===")
        print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} biomarkers")

        start_time = time.time()

        # Get feature importance using Random Forest
        print("Computing feature importance...")
        rf_base = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
        rf_base.fit(X, y)
        feature_importance = rf_base.feature_importances_

        # Generate diverse combinations
        combinations_to_test = self.generate_diverse_combinations(biomarker_names, feature_importance)

        # Test each combination with all algorithms
        print("Testing combinations with multiple algorithms...")
        all_results = []

        for strategy, combo_biomarkers in combinations_to_test:
            combo_results = self.test_combination_with_algorithms(X, y, biomarker_names, combo_biomarkers)
            all_results.extend(combo_results)

        # Sort by AUC
        all_results = sorted(all_results, key=lambda x: x['auc'], reverse=True)

        elapsed_time = time.time() - start_time
        print(f"Analysis completed in {elapsed_time:.1f}s")
        print(f"Found {len(all_results)} successful combinations")

        # Summary by algorithm
        by_algorithm = {}
        for result in all_results:
            alg = result['algorithm']
            if alg not in by_algorithm:
                by_algorithm[alg] = []
            by_algorithm[alg].append(result)

        for alg, results in by_algorithm.items():
            best_auc = max(r['auc'] for r in results) if results else 0
            print(f"{alg}: {len(results)} combinations, best AUC: {best_auc:.4f}")

        return all_results

def load_16s_data():
    """Load merged 16s data"""
    print("Loading 16S biomarker data...")
    start_time = time.time()

    # Load and merge both part1 and part2 metadata
    part1 = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_part7/romano_2025_16s_comprehensive_part1_top_performers.tsv', sep='\t')
    part2 = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_part7/romano_2025_16s_comprehensive_part2_top_performers.tsv', sep='\t')

    # Merge on Sample_ID, keeping all biomarkers from both files
    metadata = pd.merge(part1, part2, on=['Sample_ID', 'Study_2', 'PD_flag'], how='inner')
    ws_tp_metadata = metadata[metadata['Study_2'].isin(WS_TP_STUDIES)].copy()

    print(f"Part1 biomarkers: {len(part1.columns)}, Part2 biomarkers: {len(part2.columns)}")
    print(f"Merged dataset: {len(metadata.columns)} total columns, {len(metadata)} samples")
    print(f"WS_TP metadata: {len(ws_tp_metadata)} samples")

    # Get biomarker columns (exclude metadata)
    metadata_cols = ['Sample_ID', 'Study_2', 'PD_flag']
    biomarker_cols = [col for col in ws_tp_metadata.columns if col not in metadata_cols]
    biomarker_names = biomarker_cols
    print(f"Found {len(biomarker_names)} biomarkers")

    # Convert to numeric and extract data
    biomarker_data = ws_tp_metadata[biomarker_cols].apply(pd.to_numeric, errors='coerce').fillna(0)

    # Quality filtering
    filtered_biomarkers = []
    filtered_names = []

    for col in biomarker_cols:
        abundances = biomarker_data[col].values
        if (np.var(abundances) > 1e-6 and
            np.mean(abundances) > 1e-5 and
            not np.all(abundances == 0)):
            filtered_biomarkers.append(abundances)
            filtered_names.append(col)

    print(f"After quality filtering: {len(filtered_names)} biomarkers retained")

    # Convert to arrays
    X = np.array(filtered_biomarkers).T  # Transpose: rows=samples, cols=biomarkers
    y = ws_tp_metadata['PD_flag'].astype(int).values

    elapsed_time = time.time() - start_time
    print(f"Data loading completed in {elapsed_time:.1f}s")
    print(f"Final dataset: {X.shape[0]} samples, {X.shape[1]} biomarkers")

    return X, y, filtered_names

def main():
    """Main execution function"""
    print("=== NEW MULTI-ALGORITHM 16S BIOMARKER ANALYSIS ===\n")
    print(f"Configuration: {CONFIG}")
    print("Expected runtime: 2-5 minutes\n")

    # Load data
    X, y, biomarker_names = load_16s_data()

    # Initialize selector
    selector = NewMultiAlgorithmSelector(CONFIG)

    # Find optimal combinations
    optimal_combinations = selector.find_optimal_combinations(X, y, biomarker_names)

    # Save results
    if optimal_combinations:
        results_df = pd.DataFrame(optimal_combinations)
        results_df['biomarker_list'] = results_df['biomarkers'].apply(lambda x: ';'.join(x))
        results_df['rank'] = range(1, len(results_df) + 1)

        output_file = '/Users/raleigh/Desktop/FIG/Romano_part7/new_16s_multi_algorithm_results.tsv'
        output_cols = ['rank', 'biomarker_list', 'size', 'method', 'auc']
        results_df[output_cols].to_csv(output_file, sep='\t', index=False)

        print(f"\n=== RESULTS ===")
        print(f"Results saved to: {output_file}")
        print(f"\nTop 40 combinations:")
        for i, combo in enumerate(optimal_combinations[:40]):
            biomarker_preview = ', '.join(combo['biomarkers'][:3])
            if len(combo['biomarkers']) > 3:
                biomarker_preview += '...'
            print(f"{i+1:2d}. Score={combo['auc']:.4f} Size={combo['size']:2d} ({combo['method']}): {biomarker_preview}")
    else:
        print("No successful combinations found!")

if __name__ == "__main__":
    main()