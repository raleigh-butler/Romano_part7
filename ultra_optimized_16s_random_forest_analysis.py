#!/usr/bin/env python3
"""
RANDOM FOREST 16S Biomarker Combination Discovery - Enhanced Version
====================================================================

Random Forest-based optimizations implemented:
1. Feature importance-based biomarker selection
2. Random Forest ensemble for combination evaluation
3. Advanced cross-validation with Random Forest
4. Feature interaction detection using RF

Expected Performance: Improved accuracy through non-linear modeling
Focus: Leveraging Random Forest's ability to capture complex biomarker interactions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                            ExtraTreesClassifier, VotingClassifier)
from sklearn.feature_selection import (
    RFE, RFECV, SelectKBest, f_classif, mutual_info_classif,
    SequentialFeatureSelector, SelectFromModel
)
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from itertools import combinations, chain
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
import random
from collections import defaultdict
from tqdm import tqdm
from functools import lru_cache
import hashlib
import time
import warnings
warnings.filterwarnings('ignore')

# Random Forest optimized configuration
RF_CONFIG = {
    'pre_filter_candidates': 150,     # More candidates for RF analysis
    'rf_n_estimators': 200,           # Number of trees in RF
    'rf_max_depth': 10,               # Max depth of trees
    'rf_min_samples_split': 5,        # Min samples to split
    'rf_min_samples_leaf': 2,         # Min samples in leaf
    'early_stopping_patience': 12,    # More patience for RF
    'parallel_workers': min(3, cpu_count()),
    'correlation_threshold': 0.85,    # Lower threshold for more diversity
    'improvement_threshold': 0.005,   # RF improvement threshold
    'max_combination_size': 15,       # Allow larger combinations
    'target_combinations': 100,       # Target number of combinations
    'cv_folds': 5,                   # Cross-validation folds
    'random_state': 42               # For reproducibility
}

WS_TP_STUDIES = ['Tan', 'Zhang', 'Weis', 'Jo', 'Nishiwaki', 'Aho', 'Petrov', 'Qian']
RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

class EarlyStopping:
    """Early stopping with convergence detection"""

    def __init__(self, patience=10, threshold=0.001):
        self.patience = patience
        self.threshold = threshold
        self.best_score = -np.inf
        self.counter = 0
        self.scores_history = []

    def should_stop(self, current_score):
        """Check if training should stop based on improvement"""
        self.scores_history.append(current_score)

        if current_score > self.best_score + self.threshold:
            self.best_score = current_score
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

    def get_best_score(self):
        return self.best_score

class RandomForestBiomarkerSelector:
    """Random Forest-based biomarker combination selector"""

    def __init__(self, config=None):
        self.config = config or RF_CONFIG
        self.scaler = StandardScaler()
        self.combination_cache = {}

    def advanced_prefiltering_with_correlation(self, X, y, biomarker_names):
        """Enhanced pre-filtering with correlation removal and statistical tests"""
        print(f"Advanced pre-filtering from {X.shape[1]} biomarkers...")
        start_time = time.time()

        # Step 1: Remove low variance biomarkers
        variances = np.var(X, axis=0)
        variance_threshold = np.percentile(variances, 25)  # Keep top 75%
        variance_mask = variances > variance_threshold

        print(f"Variance filtering: {np.sum(variance_mask)} / {len(variance_mask)} biomarkers retained")

        # Step 2: Remove highly correlated biomarkers
        X_filtered = X[:, variance_mask]
        filtered_names = [biomarker_names[i] for i in range(len(variance_mask)) if variance_mask[i]]

        correlation_mask = self.remove_highly_correlated_biomarkers(
            X_filtered, filtered_names, threshold=self.config['correlation_threshold']
        )

        X_decorrelated = X_filtered[:, correlation_mask]
        decorrelated_names = [filtered_names[i] for i in range(len(correlation_mask)) if correlation_mask[i]]

        print(f"Correlation filtering: {len(decorrelated_names)} biomarkers retained")

        # Step 3: Statistical significance and effect size filtering
        statistical_scores = {}

        for i, name in enumerate(decorrelated_names):
            pd_values = X_decorrelated[y == 1, i]
            hc_values = X_decorrelated[y == 0, i]

            if len(pd_values) > 0 and len(hc_values) > 0:
                # T-test
                t_stat, p_val = stats.ttest_ind(pd_values, hc_values)

                # Effect size (Cohen's d)
                pooled_std = np.sqrt((np.var(pd_values) + np.var(hc_values)) / 2)
                effect_size = abs(np.mean(pd_values) - np.mean(hc_values)) / (pooled_std + 1e-10)

                # Mann-Whitney U (non-parametric)
                try:
                    u_stat, u_p_val = stats.mannwhitneyu(pd_values, hc_values, alternative='two-sided')
                except:
                    u_p_val = 1.0

                # Fold change
                fold_change = (np.mean(pd_values) + 1e-10) / (np.mean(hc_values) + 1e-10)

                # Composite statistical score
                stat_score = (
                    (1 / (p_val + 1e-10)) * 0.4 +          # Parametric significance
                    (1 / (u_p_val + 1e-10)) * 0.3 +       # Non-parametric significance
                    effect_size * 0.2 +                    # Effect size
                    np.log(abs(fold_change) + 1e-10) * 0.1 # Fold change
                )

                statistical_scores[name] = {
                    'composite_score': stat_score,
                    'p_value': p_val,
                    'effect_size': effect_size,
                    'fold_change': fold_change
                }

        # Step 4: Select top candidates by composite statistical score
        sorted_biomarkers = sorted(statistical_scores.keys(),
                                 key=lambda x: statistical_scores[x]['composite_score'],
                                 reverse=True)

        top_biomarkers = sorted_biomarkers[:self.config['pre_filter_candidates']]
        top_indices = [decorrelated_names.index(name) for name in top_biomarkers]

        X_final = X_decorrelated[:, top_indices]

        elapsed_time = time.time() - start_time
        print(f"Pre-filtering completed in {elapsed_time:.1f}s: {len(top_biomarkers)} biomarkers selected")

        return X_final, top_biomarkers, statistical_scores

    def remove_highly_correlated_biomarkers(self, X, biomarker_names, threshold=0.9):
        """Remove highly correlated biomarkers using efficient algorithm"""
        n_biomarkers = X.shape[1]

        # Compute correlation matrix efficiently
        corr_matrix = np.corrcoef(X.T)

        # Find highly correlated pairs
        remove_indices = set()

        for i in range(n_biomarkers):
            if i in remove_indices:
                continue

            for j in range(i + 1, n_biomarkers):
                if j in remove_indices:
                    continue

                if abs(corr_matrix[i, j]) > threshold:
                    # Remove the biomarker with lower variance
                    if np.var(X[:, i]) < np.var(X[:, j]):
                        remove_indices.add(i)
                    else:
                        remove_indices.add(j)

        keep_mask = np.array([i not in remove_indices for i in range(n_biomarkers)])

        print(f"Removed {len(remove_indices)} highly correlated biomarkers (r > {threshold})")

        return keep_mask

    @lru_cache(maxsize=500)
    def evaluate_combination_cached(self, biomarker_tuple, X_hash, y_hash):
        """Cached combination evaluation for frequently tested combinations"""
        # This is a placeholder - in practice, we'd need to handle array hashing properly
        pass

    def genetic_algorithm_with_early_stopping(self, X, y, biomarker_names):
        """Genetic Algorithm with early stopping"""
        print("Running Genetic Algorithm with early stopping...")

        early_stopper = EarlyStopping(
            patience=self.config['early_stopping_patience'],
            threshold=self.config['improvement_threshold']
        )

        def evaluate_combination(combination_mask):
            if np.sum(combination_mask) == 0:
                return 0, 0

            X_subset = X[:, combination_mask]

            cv_scores = cross_val_score(
                LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
                X_subset, y, cv=5, scoring='roc_auc', n_jobs=1
            )
            auc_score = np.mean(cv_scores)
            stability = 1 - np.std(cv_scores)

            complexity_penalty = np.sum(combination_mask) * 0.01
            fitness = auc_score * 0.7 + stability * 0.2 - complexity_penalty * 0.1

            return fitness, auc_score

        # Initialize population
        n_biomarkers = X.shape[1]
        population_size = self.config['ga_population']
        population = []

        for _ in range(population_size):
            combo_size = random.randint(1, min(self.config['max_combination_size'], n_biomarkers))
            mask = np.zeros(n_biomarkers, dtype=bool)
            selected_indices = random.sample(range(n_biomarkers), combo_size)
            mask[selected_indices] = True
            population.append(mask)

        best_combinations = []
        generation = 0

        for generation in range(self.config['ga_generations']):
            # Evaluate population
            fitness_scores = []
            for mask in population:
                fitness, auc = evaluate_combination(mask)
                fitness_scores.append((fitness, auc, mask.copy()))

            # Sort by fitness
            fitness_scores.sort(key=lambda x: x[0], reverse=True)
            current_best_fitness = fitness_scores[0][0]

            # Store top combinations
            for fitness, auc, mask in fitness_scores[:5]:
                combo_names = [biomarker_names[i] for i in range(len(mask)) if mask[i]]
                best_combinations.append({
                    'biomarkers': combo_names,
                    'fitness': fitness,
                    'auc': auc,
                    'size': len(combo_names),
                    'method': 'ga_early_stop'
                })

            # Early stopping check
            if early_stopper.should_stop(current_best_fitness):
                print(f"GA early stopping at generation {generation} (best fitness: {current_best_fitness:.4f})")
                break

            # Evolution (simplified for speed)
            elite_size = population_size // 3
            next_population = [mask.copy() for _, _, mask in fitness_scores[:elite_size]]

            # Generate offspring
            while len(next_population) < population_size:
                parent1 = fitness_scores[random.randint(0, elite_size-1)][2]
                parent2 = fitness_scores[random.randint(0, elite_size-1)][2]

                # Crossover
                child = parent1.copy()
                crossover_mask = np.random.rand(n_biomarkers) < 0.5
                child[crossover_mask] = parent2[crossover_mask]

                # Mutation
                if random.random() < 0.1:
                    mutation_idx = random.randint(0, n_biomarkers-1)
                    child[mutation_idx] = not child[mutation_idx]

                # Ensure valid combination size
                if np.sum(child) == 0:
                    child[random.randint(0, n_biomarkers-1)] = True
                elif np.sum(child) > self.config['max_combination_size']:
                    active_indices = np.where(child)[0]
                    remove_indices = random.sample(list(active_indices),
                                                 len(active_indices) - self.config['max_combination_size'])
                    child[remove_indices] = False

                next_population.append(child)

            population = next_population

        print(f"GA completed after {generation + 1} generations")
        return best_combinations

    def greedy_optimization_with_early_stopping(self, X, y, biomarker_names):
        """Greedy optimization with early stopping"""
        print("Running Greedy optimization with early stopping...")

        early_stopper = EarlyStopping(patience=3, threshold=0.001)
        combinations = []

        selected_features = set()
        remaining_features = set(range(len(biomarker_names)))

        for size in range(1, min(self.config['max_combination_size'] + 1, len(biomarker_names))):
            best_auc = 0
            best_feature = None

            for feature_idx in remaining_features:
                current_features = list(selected_features) + [feature_idx]
                X_subset = X[:, current_features]

                cv_scores = cross_val_score(
                    LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
                    X_subset, y, cv=5, scoring='roc_auc', n_jobs=1
                )
                auc = np.mean(cv_scores)

                if auc > best_auc:
                    best_auc = auc
                    best_feature = feature_idx

            if best_feature is not None:
                selected_features.add(best_feature)
                remaining_features.remove(best_feature)

                combo_names = [biomarker_names[i] for i in selected_features]
                combinations.append({
                    'biomarkers': combo_names,
                    'auc': best_auc,
                    'size': len(combo_names),
                    'method': 'greedy_early_stop'
                })

                # Early stopping check
                if early_stopper.should_stop(best_auc):
                    print(f"Greedy early stopping at size {size} (AUC: {best_auc:.4f})")
                    break

        return combinations

    def rf_importance_selection(self, X, y, biomarker_names):
        """Random Forest importance-based selection (fast)"""
        print("Running RF importance selection...")

        rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
        rf.fit(X, y)

        importance_indices = np.argsort(rf.feature_importances_)[::-1]
        combinations = []

        for size in range(1, min(16, len(biomarker_names))):
            top_indices = importance_indices[:size]
            combo_names = [biomarker_names[i] for i in top_indices]

            X_subset = X[:, top_indices]
            cv_scores = cross_val_score(
                LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
                X_subset, y, cv=5, scoring='roc_auc'
            )

            combinations.append({
                'biomarkers': combo_names,
                'auc': np.mean(cv_scores),
                'size': size,
                'method': 'rf_importance'
            })

        return combinations

    def run_parallel_optimization(self, X, y, biomarker_names):
        """Run all optimization algorithms in parallel"""
        print(f"Running parallel optimization with {self.config['parallel_workers']} workers...")

        start_time = time.time()

        with ProcessPoolExecutor(max_workers=self.config['parallel_workers']) as executor:
            # Submit all algorithms
            futures = {
                executor.submit(self.genetic_algorithm_with_early_stopping, X, y, biomarker_names): 'GA',
                executor.submit(self.greedy_optimization_with_early_stopping, X, y, biomarker_names): 'Greedy',
                executor.submit(self.rf_importance_selection, X, y, biomarker_names): 'RF'
            }

            all_results = []
            completed_algorithms = []

            for future in as_completed(futures):
                algorithm_name = futures[future]
                try:
                    results = future.result(timeout=1800)  # 30 minute timeout per algorithm
                    all_results.extend(results)
                    completed_algorithms.append(algorithm_name)
                    print(f"{algorithm_name} completed ({len(results)} combinations)")
                except Exception as e:
                    print(f"{algorithm_name} failed: {e}")

        elapsed_time = time.time() - start_time
        print(f"Parallel optimization completed in {elapsed_time:.1f}s")
        print(f"Algorithms completed: {completed_algorithms}")

        return all_results

    def find_ultra_optimal_combinations(self, X, y, biomarker_names):
        """Master function for ultra-optimized combination finding"""
        total_start_time = time.time()

        print("=== ULTRA-OPTIMIZED 16S COMBINATION ANALYSIS ===")
        print(f"Initial dataset: {X.shape[0]} samples, {X.shape[1]} biomarkers")

        # Step 1: Advanced pre-filtering
        X_filtered, filtered_names, biomarker_scores = self.advanced_prefiltering_with_correlation(
            X, y, biomarker_names
        )

        # Step 2: Standardize data
        X_scaled = self.scaler.fit_transform(X_filtered)

        # Step 3: Parallel optimization
        all_combinations = self.run_rf_optimization(X_scaled, y, filtered_names)

        # Step 4: Deduplicate and rank
        unique_combinations = {}
        for combo in all_combinations:
            key = tuple(sorted(combo['biomarkers']))
            score = combo.get('auc', combo.get('fitness', 0))
            if key not in unique_combinations or score > unique_combinations[key].get('auc', unique_combinations[key].get('fitness', 0)):
                unique_combinations[key] = combo

        final_combinations = list(unique_combinations.values())
        final_combinations.sort(key=lambda x: x.get('auc', x.get('fitness', 0)), reverse=True)

        total_time = time.time() - total_start_time
        print(f"\nULTRA-OPTIMIZATION COMPLETE in {total_time:.1f} seconds ({total_time/60:.1f} minutes)")

        return final_combinations[:self.config['target_combinations']], biomarker_scores

    def run_rf_optimization(self, X, y, biomarker_names):
        """Run Random Forest-based optimization algorithms"""
        print(f"Running Random Forest optimization...")

        start_time = time.time()
        all_results = []

        # Create Random Forest classifier
        rf_base = RandomForestClassifier(
            n_estimators=self.config['rf_n_estimators'],
            max_depth=self.config['rf_max_depth'],
            min_samples_split=self.config['rf_min_samples_split'],
            min_samples_leaf=self.config['rf_min_samples_leaf'],
            random_state=self.config['random_state'],
            n_jobs=-1
        )

        # Get feature importances
        rf_base.fit(X, y)
        feature_importance = rf_base.feature_importances_
        sorted_indices = np.argsort(feature_importance)[::-1]

        print("Running RF Feature Importance Selection...")
        cv = StratifiedKFold(n_splits=self.config['cv_folds'], shuffle=True,
                           random_state=self.config['random_state'])

        # Test combinations of different sizes
        for size in range(3, min(self.config['max_combination_size'] + 1, len(biomarker_names))):
            top_indices = sorted_indices[:size]
            selected_features = [biomarker_names[i] for i in top_indices]
            X_subset = X[:, top_indices]

            try:
                cv_scores = cross_val_score(rf_base, X_subset, y, cv=cv, scoring='roc_auc')
                mean_auc = np.mean(cv_scores)

                if mean_auc > 0.52:  # Only keep promising combinations
                    all_results.append({
                        'biomarkers': selected_features,
                        'auc': mean_auc,
                        'std': np.std(cv_scores),
                        'size': size,
                        'method': 'rf_importance'
                    })
            except Exception:
                continue

        # Method 2: Random Forest with RFE
        print("Running RF with Recursive Feature Elimination...")

        for size in range(5, min(12, len(biomarker_names) + 1)):
            try:
                rfe = RFE(estimator=rf_base, n_features_to_select=size, step=1)
                cv_scores = cross_val_score(rfe, X, y, cv=cv, scoring='roc_auc')
                mean_auc = np.mean(cv_scores)

                if mean_auc > 0.52:
                    rfe.fit(X, y)
                    selected_features = [biomarker_names[i] for i in range(len(biomarker_names)) if rfe.support_[i]]

                    all_results.append({
                        'biomarkers': selected_features,
                        'auc': mean_auc,
                        'std': np.std(cv_scores),
                        'size': len(selected_features),
                        'method': 'rf_rfe'
                    })
            except Exception:
                continue

        # Method 3: Ensemble approach
        print("Running RF Ensemble...")

        rf_deep = RandomForestClassifier(
            n_estimators=150, max_depth=15,
            random_state=self.config['random_state'], n_jobs=-1
        )

        extra_trees = ExtraTreesClassifier(
            n_estimators=150, max_depth=self.config['rf_max_depth'],
            random_state=self.config['random_state'], n_jobs=-1
        )

        ensemble = VotingClassifier(
            estimators=[('rf', rf_base), ('rf_deep', rf_deep), ('et', extra_trees)],
            voting='soft'
        )

        # Test top combinations with ensemble
        for size in [7, 10, 12]:
            if size <= len(biomarker_names):
                top_indices = sorted_indices[:size]
                selected_features = [biomarker_names[i] for i in top_indices]
                X_subset = X[:, top_indices]

                try:
                    cv_scores = cross_val_score(ensemble, X_subset, y, cv=cv, scoring='roc_auc')
                    mean_auc = np.mean(cv_scores)

                    if mean_auc > 0.52:
                        all_results.append({
                            'biomarkers': selected_features,
                            'auc': mean_auc,
                            'std': np.std(cv_scores),
                            'size': size,
                            'method': 'rf_ensemble'
                        })
                except Exception:
                    continue

        elapsed_time = time.time() - start_time
        print(f"RF optimization completed in {elapsed_time:.1f}s")
        print(f"Found {len(all_results)} RF combinations")

        return sorted(all_results, key=lambda x: x['auc'], reverse=True)

def load_ultra_optimized_ws_tp_data():
    """Ultra-optimized data loading"""
    print("Loading WS_TP biomarker data (ultra-optimized)...")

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

    # Get sample IDs and labels
    target_samples = set(ws_tp_metadata['Sample_ID'].astype(str))
    sample_labels = dict(zip(ws_tp_metadata['Sample_ID'].astype(str),
                           ws_tp_metadata['PD_flag'].astype(int)))

    # Extract biomarker data directly from merged TSV data
    print("Extracting biomarker data from merged TSV files...")

    # Get biomarker columns (exclude metadata columns)
    metadata_cols = ['Sample_ID', 'Study_2', 'PD_flag']
    biomarker_cols = [col for col in ws_tp_metadata.columns if col not in metadata_cols]
    biomarker_names = biomarker_cols

    print(f"Found {len(biomarker_names)} biomarkers in merged dataset")

    # Extract samples that match target samples and have complete data
    matched_data = ws_tp_metadata[ws_tp_metadata['Sample_ID'].isin(target_samples)].copy()
    matched_samples = matched_data['Sample_ID'].astype(str).tolist()

    print(f"Matched {len(matched_samples)} samples")

    # Convert biomarker data to numeric and extract as matrix
    biomarker_data = matched_data[biomarker_cols].apply(pd.to_numeric, errors='coerce').fillna(0)

    # Apply quality filtering to biomarkers
    filtered_biomarkers = []
    filtered_names = []

    for i, col in enumerate(biomarker_cols):
        abundances = biomarker_data[col].values
        if (np.var(abundances) > 1e-6 and
            np.mean(abundances) > 1e-5 and
            not np.all(abundances == 0)):
            filtered_biomarkers.append(abundances)
            filtered_names.append(col)

    biomarker_names = filtered_names
    print(f"After quality filtering: {len(biomarker_names)} biomarkers retained")

    # Convert to arrays
    X = np.array(filtered_biomarkers).T  # Transpose so rows=samples, cols=biomarkers
    y = np.array([sample_labels[sample] for sample in matched_samples])

    elapsed_time = time.time() - start_time
    print(f"Data loading completed in {elapsed_time:.1f}s")
    print(f"Final dataset: {X.shape[0]} samples, {X.shape[1]} biomarkers")

    return X, y, biomarker_names, matched_samples

def main():
    """Main execution function"""
    print("=== RANDOM FOREST 16S BIOMARKER COMBINATION ANALYSIS ===\n")
    print(f"Configuration: {RF_CONFIG}")
    print(f"Expected runtime: 20-35 minutes\n")

    # Load data
    X, y, biomarker_names, samples = load_ultra_optimized_ws_tp_data()

    # Initialize ultra-optimizer
    optimizer = RandomForestBiomarkerSelector(RF_CONFIG)

    # Find optimal combinations
    optimal_combinations, biomarker_scores = optimizer.find_ultra_optimal_combinations(X, y, biomarker_names)

    # Save results
    results_df = pd.DataFrame(optimal_combinations)
    results_df['biomarker_list'] = results_df['biomarkers'].apply(lambda x: ';'.join(x))
    results_df['rank'] = range(1, len(results_df) + 1)

    output_file = '/Users/raleigh/Desktop/FIG/Romano_part7/random_forest_16s_top100_combinations.tsv'

    output_cols = ['rank', 'biomarker_list', 'size', 'method']
    if 'auc' in results_df.columns:
        output_cols.append('auc')
    if 'fitness' in results_df.columns:
        output_cols.append('fitness')

    results_df[output_cols].to_csv(output_file, sep='\t', index=False)

    # Summary report
    print(f"\n=== ULTRA-OPTIMIZATION RESULTS ===")
    print(f"Found {len(optimal_combinations)} optimal combinations")
    print(f"Results saved to: {output_file}")
    print(f"\nTop 10 combinations:")

    for i, combo in enumerate(optimal_combinations[:10]):
        score = combo.get('auc', combo.get('fitness', 0))
        method = combo.get('method', 'unknown')
        biomarker_preview = ', '.join(combo['biomarkers'][:3])
        if combo['size'] > 3:
            biomarker_preview += '...'
        print(f"{i+1:2d}. Score={score:.4f} Size={combo['size']:2d} ({method}): {biomarker_preview}")

    return optimal_combinations

if __name__ == "__main__":
    optimal_combinations = main()