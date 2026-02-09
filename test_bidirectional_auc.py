#!/usr/bin/env python3
"""
Quick Test for Bidirectional AUC Implementation
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict
import warnings
warnings.filterwarnings('ignore')

def calculate_bidirectional_auc(classifier, X, y, cv):
    """
    EXACT replica of main programs' bidirectional AUC function
    """
    try:
        # 1. Calculate standard AUC using the original working CV object
        auc_scores = cross_val_score(classifier, X, y, cv=cv, scoring='roc_auc')
        raw_auc = np.mean(auc_scores)

        # 2. Determine biomarker directionality
        pd_mask = (y == 1)
        healthy_mask = (y == 0)

        pd_mean = np.mean(X[pd_mask], axis=0)
        healthy_mean = np.mean(X[healthy_mask], axis=0)

        # Overall directionality across all features
        combination_mean_diff = np.mean(pd_mean - healthy_mean)

        # 3. Apply transformation
        if combination_mean_diff > 0:
            # PD-associated: keep positive
            bidirectional_auc = raw_auc
        else:
            # Healthy-associated: transform to negative range
            bidirectional_auc = -(raw_auc) if raw_auc >= 0.5 else -(1.0 - raw_auc)

        return bidirectional_auc, raw_auc, combination_mean_diff

    except Exception as e:
        print(f"Error calculating bidirectional AUC: {e}")
        import traceback
        traceback.print_exc()
        return 0.0, 0.0, 0.0

def calculate_pr_auc(classifier, X, y, cv_folds=5):
    """Calculate PR-AUC"""
    try:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        y_proba = cross_val_predict(classifier, X, y, cv=cv, method='predict_proba')
        pr_auc = average_precision_score(y, y_proba[:, 1])
        return pr_auc
    except Exception as e:
        print(f"PR-AUC Error: {e}")
        return 0.0

def create_test_data():
    """Create synthetic biomarker data for testing"""
    np.random.seed(42)
    n_samples = 200
    n_biomarkers = 10

    # Labels: 0=Healthy, 1=PD
    y = np.array([0] * 100 + [1] * 100)

    # Create mixed biomarker patterns
    X = np.random.randn(n_samples, n_biomarkers)

    # Make some biomarkers PD-associated (higher in PD)
    for i in [0, 1, 2]:
        X[y == 1, i] += np.random.normal(1.5, 0.5, 100)  # Boost PD values

    # Make some biomarkers healthy-associated (higher in healthy)
    for i in [3, 4]:
        X[y == 0, i] += np.random.normal(1.5, 0.5, 100)  # Boost healthy values

    # Some random biomarkers (no pattern)
    # Biomarkers 5-9 remain random

    return X, y

def test_combinations():
    """Test different biomarker combinations"""
    print("=== BIDIRECTIONAL AUC TEST ===\n")

    X, y = create_test_data()
    classifier = RandomForestClassifier(n_estimators=50, random_state=42)

    test_cases = [
        {"name": "PD-associated (0,1,2)", "indices": [0, 1, 2]},
        {"name": "Healthy-associated (3,4)", "indices": [3, 4]},
        {"name": "Mixed (0,3)", "indices": [0, 3]},
        {"name": "Random (5,6,7)", "indices": [5, 6, 7]},
    ]

    results = []

    for test_case in test_cases:
        print(f"Testing: {test_case['name']}")

        # Extract subset
        X_subset = X[:, test_case['indices']]

        # Calculate metrics using EXACT main program setup
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        bi_auc, raw_auc, mean_diff = calculate_bidirectional_auc(classifier, X_subset, y, cv)
        pr_auc = calculate_pr_auc(classifier, X_subset, y)

        result = {
            'combination': test_case['name'],
            'raw_auc': raw_auc,
            'bidirectional_auc': bi_auc,
            'pr_auc': pr_auc,
            'mean_diff': mean_diff,
            'direction': 'PD-associated' if mean_diff > 0 else 'Healthy-associated'
        }

        results.append(result)

        print(f"  Raw AUC: {raw_auc:.3f}")
        print(f"  Bidirectional AUC: {bi_auc:.3f}")
        print(f"  PR-AUC: {pr_auc:.3f}")
        print(f"  Mean Diff: {mean_diff:.3f} ({result['direction']})")
        print()

    # Create summary
    df = pd.DataFrame(results)
    print("=== SUMMARY ===")
    print(df.round(3))
    print()

    # Check ranges
    bi_values = df['bidirectional_auc'].values
    print(f"Bidirectional AUC Range: {bi_values.min():.3f} to {bi_values.max():.3f}")

    pos_values = bi_values[bi_values > 0]
    neg_values = bi_values[bi_values < 0]

    if len(pos_values) > 0:
        print(f"Positive values (PD-associated): {pos_values.min():.3f} to {pos_values.max():.3f}")
    if len(neg_values) > 0:
        print(f"Negative values (Healthy-associated): {neg_values.min():.3f} to {neg_values.max():.3f}")

    print("\n=== TEST COMPLETE ===")
    return df

if __name__ == "__main__":
    test_combinations()