"""
preprocessing.py — Shared Preprocessing Module
================================================
Loads breastcancer.csv, cleans, encodes, splits, and scales.
This module is the SINGLE SOURCE OF TRUTH for data preparation.
All other modules import from here — zero duplication.

Traceable to: CLAUDE.md Section 1, Lines 40-53
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ──────────────────────────────────────────────
# The 30 feature names in EXACT column order
# NOTE: 'concave points_mean/se/worst' have a SPACE, not underscore
# Traceable to: CLAUDE.md Lines 28-36, Rule 5 (Line 602)
# ──────────────────────────────────────────────
FEATURE_NAMES = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'smoothness_mean', 'compactness_mean', 'concavity_mean',
    'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se',
    'concave points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
    'smoothness_worst', 'compactness_worst', 'concavity_worst',
    'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# Required columns that must exist in the CSV (target + all 30 features)
REQUIRED_COLS = ['diagnosis'] + FEATURE_NAMES


def load_and_preprocess(filepath='breastcancer.csv'):
    """
    Load and preprocess the breast cancer dataset.

    Implements 6 defensive guards:
      1. File existence check
      2. Required columns validation
      3. Encoding safety (only M/B allowed)
      4. Scaler fit ONLY on X_train
      5. Returns feature_names for inference consistency
      6. Shape assertions

    Parameters
    ----------
    filepath : str
        Path to breastcancer.csv

    Returns
    -------
    X_train_scaled : np.ndarray
        Scaled training features (n_train, 30)
    X_test_scaled : np.ndarray
        Scaled test features (n_test, 30)
    y_train : pd.Series
        Training labels (0=Benign, 1=Malignant)
    y_test : pd.Series
        Test labels
    scaler : StandardScaler
        Fitted scaler (fit on X_train ONLY)
    feature_names : list[str]
        Ordered list of 30 feature names
    """

    # ── Guard 1: File existence check ──
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at: {filepath}\n"
            f"Expected 'breastcancer.csv' in the current working directory."
        )

    # ── Load CSV ──
    df = pd.read_csv(filepath)

    # Drop 'id' column (identifier, not a feature) — CLAUDE.md Line 21
    if 'id' in df.columns:
        df.drop(columns=['id'], inplace=True)

    # Drop 'Unnamed: 32' column (entirely NaN from trailing comma) — CLAUDE.md Line 21
    if 'Unnamed: 32' in df.columns:
        df.drop(columns=['Unnamed: 32'], inplace=True)

    # ── Guard 2: Required columns validation ──
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in dataset: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # ── Guard 3: Encoding safety — handle unexpected label values ──
    unique_labels = set(df['diagnosis'].unique())
    if not unique_labels.issubset({'M', 'B'}):
        raise ValueError(
            f"Unexpected diagnosis values: {df['diagnosis'].unique()}\n"
            f"Expected only 'M' (Malignant) and 'B' (Benign)."
        )

    # Encode: M → 1 (Malignant/YES), B → 0 (Benign/NO) — CLAUDE.md Line 23
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

    # Separate features and target
    X = df[FEATURE_NAMES]  # Use explicit column order for consistency
    y = df['diagnosis']

    # Print dataset info
    print("=" * 60)
    print("DATASET INFO")
    print(f"Shape: ({len(df)}, {X.shape[1]}) | Target: diagnosis")
    benign_count = int((y == 0).sum())
    malignant_count = int((y == 1).sum())
    print(f"Classes: {{0: {benign_count} Benign, 1: {malignant_count} Malignant}}")
    print(f"Null values: {df.isnull().sum().sum()}")
    print("=" * 60)

    # Train/test split — CLAUDE.md Line 49: 80/20, random_state=42, stratify=y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Log class distribution to confirm stratification worked
    print(f"\nTrain set: {len(X_train)} samples "
          f"(B={int((y_train == 0).sum())}, M={int((y_train == 1).sum())})")
    print(f"Test set:  {len(X_test)} samples "
          f"(B={int((y_test == 0).sum())}, M={int((y_test == 1).sum())})")

    # ── Guard 4: Scaler fit ONLY on X_train ──
    # CRITICAL: NEVER call fit_transform on X_test — CLAUDE.md Rule 7 (Line 604)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit + transform on train
    X_test_scaled = scaler.transform(X_test)          # transform only on test

    # ── Guard 5: Feature names returned for inference consistency ──
    feature_names = FEATURE_NAMES.copy()

    # ── Guard 6: Shape assertions ──
    assert X_train_scaled.shape[1] == 30, (
        f"Expected 30 features, got {X_train_scaled.shape[1]}"
    )
    assert X_test_scaled.shape[1] == 30, (
        f"Expected 30 test features, got {X_test_scaled.shape[1]}"
    )
    assert len(y_train) + len(y_test) == len(df), (
        f"Data leak detected: train({len(y_train)}) + test({len(y_test)}) "
        f"!= total({len(df)})"
    )

    print(f"\n✅ Preprocessing complete. "
          f"X_train: {X_train_scaled.shape}, X_test: {X_test_scaled.shape}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


def get_training_statistics(X_train_scaled, feature_names):
    """
    Compute training set statistics for adversarial input protection.

    Parameters
    ----------
    X_train_scaled : np.ndarray
        Scaled training features
    feature_names : list[str]
        Feature names

    Returns
    -------
    training_means : np.ndarray
        Per-feature means of the scaled training data
    training_stds : np.ndarray
        Per-feature standard deviations of the scaled training data
    """
    training_means = np.mean(X_train_scaled, axis=0)
    training_stds = np.std(X_train_scaled, axis=0)
    return training_means, training_stds


# ── Self-test when run directly ──
if __name__ == '__main__':
    X_train, X_test, y_train, y_test, scaler, feat_names = load_and_preprocess()
    means, stds = get_training_statistics(X_train, feat_names)
    print(f"\nFeature names ({len(feat_names)}): {feat_names[:5]}... (showing first 5)")
    print(f"Training means shape: {means.shape}")
    print(f"Training stds shape:  {stds.shape}")
    print("\n✅ All preprocessing guards passed.")
