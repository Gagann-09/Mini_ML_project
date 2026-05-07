"""
program1_visualization.py — Data Visualization & Outlier Detection
====================================================================
PROGRAM 01: Histograms, Box Plots, IQR Outlier Detection
Adapted from CLAUDE.md Section 2 (Lines 62-116)

Uses RAW (unscaled) data for meaningful visualization.
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Headless backend — works on servers
import matplotlib.pyplot as plt
import os


def run_visualization(filepath='breastcancer.csv'):
    """
    Run complete data visualization and outlier detection pipeline.

    Produces:
      - histograms.png — Distribution of all numerical features
      - boxplots_group1/2/3.png — Box plots in groups of 10
      - Console output: IQR outlier counts + df.describe()
    """
    # ── Guard: file existence ──
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")

    # ── Load raw data (before scaling) for meaningful visualization ──
    df = pd.read_csv(filepath)
    df.drop(columns=['id', 'Unnamed: 32'], inplace=True, errors='ignore')
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

    num_df = df.select_dtypes(include='number')  # includes diagnosis as 0/1

    # ── 1. Histograms — distribution of all numerical features ──
    print("\n[Program 1] Generating histograms...")
    num_df.hist(bins=30, figsize=(18, 14), color='steelblue', edgecolor='black')
    plt.suptitle('Histograms of Breast Cancer Features', fontsize=16)
    plt.tight_layout()
    plt.savefig('histograms.png', dpi=150)
    plt.close()
    print("  ✅ Saved: histograms.png")

    # ── 2. Box Plots — 3 groups of 10 features for readability ──
    print("[Program 1] Generating box plots...")
    # Use only the 30 feature columns (exclude diagnosis for box plots)
    feature_cols = [c for c in num_df.columns if c != 'diagnosis']
    feature_groups = [feature_cols[i:i+10] for i in range(0, 30, 10)]

    for idx, group in enumerate(feature_groups):
        fig, axes = plt.subplots(2, 5, figsize=(18, 8))
        for ax, col in zip(axes.flatten(), group):
            num_df[col].plot(kind='box', ax=ax)
            ax.set_title(col, fontsize=9)
        plt.suptitle(f'Box Plots — Feature Group {idx+1}', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'boxplots_group{idx+1}.png', dpi=150)
        plt.close()
        print(f"  ✅ Saved: boxplots_group{idx+1}.png")

    # ── 3. IQR Outlier Detection ──
    print("\n[Program 1] Running IQR outlier detection...")
    Q1 = num_df.quantile(0.25)
    Q3 = num_df.quantile(0.75)
    IQR = Q3 - Q1
    outlier_mask = (num_df < (Q1 - 1.5 * IQR)) | (num_df > (Q3 + 1.5 * IQR))
    outliers_count = outlier_mask.sum()

    print("\n" + "=" * 60)
    print("OUTLIER DETECTION (IQR Method):")
    print("=" * 60)
    sorted_outliers = outliers_count.sort_values(ascending=False)
    print(sorted_outliers)

    # Comment on features with most outliers
    top_outlier_features = sorted_outliers.head(5)
    print(f"\n📊 Top 5 features with most outliers:")
    for feat, count in top_outlier_features.items():
        pct = count / len(num_df) * 100
        print(f"  • {feat}: {count} outliers ({pct:.1f}% of data)")

    print("\n" + "=" * 60)
    print("DATASET SUMMARY:")
    print("=" * 60)
    print(df.describe())
    print("=" * 60)

    print("\n✅ [Program 1] Complete — all visualizations saved.")
    return sorted_outliers


if __name__ == '__main__':
    run_visualization()
