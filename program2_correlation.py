"""
program2_correlation.py — Correlation Matrix & Pair Plot
==========================================================
PROGRAM 02: Correlation heatmap, Top-10 features, Pair plot
Adapted from CLAUDE.md Section 2 (Lines 119-163)

Uses RAW (unscaled) data for meaningful correlation analysis.
"""

import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # Headless backend
import matplotlib.pyplot as plt
import os


def run_correlation_analysis(filepath='breastcancer.csv'):
    """
    Run complete correlation analysis pipeline.

    Produces:
      - correlation_heatmap.png — Full 31-feature heatmap
      - pairplot.png — Top 6 features vs diagnosis
      - Console output: Top 10 correlated features
    """
    # ── Guard: file existence ──
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")

    # ── Load cleaned data ──
    df = pd.read_csv(filepath)
    df.drop(columns=['id', 'Unnamed: 32'], inplace=True, errors='ignore')
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

    # ── 1. Correlation Heatmap (all features + diagnosis) ──
    print("\n[Program 2] Generating correlation heatmap...")
    plt.figure(figsize=(16, 14))
    corr_matrix = df.corr()
    sns.heatmap(
        corr_matrix, annot=False, cmap='coolwarm', fmt='.2f',
        linewidths=0.3, cbar_kws={'shrink': 0.8}
    )
    plt.title('Correlation Heatmap — Breast Cancer Features', fontsize=14)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=150)
    plt.close()
    print("  ✅ Saved: correlation_heatmap.png")

    # ── 2. Top 10 features most correlated with diagnosis ──
    top_corr = corr_matrix['diagnosis'].abs().sort_values(ascending=False)[1:11]
    print("\n" + "=" * 60)
    print("TOP 10 FEATURES CORRELATED WITH DIAGNOSIS:")
    print("=" * 60)
    for feat, corr_val in top_corr.items():
        direction = "+" if corr_matrix.loc['diagnosis', feat] > 0 else "-"
        print(f"  {direction} {feat}: {corr_val:.4f}")
    print("=" * 60)

    # ── 3. Pair Plot — Top 6 features + diagnosis ──
    print("\n[Program 2] Generating pair plot (top 6 features)...")
    top6_cols = top_corr.index[:6].tolist() + ['diagnosis']
    sample = df[top6_cols].sample(300, random_state=42)
    sns.pairplot(
        sample, hue='diagnosis', corner=True, diag_kind='kde',
        plot_kws={'alpha': 0.5},
        palette={0: 'steelblue', 1: 'tomato'}
    )
    plt.suptitle('Pair Plot — Top 6 Features vs Diagnosis', y=1.02, fontsize=13)
    plt.savefig('pairplot.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✅ Saved: pairplot.png")

    print("\n✅ [Program 2] Complete — all correlation plots saved.")
    return top_corr


if __name__ == '__main__':
    run_correlation_analysis()
