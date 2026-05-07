"""
train_models.py — Model Training, Comparison, and Selection
==============================================================
Trains 4 models (LR, RF, SVM, XGBoost), compares with metrics,
selects best by malignant recall, saves model_bundle.pkl.

CLAUDE.md Sections 3-5 (Lines 166-358)
HCAI Pillars: 1 (Transparency), 3 (Fairness), 5 (Reliability)
"""

import json
import os
import datetime
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score

from preprocessing import load_and_preprocess, get_training_statistics, FEATURE_NAMES


# ─────────────────────────────────────────────────────────
# Model Training Functions — CLAUDE.md Section 3
# ─────────────────────────────────────────────────────────

def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Train Logistic Regression — CLAUDE.md Lines 217-227."""
    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test), "Prediction shape mismatch"
    return model, y_pred


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest — CLAUDE.md Lines 233-246."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test), "Prediction shape mismatch"
    return model, y_pred


def train_svm(X_train, X_test, y_train, y_test):
    """Train SVM (RBF kernel) — CLAUDE.md Lines 252-266."""
    model = SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        class_weight='balanced',
        probability=True,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test), "Prediction shape mismatch"
    return model, y_pred


def train_xgboost(X_train, X_test, y_train, y_test, neg_count, pos_count):
    """Train XGBoost — CLAUDE.md Lines 272-287. scale_pos_weight=357/212."""
    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        scale_pos_weight=neg_count / pos_count,
        eval_metric='logloss',
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test), "Prediction shape mismatch"
    return model, y_pred


# ─────────────────────────────────────────────────────────
# Evaluation — CLAUDE.md Section 4 (Lines 291-333)
# ─────────────────────────────────────────────────────────

def evaluate_model(name, y_test, y_pred):
    """Compute metrics for a single model."""
    return {
        'Model': name,
        'Accuracy': round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred, average='weighted'), 4),
        'Recall': round(recall_score(y_test, y_pred, average='weighted'), 4),
        'F1-Score': round(f1_score(y_test, y_pred, average='weighted'), 4),
    }


def print_confusion_matrix(name, y_test, y_pred):
    """Print labeled confusion matrix — CLAUDE.md Lines 318-328."""
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix — {name}:")
    print(f"         Pred B   Pred M")
    print(f"Act B  [ {cm[0][0]:5d}   {cm[0][1]:5d} ]")
    print(f"Act M  [ {cm[1][0]:5d}   {cm[1][1]:5d} ]")
    print(f"  → True Negatives (B correct): {cm[0][0]}")
    print(f"  → False Positives (B as M):   {cm[0][1]}")
    print(f"  → False Negatives (M as B):   {cm[1][0]}  ⚠️  (missed cancer!)")
    print(f"  → True Positives (M correct): {cm[1][1]}")


# ─────────────────────────────────────────────────────────
# Main Training Pipeline
# ─────────────────────────────────────────────────────────

def main():
    """Run the complete training pipeline."""

    # ── Step 1: Preprocessing (shared module) ──
    X_train, X_test, y_train, y_test, scaler, feature_names = \
        load_and_preprocess('breastcancer.csv')

    training_means, training_stds = get_training_statistics(X_train, feature_names)

    # Print class distribution BEFORE training (HCAI Pillar 3 — Fairness)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    print(f"\nClass distribution in training set:")
    print(f"  Benign (0):    {neg_count}")
    print(f"  Malignant (1): {pos_count}")
    print(f"  scale_pos_weight = {neg_count}/{pos_count} = {neg_count/pos_count:.3f}")

    # ── Step 2: Train all 4 models ──
    models_config = [
        ('Logistic Regression', 'LogisticRegression',
         lambda: train_logistic_regression(X_train, X_test, y_train, y_test)),
        ('Random Forest', 'RandomForest',
         lambda: train_random_forest(X_train, X_test, y_train, y_test)),
        ('SVM (RBF)', 'SVM',
         lambda: train_svm(X_train, X_test, y_train, y_test)),
        ('XGBoost', 'XGBoost',
         lambda: train_xgboost(X_train, X_test, y_train, y_test,
                               neg_count, pos_count)),
    ]

    results = []
    trained_models = {}
    model_cv_scores = {}

    for name, model_type, train_fn in models_config:
        print(f"\nTraining {name}...", end='')
        try:
            model, y_pred = train_fn()
            print("  ✅")

            # Store model and predictions
            trained_models[name] = {
                'model': model,
                'y_pred': y_pred,
                'model_type': model_type
            }

            # Evaluate
            metrics = evaluate_model(name, y_test, y_pred)
            results.append(metrics)

            # Print confusion matrix
            print_confusion_matrix(name, y_test, y_pred)

            # ── HCAI Pillar 5 — Reliability: 5-fold CV ──
            cv_scores = cross_val_score(
                model, X_train, y_train, cv=5, scoring='f1_weighted'
            )
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            model_cv_scores[name] = {'mean': cv_mean, 'std': cv_std}
            print(f"  CV F1: {cv_mean:.4f} ± {cv_std:.4f}")
            if cv_std > 0.02:
                print(f"  ⚠️ High variance detected (std > 0.02) — model may be unstable")

        except Exception as e:
            print(f"  ❌ FAILED: {e}")
            continue

    if not results:
        raise RuntimeError("All models failed to train. Cannot proceed.")

    # ── Step 3: Comparison Table — CLAUDE.md Section 4 ──
    results_df = pd.DataFrame(results).sort_values('F1-Score', ascending=False)
    print("\n" + "=" * 60)
    print("MODEL COMPARISON TABLE")
    print("=" * 60)
    print(results_df.to_string(index=False))
    print("=" * 60)

    # ── Step 4: Best Model Selection — CLAUDE.md Section 5 ──
    # Priority: 1) Highest Recall(Malignant), 2) F1, 3) Accuracy
    best_name = None
    best_recall_m = -1.0

    for name, info in trained_models.items():
        recall_m = recall_score(y_test, info['y_pred'], pos_label=1)
        if recall_m > best_recall_m:
            best_recall_m = recall_m
            best_name = name
        elif recall_m == best_recall_m:
            # Tiebreak by F1
            f1_current = f1_score(y_test, info['y_pred'], average='weighted')
            f1_best = f1_score(y_test, trained_models[best_name]['y_pred'],
                               average='weighted')
            if f1_current > f1_best:
                best_name = name

    best_info = trained_models[best_name]
    best_model = best_info['model']
    best_model_type = best_info['model_type']
    best_y_pred = best_info['y_pred']

    # ── HCAI Pillar 3 — Fairness: Per-class metrics ──
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_name}")
    print(f"{'='*60}")
    print(f"Reason: Highest Recall for Malignant class → minimizes missed cancer.")
    print(f"\n--- Per-Class Performance (HCAI Pillar 3 — Fairness) ---")
    print(classification_report(
        y_test, best_y_pred,
        target_names=['Benign (0)', 'Malignant (1)']
    ))

    # Clinical threshold check
    recall_malignant = recall_score(y_test, best_y_pred, pos_label=1)
    if recall_malignant < 0.92:
        print(f"⚠️ WARNING: Malignant recall = {recall_malignant:.4f} < 0.92 "
              f"clinical threshold.")
        print("   Consider tuning threshold or using a different model.")
    else:
        print(f"✅ Malignant recall = {recall_malignant:.4f} meets clinical "
              f"threshold (≥ 0.92).")

    # ── Step 5: Save model bundle — single file prevents mismatch ──
    bundle = {
        'model': best_model,
        'scaler': scaler,
        'feature_names': feature_names,
        'model_name': best_name,
        'model_type': best_model_type,
        'training_means': training_means,
        'training_stds': training_stds,
    }
    joblib.dump(bundle, 'model_bundle.pkl')
    print(f"\n✅ model_bundle.pkl saved.")

    # ── Save integrity verification ──
    loaded_bundle = joblib.load('model_bundle.pkl')
    test_input = X_test[0].reshape(1, -1)
    _ = loaded_bundle['model'].predict(test_input)
    print("✅ Model save integrity verified.")

    # ── Save training stats for dashboard ──
    best_accuracy = accuracy_score(y_test, best_y_pred)
    best_cv = model_cv_scores.get(best_name, {'mean': 0, 'std': 0})
    recall_benign = recall_score(y_test, best_y_pred, pos_label=0)

    training_stats = {
        'model_name': best_name,
        'model_type': best_model_type,
        'accuracy': round(best_accuracy, 4),
        'recall_malignant': round(recall_malignant, 4),
        'recall_benign': round(recall_benign, 4),
        'f1_weighted': round(f1_score(y_test, best_y_pred, average='weighted'), 4),
        'cv_f1_mean': round(best_cv['mean'], 4),
        'cv_f1_std': round(best_cv['std'], 4),
        'train_samples': len(y_train),
        'test_samples': len(y_test),
        'model_timestamp': datetime.datetime.utcnow().isoformat() + 'Z',
        'comparison_table': results,
        'all_cv_scores': {k: {'mean': round(v['mean'], 4), 'std': round(v['std'], 4)}
                          for k, v in model_cv_scores.items()},
        'version': 'v1.0.0'
    }

    with open('training_stats.json', 'w', encoding='utf-8') as f:
        json.dump(training_stats, f, indent=2, ensure_ascii=False)
    print("✅ training_stats.json saved.")

    # ── SHAP global importance (HCAI Pillar 1 — Transparency) ──
    try:
        from explainer import compute_shap_values, compute_global_importance
        print("\nComputing SHAP global feature importance...")
        explainer_obj, shap_vals = compute_shap_values(
            best_model, X_train, X_test, feature_names, best_model_type
        )
        importance = compute_global_importance(shap_vals, feature_names)
        with open('shap_importance.json', 'w', encoding='utf-8') as f:
            json.dump(importance, f, indent=2)
        print("✅ shap_importance.json saved.")
        print("\nTop 10 SHAP features:")
        for i, (feat, val) in enumerate(list(importance.items())[:10]):
            print(f"  {i+1}. {feat}: {val:.4f}")
    except Exception as e:
        print(f"[SHAP WARNING] Could not compute SHAP importance: {e}")
        print("  Dashboard will still work, but without SHAP explanations.")

    print(f"\n{'='*60}")
    print("TRAINING PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"Best model: {best_name}")
    print(f"Files saved: model_bundle.pkl, training_stats.json")
    print(f"Run dashboard: streamlit run app.py")


if __name__ == '__main__':
    main()
