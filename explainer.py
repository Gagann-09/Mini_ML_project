"""
explainer.py — SHAP Explainability Module
============================================
Provides model-agnostic explainability via SHAP values.
Handles TreeExplainer (RF, XGBoost), LinearExplainer (LR),
and KernelExplainer (SVM) automatically.

HCAI Pillar 1 — Transparency & Explainability
"""

import numpy as np

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARNING] SHAP not installed. Explainability features disabled.")
    print("  Install with: pip install shap")


def compute_shap_values(model, X_train_scaled, X_test_scaled,
                        feature_names, model_type):
    """
    Compute SHAP values for the given model and test data.

    Automatically selects the right SHAP explainer:
      - TreeExplainer for RandomForest, XGBoost
      - LinearExplainer for LogisticRegression
      - KernelExplainer for SVM (sampled for performance)

    Parameters
    ----------
    model : fitted sklearn/xgboost model
    X_train_scaled : np.ndarray — scaled training data
    X_test_scaled : np.ndarray — scaled test data
    feature_names : list[str] — 30 feature names
    model_type : str — one of 'RandomForest', 'XGBoost',
                       'LogisticRegression', 'SVM'

    Returns
    -------
    explainer : shap.Explainer
    shap_values : np.ndarray
    """
    if not SHAP_AVAILABLE:
        raise RuntimeError("SHAP is not installed. Cannot compute explanations.")

    if model_type in ('RandomForest', 'XGBoost'):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_scaled)
    elif model_type == 'LogisticRegression':
        explainer = shap.LinearExplainer(model, X_train_scaled)
        shap_values = explainer.shap_values(X_test_scaled)
    elif model_type == 'SVM':
        # KernelExplainer is slow — use k-means summary of training data
        background = shap.kmeans(X_train_scaled, 10)
        explainer = shap.KernelExplainer(model.predict_proba, background)
        # Sample 50 test instances for performance
        n_samples = min(50, X_test_scaled.shape[0])
        shap_values = explainer.shap_values(X_test_scaled[:n_samples])
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return explainer, shap_values


def get_top_features_for_prediction(explainer, input_scaled, feature_names,
                                     model_type, top_n=5):
    """
    Get top N features driving a SINGLE prediction.

    Parameters
    ----------
    explainer : shap.Explainer
    input_scaled : np.ndarray — shape (1, 30) scaled input
    feature_names : list[str]
    model_type : str
    top_n : int — number of top features to return

    Returns
    -------
    list of (feature_name, shap_value, direction) tuples
        direction > 0 means increases malignancy risk
        direction < 0 means decreases malignancy risk
    """
    if not SHAP_AVAILABLE:
        return []

    try:
        sv = explainer.shap_values(input_scaled)

        # Handle different SHAP output formats
        # For binary classifiers, shap_values can be a list [class0, class1]
        if isinstance(sv, list):
            # Use class 1 (Malignant) SHAP values
            sv = sv[1] if len(sv) > 1 else sv[0]

        # Ensure 1D
        if sv.ndim > 1:
            sv = sv[0]

        # Pair feature names with SHAP values
        paired = list(zip(feature_names, sv))

        # Sort by absolute SHAP value (most impactful first)
        paired.sort(key=lambda x: abs(x[1]), reverse=True)

        # Return top N with direction
        results = []
        for feat_name, shap_val in paired[:top_n]:
            results.append((feat_name, float(shap_val), float(shap_val)))
        return results

    except Exception as e:
        print(f"[SHAP WARNING] Could not compute per-prediction SHAP: {e}")
        return []


def compute_global_importance(shap_values, feature_names):
    """
    Compute mean absolute SHAP value per feature (global importance).

    Parameters
    ----------
    shap_values : np.ndarray or list
    feature_names : list[str]

    Returns
    -------
    dict : {feature_name: float_mean_abs_shap_value}, sorted descending
    """
    # Handle list format (binary classifier — [class0_shap, class1_shap])
    if isinstance(shap_values, list):
        sv = np.array(shap_values[1]) if len(shap_values) > 1 else np.array(shap_values[0])
    else:
        sv = np.array(shap_values)

    mean_abs = np.mean(np.abs(sv), axis=0)
    # Ensure scalar float values (not arrays/lists)
    importance = {}
    for name, val in zip(feature_names, mean_abs):
        importance[name] = float(val)
    # Sort descending
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    return importance
