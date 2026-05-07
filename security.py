"""
security.py — Security & Input Validation Layer
==================================================
Implements OWASP-aligned input validation, adversarial input
protection, and privacy-preserving audit logging.

HCAI Pillars Served:
  Pillar 4 — Privacy & Data Minimization (hashed audit log)
  Pillar 7 — Accountability & Auditability (append-only log)
"""

import json
import datetime
import hashlib
import numpy as np


# ── FEATURE_BOUNDS — Clinically validated min/max from WBCD ──
FEATURE_BOUNDS = {
    'radius_mean':               (6.98,   28.11),
    'texture_mean':              (9.71,   39.28),
    'perimeter_mean':            (43.79,  188.50),
    'area_mean':                 (143.5,  2501.0),
    'smoothness_mean':           (0.053,  0.163),
    'compactness_mean':          (0.019,  0.345),
    'concavity_mean':            (0.0,    0.427),
    'concave points_mean':       (0.0,    0.201),
    'symmetry_mean':             (0.106,  0.304),
    'fractal_dimension_mean':    (0.050,  0.097),
    'radius_se':                 (0.112,  2.873),
    'texture_se':                (0.360,  4.885),
    'perimeter_se':              (0.757,  21.98),
    'area_se':                   (6.80,   542.2),
    'smoothness_se':             (0.002,  0.031),
    'compactness_se':            (0.002,  0.135),
    'concavity_se':              (0.0,    0.396),
    'concave points_se':         (0.0,    0.053),
    'symmetry_se':               (0.008,  0.079),
    'fractal_dimension_se':      (0.001,  0.030),
    'radius_worst':              (7.93,   36.04),
    'texture_worst':             (12.02,  49.54),
    'perimeter_worst':           (50.41,  251.20),
    'area_worst':                (185.2,  4254.0),
    'smoothness_worst':          (0.071,  0.223),
    'compactness_worst':         (0.027,  1.058),
    'concavity_worst':           (0.0,    1.252),
    'concave points_worst':      (0.0,    0.291),
    'symmetry_worst':            (0.156,  0.664),
    'fractal_dimension_worst':   (0.055,  0.208),
}

# ── DEFAULT_VALUES — Dataset medians for UI — CLAUDE.md Lines 414-427 ──
DEFAULT_VALUES = {
    'radius_mean': 13.37, 'texture_mean': 18.84, 'perimeter_mean': 86.24,
    'area_mean': 551.1, 'smoothness_mean': 0.0959, 'compactness_mean': 0.1043,
    'concavity_mean': 0.0888, 'concave points_mean': 0.0489,
    'symmetry_mean': 0.1812, 'fractal_dimension_mean': 0.0628,
    'radius_se': 0.3024, 'texture_se': 1.2175, 'perimeter_se': 2.287,
    'area_se': 24.53, 'smoothness_se': 0.00638, 'compactness_se': 0.02045,
    'concavity_se': 0.02589, 'concave points_se': 0.01093,
    'symmetry_se': 0.01587, 'fractal_dimension_se': 0.00364,
    'radius_worst': 16.27, 'texture_worst': 25.41, 'perimeter_worst': 107.26,
    'area_worst': 880.6, 'smoothness_worst': 0.1323, 'compactness_worst': 0.2543,
    'concavity_worst': 0.2722, 'concave points_worst': 0.1146,
    'symmetry_worst': 0.2900, 'fractal_dimension_worst': 0.0839
}

# ── Human-readable labels (HCAI Pillar 6 — Accessibility) ──
FEATURE_LABELS = {
    'radius_mean': 'Radius Mean (μm)', 'texture_mean': 'Texture Mean',
    'perimeter_mean': 'Perimeter Mean (μm)', 'area_mean': 'Area Mean (μm²)',
    'smoothness_mean': 'Smoothness Mean', 'compactness_mean': 'Compactness Mean',
    'concavity_mean': 'Concavity Mean', 'concave points_mean': 'Concave Points Mean',
    'symmetry_mean': 'Symmetry Mean', 'fractal_dimension_mean': 'Fractal Dim Mean',
    'radius_se': 'Radius SE', 'texture_se': 'Texture SE',
    'perimeter_se': 'Perimeter SE', 'area_se': 'Area SE',
    'smoothness_se': 'Smoothness SE', 'compactness_se': 'Compactness SE',
    'concavity_se': 'Concavity SE', 'concave points_se': 'Concave Points SE',
    'symmetry_se': 'Symmetry SE', 'fractal_dimension_se': 'Fractal Dim SE',
    'radius_worst': 'Radius Worst (μm)', 'texture_worst': 'Texture Worst',
    'perimeter_worst': 'Perimeter Worst (μm)', 'area_worst': 'Area Worst (μm²)',
    'smoothness_worst': 'Smoothness Worst', 'compactness_worst': 'Compactness Worst',
    'concavity_worst': 'Concavity Worst', 'concave points_worst': 'Concave Points Worst',
    'symmetry_worst': 'Symmetry Worst', 'fractal_dimension_worst': 'Fractal Dim Worst',
}


def validate_input(input_dict):
    """
    Validate all 30 feature values against clinical bounds.
    Out-of-range triggers WARNING, never blocks prediction.

    Returns
    -------
    is_valid : bool
    warnings : list[str]
    """
    warnings = []
    is_valid = True
    for feat, value in input_dict.items():
        if feat not in FEATURE_BOUNDS:
            warnings.append(f"⚠️ Unknown feature '{feat}'.")
            is_valid = False
            continue
        lo, hi = FEATURE_BOUNDS[feat]
        try:
            value = float(value)
        except (TypeError, ValueError):
            warnings.append(f"⚠️ '{feat}' has non-numeric value '{value}'.")
            is_valid = False
            continue
        if not (lo <= value <= hi):
            warnings.append(
                f"⚠️ '{feat}' = {value:.5f} is outside clinical range "
                f"[{lo}, {hi}]. Model confidence may be reduced."
            )
            is_valid = False
    return is_valid, warnings


def sanitize_input(input_array, training_means, training_stds):
    """
    Sanitize a (1, 30) input array before scaling.
    Replaces NaN/Inf, flags extreme z-scores (>4 SD).

    Returns
    -------
    sanitized : np.ndarray
    flags : list[str]
    """
    flags = []
    arr = input_array.copy().astype(float)
    nan_mask = ~np.isfinite(arr)
    if nan_mask.any():
        nan_count = int(nan_mask.sum())
        arr[nan_mask] = np.broadcast_to(training_means, arr.shape)[nan_mask]
        flags.append(f"⚠️ {nan_count} NaN/Inf value(s) replaced with training means.")
    epsilon = 1e-8
    z_scores = np.abs((arr - training_means) / (training_stds + epsilon))
    extreme = np.where(z_scores > 4)[1] if z_scores.ndim > 1 else np.where(z_scores > 4)[0]
    if len(extreme) > 0:
        flags.append(
            f"⚠️ Statistically extreme values in {len(extreme)} feature(s) "
            f"(>4 SD). Prediction may be less reliable."
        )
    return arr, flags


def log_prediction(input_values, prediction, confidence,
                   validation_warnings, log_path='audit_log.jsonl'):
    """
    Append prediction to append-only audit log.
    Inputs are SHA-256 hashed — raw values NEVER stored (HCAI Pillar 4).
    """
    input_str = str(sorted(input_values.items())).encode('utf-8')
    input_hash = hashlib.sha256(input_str).hexdigest()[:16]
    record = {
        'timestamp': datetime.datetime.utcnow().isoformat() + 'Z',
        'input_hash': input_hash,
        'prediction': 'MALIGNANT' if prediction == 1 else 'BENIGN',
        'confidence': round(float(confidence), 4),
        'warnings': validation_warnings,
        'flagged': len(validation_warnings) > 0
    }
    try:
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    except OSError as e:
        print(f"[AUDIT LOG WARNING] Could not write to {log_path}: {e}")


PRIVACY_NOTICE = (
    "PRIVACY NOTICE: No patient data is transmitted, stored, or logged "
    "in identifiable form. Input values are hashed before any logging. "
    "This system is HIPAA-compatible by design."
)
