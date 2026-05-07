"""
app.py — Breast Cancer Prediction Dashboard
==============================================
Production-grade Streamlit clinical decision support system.
Implements all 7 HCAI pillars.

CLAUDE.md Section 6 (Lines 361-501) + Extended HCAI requirements.
"""

import streamlit as st
import numpy as np
import json
import os
import joblib
import datetime

from security import (
    FEATURE_BOUNDS, DEFAULT_VALUES, FEATURE_LABELS,
    validate_input, sanitize_input, log_prediction, PRIVACY_NOTICE
)

# ── Page Config ──
st.set_page_config(
    page_title="Breast Cancer Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Custom CSS — Light Minimal Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

    :root {
        --bg-primary:    #FAFBFC;
        --bg-secondary:  #F1F3F5;
        --bg-card:       #FFFFFF;
        --accent-blue:   #3B82F6;
        --accent-dark:   #1E40AF;
        --alert-red:     #DC2626;
        --success-green: #16A34A;
        --warn-amber:    #D97706;
        --text-primary:  #1A1A2E;
        --text-secondary:#374151;
        --text-muted:    #6B7280;
        --border:        #E5E7EB;
        --border-focus:  #93C5FD;
    }

    .stApp {
        background-color: var(--bg-primary) !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif;
    }
    .main .block-container {
        padding: 1.5rem 2rem;
        max-width: 1400px;
    }

    /* Force all text visible on light background */
    .stApp p, .stApp span, .stApp label, .stApp div,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
        color: var(--text-primary) !important;
    }

    [data-testid="stSidebar"] {
        background-color: var(--bg-secondary) !important;
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown li {
        font-size: 14px;
        color: var(--text-secondary) !important;
    }

    [data-testid="stNumberInput"] input {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 13px;
        border-radius: 6px;
        padding: 8px 10px;
    }
    [data-testid="stNumberInput"] input:focus {
        border-color: var(--accent-blue) !important;
        outline: none;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.15);
    }

    .stButton > button[kind="primary"] {
        background: var(--accent-blue) !important;
        color: white !important;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        font-size: 15px;
        letter-spacing: 1px;
        text-transform: uppercase;
        border: none;
        border-radius: 8px;
        padding: 14px 40px;
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--accent-dark) !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.25);
    }

    .malignant-card {
        background: #FEF2F2;
        border: 2px solid var(--alert-red);
        border-radius: 10px;
        padding: 24px;
        text-align: center;
        margin: 16px 0;
    }
    .malignant-card h2 { color: var(--alert-red) !important; }

    .benign-card {
        background: #F0FDF4;
        border: 2px solid var(--success-green);
        border-radius: 10px;
        padding: 24px;
        text-align: center;
        margin: 16px 0;
    }
    .benign-card h2 { color: var(--success-green) !important; }

    .uncertain-card {
        background: #FFFBEB;
        border: 2px solid var(--warn-amber);
        border-radius: 10px;
        padding: 24px;
        text-align: center;
        margin: 16px 0;
    }
    .uncertain-card h2 { color: var(--warn-amber) !important; }

    .section-header {
        font-family: 'Inter', sans-serif;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: var(--accent-blue) !important;
        margin: 24px 0 12px;
        border-bottom: 1px solid var(--border);
        padding-bottom: 8px;
    }

    .metric-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 16px;
        margin: 6px 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 22px;
        font-weight: 700;
        color: var(--accent-blue) !important;
    }
    .metric-label {
        font-size: 11px;
        color: var(--text-muted) !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .clinical-disclaimer {
        background: #FFFBEB;
        border-left: 4px solid var(--warn-amber);
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        font-size: 13px;
        color: #92400E !important;
        margin-bottom: 20px;
    }

    /* Comparison table styling */
    .comparison-table {
        width: 100%;
        border-collapse: collapse;
        font-family: 'Inter', sans-serif;
        font-size: 14px;
        margin: 12px 0;
    }
    .comparison-table th {
        background: var(--bg-secondary);
        color: var(--text-secondary) !important;
        font-weight: 600;
        text-align: left;
        padding: 10px 14px;
        border-bottom: 2px solid var(--border);
        font-size: 12px;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .comparison-table td {
        padding: 10px 14px;
        border-bottom: 1px solid var(--border);
        color: var(--text-primary) !important;
    }
    .comparison-table tr.selected-model {
        background: #EFF6FF;
        font-weight: 600;
    }
    .comparison-table tr.selected-model td:first-child::after {
        content: " ✦";
        color: var(--accent-blue);
        font-size: 12px;
    }

    .selection-rationale {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 12px 0;
        color: var(--text-primary) !important;
        font-size: 14px;
        line-height: 1.6;
    }
    .selection-rationale strong { color: var(--accent-dark) !important; }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    [data-testid="stToolbar"] { display: none; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load Model Bundle + Training Stats
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_bundle():
    """Load the model bundle with error handling."""
    bundle_path = 'model_bundle.pkl'
    if not os.path.exists(bundle_path):
        st.error("❌ model_bundle.pkl not found. Please run `python train_models.py` first.")
        st.stop()
    try:
        bundle = joblib.load(bundle_path)
        required_keys = {'model', 'scaler', 'feature_names'}
        if not required_keys.issubset(set(bundle.keys())):
            st.error(f"❌ Invalid model bundle. Missing keys: {required_keys - set(bundle.keys())}")
            st.stop()
        return bundle
    except Exception as e:
        st.error(f"❌ Failed to load model bundle: {type(e).__name__}")
        st.stop()


@st.cache_data
def load_training_stats():
    """Load training statistics for dashboard display."""
    stats_path = 'training_stats.json'
    if os.path.exists(stats_path):
        with open(stats_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


bundle = load_model_bundle()
model = bundle['model']
scaler = bundle['scaler']
feature_names = bundle['feature_names']
model_name = bundle.get('model_name', 'Unknown')
model_type = bundle.get('model_type', 'Unknown')
training_means = bundle.get('training_means', np.zeros(30))
training_stds = bundle.get('training_stds', np.ones(30))
stats = load_training_stats()

# Initialize session state
if 'pred_count' not in st.session_state:
    st.session_state.pred_count = 0

# ── HCAI Pillar 4 — Privacy notice at startup ──
print(PRIVACY_NOTICE)

# ─────────────────────────────────────────────
# Feature Groups — CLAUDE.md Lines 396-410
# ─────────────────────────────────────────────
mean_features = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'smoothness_mean', 'compactness_mean', 'concavity_mean',
    'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean'
]
se_features = [
    'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se',
    'concave points_se', 'symmetry_se', 'fractal_dimension_se'
]
worst_features = [
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
    'smoothness_worst', 'compactness_worst', 'concavity_worst',
    'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# ─────────────────────────────────────────────
# SIDEBAR — System Intelligence Panel
# HCAI Pillar 7 — Accountability
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🧬 System Panel")
    st.markdown('<p class="section-header">⚙️ Model Intelligence</p>',
                unsafe_allow_html=True)

    if stats:
        st.markdown(f"**Algorithm:** {stats['model_name']}")
        st.metric("Accuracy", f"{stats['accuracy']:.2%}")
        st.metric("Malignant Recall", f"{stats['recall_malignant']:.2%}",
                  help="% of actual cancers correctly identified")
        st.metric("CV F1 Score",
                  f"{stats['cv_f1_mean']:.4f} ± {stats['cv_f1_std']:.4f}")
        st.caption(f"Validated with 5-fold stratified cross-validation")
    else:
        st.markdown(f"**Algorithm:** {model_name}")
        st.info("Run train_models.py to see full metrics")

    st.markdown("---")

    # ── HCAI Pillar 3 — Fairness: dataset bias note ──
    st.markdown('<p class="section-header">📊 Dataset Info</p>',
                unsafe_allow_html=True)
    st.markdown("**Training Data:** Wisconsin Breast Cancer Dataset")
    if stats:
        st.markdown(f"Train: {stats['train_samples']} | Test: {stats['test_samples']}")
    st.caption("⚠️ Performance may vary for populations not represented "
               "in this dataset.")

    st.markdown("---")

    # ── HCAI Pillar 4 — Privacy ──
    st.markdown('<p class="section-header">🔒 Privacy & Audit</p>',
                unsafe_allow_html=True)
    st.markdown("✅ No PII stored\n\n✅ Inputs hashed (SHA-256)\n\n✅ HIPAA-compatible design")
    st.markdown(f"**Predictions logged:** {st.session_state.pred_count}")

    if os.path.exists('audit_log.jsonl'):
        with open('audit_log.jsonl', 'r', encoding='utf-8') as f:
            audit_data = f.read()
        st.download_button(
            "📥 Download Audit Log",
            audit_data,
            "audit_log.jsonl",
            "application/jsonl"
        )

    st.markdown("---")

    # ── HCAI Pillar 2 — Human Oversight: Confidence Threshold ──
    st.markdown('<p class="section-header">🎛️ Clinician Controls</p>',
                unsafe_allow_html=True)
    confidence_threshold = st.slider(
        "Confidence Threshold (%)",
        min_value=50, max_value=95, value=70, step=5,
        help="Predictions below this confidence are flagged as UNCERTAIN"
    )

    st.markdown("---")

    # ── HCAI Pillar 7 — Accountability ──
    st.markdown('<p class="section-header">🔍 System Accountability</p>',
                unsafe_allow_html=True)
    st.markdown(f"**Model:** `{model_name}`")
    st.markdown("**Dataset:** Wisconsin Breast Cancer")
    st.markdown("**Validation:** Stratified 5-Fold CV")
    model_ts = stats.get('model_timestamp', 'N/A') if stats else 'N/A'
    st.markdown(f"**Last Update:** {model_ts[:10] if model_ts != 'N/A' else 'N/A'}")
    st.markdown(f"**Version:** v1.0.0")
    st.markdown("**Every prediction → `audit_log.jsonl`**")


# ─────────────────────────────────────────────
# HEADER — HCAI Pillar 2: Clinical Disclaimer
# ─────────────────────────────────────────────
col_h1, col_h2, col_h3 = st.columns([3, 1, 1])
with col_h1:
    st.markdown("# 🧬 Breast Cancer Prediction System")
    st.markdown(
        '<p class="clinical-disclaimer">⚕️ <strong>CLINICAL DECISION SUPPORT '
        'ONLY</strong> — This system assists clinical judgment. It does not '
        'replace diagnosis by a qualified medical professional. All predictions '
        'require physician review before any clinical action.</p>',
        unsafe_allow_html=True
    )
with col_h2:
    mcard = f'<div class="metric-card"><div class="metric-label">Model</div>'
    mcard += f'<div class="metric-value" style="font-size:14px;">{model_name}</div></div>'
    st.markdown(mcard, unsafe_allow_html=True)
with col_h3:
    recall_val = f"{stats['recall_malignant']:.1%}" if stats else "N/A"
    rcard = f'<div class="metric-card"><div class="metric-label">Cancer Recall</div>'
    rcard += f'<div class="metric-value">{recall_val}</div></div>'
    st.markdown(rcard, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MODELS & ALGORITHM SELECTION SECTION
# Shows all models first, then explains selection
# ─────────────────────────────────────────────
st.markdown('<p class="section-header">🤖 Models & Algorithm Comparison</p>',
            unsafe_allow_html=True)

if stats and 'comparison_table' in stats:
    st.markdown("**All Trained Models / Algorithms:**")

    # Build HTML comparison table
    table_html = '<table class="comparison-table"><thead><tr>'
    table_html += '<th>Algorithm</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th>'

    # Add CV column if available
    if 'all_cv_scores' in stats:
        table_html += '<th>CV F1 (5-Fold)</th>'
    table_html += '</tr></thead><tbody>'

    for row in stats['comparison_table']:
        model_label = row['Model']
        is_selected = (model_label == stats['model_name'])
        row_class = ' class="selected-model"' if is_selected else ''
        table_html += f'<tr{row_class}>'
        table_html += f'<td>{model_label}</td>'
        table_html += f'<td>{row["Accuracy"]:.2%}</td>'
        table_html += f'<td>{row["Precision"]:.2%}</td>'
        table_html += f'<td>{row["Recall"]:.2%}</td>'
        table_html += f'<td>{row["F1-Score"]:.2%}</td>'

        if 'all_cv_scores' in stats and model_label in stats['all_cv_scores']:
            cv = stats['all_cv_scores'][model_label]
            table_html += f'<td>{cv["mean"]:.4f} ± {cv["std"]:.4f}</td>'
        elif 'all_cv_scores' in stats:
            table_html += '<td>—</td>'

        table_html += '</tr>'

    table_html += '</tbody></table>'
    st.markdown(table_html, unsafe_allow_html=True)

    # ── Selection Rationale ──
    st.markdown("**Why this algorithm was selected:**")

    selected = stats['model_name']
    rationale_parts = []

    # Build dynamic rationale from actual stats
    rationale_parts.append(
        f"Among the four classifiers — <strong>Logistic Regression</strong>, "
        f"<strong>Random Forest</strong>, <strong>SVM (RBF)</strong>, and "
        f"<strong>XGBoost</strong> — the system selected "
        f"<strong>{selected}</strong> as the production model."
    )
    rationale_parts.append(
        f"<strong>{selected}</strong> achieved the highest test accuracy of "
        f"<strong>{stats['accuracy']:.2%}</strong> with a malignant recall of "
        f"<strong>{stats['recall_malignant']:.2%}</strong>."
    )
    rationale_parts.append(
        "The selection prioritizes <strong>malignant recall</strong> (sensitivity) "
        "because in cancer diagnosis, minimizing false negatives — missed cancers — "
        "is clinically more critical than minimizing false positives."
    )
    rationale_parts.append(
        f"Cross-validation confirms generalization: "
        f"F1 = <strong>{stats['cv_f1_mean']:.4f} ± {stats['cv_f1_std']:.4f}</strong> "
        f"across 5 stratified folds."
    )

    rationale_html = '<div class="selection-rationale">'
    rationale_html += '<br>'.join(rationale_parts)
    rationale_html += '</div>'
    st.markdown(rationale_html, unsafe_allow_html=True)

else:
    st.info("Run `python train_models.py` to generate model comparison data.")

st.markdown("---")

# ─────────────────────────────────────────────
# INPUT PANEL — 3 Feature Groups
# HCAI Pillar 6 — Accessibility (tooltips, labels)
# ─────────────────────────────────────────────
inputs = {}

# ── MEAN MEASUREMENTS ──
st.markdown('<p class="section-header">📐 Mean Measurements</p>',
            unsafe_allow_html=True)
st.caption("Average values computed from the digitized image of the "
           "fine needle aspirate (FNA)")
cols = st.columns(5)
for i, feat in enumerate(mean_features):
    lo, hi = FEATURE_BOUNDS[feat]
    label = FEATURE_LABELS.get(feat, feat.replace('_', ' ').title())
    with cols[i % 5]:
        inputs[feat] = st.number_input(
            label=label,
            min_value=float(lo * 0.5),
            max_value=float(hi * 1.5),
            value=float(DEFAULT_VALUES[feat]),
            format="%.5f",
            step=float((hi - lo) / 1000),
            help=f"Clinical range: [{lo:.4f} – {hi:.4f}]",
            key=f"input_{feat}"
        )

st.markdown("---")

# ── STANDARD ERROR ──
st.markdown('<p class="section-header">📏 Standard Error Measurements</p>',
            unsafe_allow_html=True)
st.caption("Standard error of the measurement across the image")
cols = st.columns(5)
for i, feat in enumerate(se_features):
    lo, hi = FEATURE_BOUNDS[feat]
    label = FEATURE_LABELS.get(feat, feat.replace('_', ' ').title())
    with cols[i % 5]:
        inputs[feat] = st.number_input(
            label=label,
            min_value=float(lo * 0.5),
            max_value=float(hi * 1.5),
            value=float(DEFAULT_VALUES[feat]),
            format="%.5f",
            step=float((hi - lo) / 1000),
            help=f"Clinical range: [{lo:.4f} – {hi:.4f}]",
            key=f"input_{feat}"
        )

st.markdown("---")

# ── WORST VALUES ──
st.markdown('<p class="section-header">📊 Worst (Largest) Values</p>',
            unsafe_allow_html=True)
st.caption("Mean of the 3 largest values recorded in the image")
cols = st.columns(5)
for i, feat in enumerate(worst_features):
    lo, hi = FEATURE_BOUNDS[feat]
    label = FEATURE_LABELS.get(feat, feat.replace('_', ' ').title())
    with cols[i % 5]:
        inputs[feat] = st.number_input(
            label=label,
            min_value=float(lo * 0.5),
            max_value=float(hi * 1.5),
            value=float(DEFAULT_VALUES[feat]),
            format="%.5f",
            step=float((hi - lo) / 1000),
            help=f"Clinical range: [{lo:.4f} – {hi:.4f}]",
            key=f"input_{feat}"
        )

st.markdown("---")

# ─────────────────────────────────────────────
# PREDICT BUTTON + RESULTS
# ─────────────────────────────────────────────
if st.button("🔬 ANALYZE TUMOR", use_container_width=True, type="primary"):

    # ── Input validation (HCAI Pillar 2 — warn, never block) ──
    is_valid, val_warnings = validate_input(inputs)

    # Build feature vector in EXACT training order
    feature_order = mean_features + se_features + worst_features
    feature_values = np.array([[inputs[f] for f in feature_order]])

    # Sanitize input (adversarial protection)
    feature_values, san_flags = sanitize_input(
        feature_values, training_means, training_stds
    )
    all_warnings = val_warnings + san_flags

    # Show validation warnings (non-blocking)
    if all_warnings:
        with st.expander("⚠️ Input Validation Warnings", expanded=True):
            for w in all_warnings:
                st.warning(w)

    # Scale and predict
    try:
        feature_scaled = scaler.transform(feature_values)
        prediction = model.predict(feature_scaled)[0]

        # Get probability
        try:
            proba = model.predict_proba(feature_scaled)[0]
            confidence = float(proba[1]) if prediction == 1 else float(proba[0])
        except AttributeError:
            confidence = 0.5  # Fallback if no predict_proba

        st.session_state.pred_count += 1

        # Log prediction (HCAI Pillar 7 — Accountability)
        log_prediction(inputs, int(prediction), confidence, all_warnings)

        st.markdown("---")

        # ── Results Display ──
        col_r1, col_r2 = st.columns([2, 1])

        with col_r1:
            # ── Confidence-aware display (HCAI Pillar 5 — Reliability) ──
            threshold = confidence_threshold / 100.0
            if confidence < threshold:
                st.markdown(
                    '<div class="uncertain-card">'
                    '<h2>🟡 UNCERTAIN</h2>'
                    '<p>Confidence below threshold — recommend additional diagnostics</p>'
                    '</div>',
                    unsafe_allow_html=True
                )
            elif prediction == 1:
                st.markdown(
                    '<div class="malignant-card">'
                    '<h2>🔴 MALIGNANT — YES</h2>'
                    '<p>Model predicts cancerous tumor</p>'
                    '</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="benign-card">'
                    '<h2>🟢 BENIGN — NO</h2>'
                    '<p>Model predicts non-cancerous tumor</p>'
                    '</div>',
                    unsafe_allow_html=True
                )

            # Confidence display
            conf_pct = confidence * 100
            st.markdown(f"**Model Confidence: {conf_pct:.1f}%**")
            st.progress(min(confidence, 1.0))

            # Confidence zone label (HCAI Pillar 5)
            if conf_pct >= 80:
                st.success("🟢 **High confidence** — strong model certainty")
            elif conf_pct >= 60:
                st.warning("🟡 **Moderate confidence** — exercise clinical caution")
            else:
                st.error("🔴 **Low confidence** — recommend further testing")

            # CV info
            if stats:
                st.caption(
                    f"Model validated with 5-fold CV "
                    f"(F1: {stats['cv_f1_mean']:.4f} ± {stats['cv_f1_std']:.4f})"
                )

        with col_r2:
            # ── SHAP Explanation (HCAI Pillar 1 — Transparency) ──
            st.markdown("**🔬 Key Prediction Drivers:**")
            try:
                from explainer import compute_shap_values, get_top_features_for_prediction
                import shap

                if model_type in ('RandomForest', 'XGBoost'):
                    expl = shap.TreeExplainer(model)
                elif model_type == 'LogisticRegression':
                    expl = shap.LinearExplainer(model, scaler.transform(
                        np.zeros((1, 30))
                    ))
                else:
                    expl = None

                if expl is not None:
                    top_feats = get_top_features_for_prediction(
                        expl, feature_scaled, feature_names, model_type, top_n=5
                    )
                    for feat_name, shap_val, direction in top_feats:
                        icon = "🔺" if direction > 0 else "🔻"
                        color = "#FF4757" if direction > 0 else "#2ED573"
                        action = "increases" if direction > 0 else "decreases"
                        label = FEATURE_LABELS.get(feat_name, feat_name)
                        st.markdown(
                            f'<span style="color:{color}">{icon} **{label}** — '
                            f'{action} malignancy risk</span>',
                            unsafe_allow_html=True
                        )
                else:
                    st.caption("SHAP not available for SVM (use RF/XGBoost for explanations)")
            except Exception as e:
                st.caption(f"Explanation unavailable: {type(e).__name__}")

        # ── Clinician Override (HCAI Pillar 2 — Human Oversight) ──
        st.markdown("---")
        col_o1, col_o2 = st.columns(2)
        with col_o1:
            if st.checkbox("👨‍⚕️ I (the clinician) disagree with this prediction",
                          key="override"):
                st.warning("Clinical override recorded in audit trail.")
                log_prediction(
                    inputs, 1 - int(prediction), confidence,
                    ['CLINICIAN_OVERRIDE']
                )
        with col_o2:
            # Export report (HCAI Pillar 2 — Request Second Opinion)
            report_lines = [
                "BREAST CANCER PREDICTION — CLINICAL REPORT",
                f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
                f"Model: {model_name}",
                f"Prediction: {'MALIGNANT' if prediction == 1 else 'BENIGN'}",
                f"Confidence: {conf_pct:.1f}%",
                "",
                "FEATURE VALUES:",
            ]
            for feat in feature_order:
                label = FEATURE_LABELS.get(feat, feat)
                report_lines.append(f"  {label}: {inputs[feat]:.5f}")
            if all_warnings:
                report_lines.append("\nWARNINGS:")
                for w in all_warnings:
                    report_lines.append(f"  {w}")
            report_lines.append(
                "\nDISCLAIMER: This is a clinical decision support tool only. "
                "All predictions must be reviewed by a qualified medical professional."
            )
            report_text = "\n".join(report_lines)
            st.download_button(
                "📄 Export Report (Second Opinion)",
                report_text,
                "prediction_report.txt",
                "text/plain"
            )

    except Exception as e:
        # Never expose raw tracebacks (Security requirement)
        st.error(
            "An error occurred during prediction. Please check that all "
            "input values are valid numbers and try again."
        )
        print(f"[PREDICTION ERROR] {type(e).__name__}: {e}")

# ── Footer ──
st.markdown("---")
st.caption(
    "🧬 Breast Cancer Prediction System v1.0.0 | "
    "Built with Scikit-learn, XGBoost, SHAP & Streamlit | "
    "Wisconsin Breast Cancer Dataset | "
    "For clinical decision support only — not a diagnostic device"
)
