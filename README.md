<div align="center">
  <h1>🧬 Breast Cancer Prediction System</h1>
  <p><strong>A Production-Grade, Human-Centered AI (HCAI) Clinical Decision Support Dashboard</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python Version">
    <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg" alt="Streamlit">
    <img src="https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost-orange.svg" alt="Machine Learning">
    <img src="https://img.shields.io/badge/Security-HIPAA%20Compliant%20Design-success.svg" alt="Security">
    <img src="https://img.shields.io/badge/Explainability-SHAP-blueviolet.svg" alt="Explainability">
  </p>
</div>

---

## 📖 Overview

The **Breast Cancer Prediction System** is an end-to-end medical AI dashboard designed to assist medical professionals in classifying breast cancer tumors (Malignant vs. Benign). Built upon the widely recognized **Wisconsin Breast Cancer Dataset**, this system goes beyond standard machine learning projects by implementing **robust security**, **defensive data preprocessing**, and the **7 Pillars of Human-Centered AI (HCAI)** to ensure safety, transparency, and clinical accountability.

> ⚠️ **CLINICAL DISCLAIMER:** This system is a *Clinical Decision Support* tool only. It does not replace diagnosis by a qualified medical professional. All predictions require physician review before any clinical action.

---

## ✨ Key Features

* **🩺 Clinical Dashboard:** A professional, responsive, and light-themed Streamlit interface optimized for readability and clinician workflow.
* **🛡️ Security & Privacy:** Zero PII storage, cryptographic hashing (SHA-256) of inputs, and a HIPAA-compatible design.
* **🧠 Advanced ML Pipeline:** Compares and utilizes multiple classifiers (Logistic Regression, Random Forest, SVM, XGBoost) validated via 5-Fold Stratified Cross-Validation.
* **🔍 Explainable AI (XAI):** Integrated SHAP (SHapley Additive exPlanations) to provide feature-level transparency into what drives each prediction.
* **📊 Comprehensive Analytics:** Generates correlation heatmaps, pairplots, and distribution histograms for exploratory data analysis (EDA).
* **📑 Audit Logging:** Logs every prediction attempt with confidence scores, validation warnings, and clinician overrides for complete system accountability.

---

## 🏛️ The 7 Pillars of Human-Centered AI (HCAI)

This application strictly adheres to the 7 pillars of HCAI to ensure an ethical and safe deployment:

1. **Transparency:** Model algorithms and evaluation metrics are openly displayed. SHAP values explain individual predictions.
2. **Human Oversight:** Clinicians set prediction confidence thresholds and can explicitly flag and override model disagreements.
3. **Fairness:** The system documents the training dataset demographics and limitations to highlight potential biases.
4. **Privacy:** No Personally Identifiable Information (PII) is stored. All clinical inputs are hashed to prevent reverse-engineering.
5. **Reliability:** Defensive input validation protects against out-of-bounds anomalies. The model falls back to an "UNCERTAIN" state when confidence is below the threshold.
6. **Accessibility:** Intuitive UI, tooltips, clinical ranges, and clear visual indicators (Green/Amber/Red) ensure ease of use for medical staff.
7. **Accountability:** An immutable `audit_log.jsonl` tracks every system interaction, model version, and clinical override.

---

## 🚀 Machine Learning Models

The pipeline evaluates the following models to optimize for **Malignant Recall (Sensitivity)**—ensuring the lowest possible false-negative rate:

- **Logistic Regression:** Serves as a strong, interpretable linear baseline.
- **Random Forest:** Handles non-linear feature interactions robustly with ensemble trees.
- **Support Vector Machine (SVM):** Utilizes RBF kernels to project features into high-dimensional space for clear decision boundaries.
- **XGBoost:** Gradient boosting framework that often achieves state-of-the-art performance on tabular clinical data.

*(The best performing model is automatically serialized as `model_bundle.pkl` and loaded into the dashboard).*

---

## 💻 Technology Stack

* **Frontend:** Streamlit
* **Machine Learning:** Scikit-Learn, XGBoost
* **Explainability:** SHAP
* **Data Manipulation & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
* **Security:** Python `hashlib`, Input bounds validation

---

## ⚙️ Installation & Setup

**1. Clone the repository:**
```bash
git clone https://github.com/yourusername/breast-cancer-prediction.git
cd breast-cancer-prediction
```

**2. Create a virtual environment (Recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

---

## 🚦 Usage

**1. Train the Models:**
Before running the dashboard, you must run the training script to generate the models and EDA visualizations.
```bash
python train_models.py
```

**2. Launch the Clinical Dashboard:**
Start the Streamlit application:
```bash
streamlit run app.py
```

*(Note: Ensure you spell `streamlit` correctly!)*

---

## 📁 Project Structure

```text
├── app.py                      # Main Streamlit dashboard application
├── train_models.py             # ML pipeline for training & evaluation
├── security.py                 # Input validation, sanitization & audit logging
├── explainer.py                # SHAP XAI implementation
├── preprocessing.py            # Data cleaning & standardization
├── program1_visualization.py   # EDA: Histograms & Boxplots
├── program2_correlation.py     # EDA: Correlation Heatmaps
├── breastcancer.csv            # Wisconsin Breast Cancer Dataset
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:
1. Fork the project.
2. Create your feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

<div align="center">
  <p><i>If you found this project helpful, please consider giving it a ⭐ on GitHub!</i></p>
</div>
