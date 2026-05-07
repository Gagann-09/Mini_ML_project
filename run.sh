#!/bin/bash
set -e

echo "🧬 Breast Cancer Prediction System — Setup"
echo "==========================================="

# Install dependencies
pip install -r requirements.txt --quiet

# Run visualization programs
echo ""
echo "⏳ Running Program 1 (Visualization & Outlier Detection)..."
python program1_visualization.py

echo ""
echo "⏳ Running Program 2 (Correlation Analysis)..."
python program2_correlation.py

# Run training pipeline
echo ""
echo "⏳ Training models..."
python train_models.py

# Verify model bundle exists
if [ ! -f "model_bundle.pkl" ]; then
    echo "❌ ERROR: model_bundle.pkl not found. Training failed."
    exit 1
fi
echo ""
echo "✅ Model trained and saved."

# Launch dashboard
echo "🚀 Launching dashboard at http://localhost:8501"
streamlit run app.py --server.port 8501 --server.headless true
