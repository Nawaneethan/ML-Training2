# ML Model Inference with FastAPI – Iris Classification

## Problem
Predict Iris flower species (`setosa`, `versicolor`, `virginica`) from 4 numeric features:
sepal_length, sepal_width, petal_length, petal_width.

## Model Choice
- **LogisticRegression** with a **StandardScaler** inside a scikit-learn Pipeline.
- Simple, fast to train, and high accuracy on Iris.

## Files
- `train_model.py` – trains and saves `model.pkl` + metadata
- `main.py` – FastAPI application (loads model on startup)
- `model.pkl` – saved model bundle (created after training)
- `requirements.txt` – dependencies

## How to Run
```bash
python -m venv .venv
# Windows: . .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
uvicorn main:app --reload
