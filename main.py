# main.py
import time
import logging
from logging.handlers import RotatingFileHandler
from uuid import uuid4
from typing import List, Optional

import numpy as np
import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="ML Model API",
    description="API for Iris flower species prediction (with logging, batch, confidence, and demo form)",
    version="1.1.0",
)

# ---------------- Logging setup ----------------
logger = logging.getLogger("iris_api")
logger.setLevel(logging.INFO)

# Console handler
_console = logging.StreamHandler()
_console.setLevel(logging.INFO)

# File handler: rotates at ~1MB, keeps 3 backups
_file = RotatingFileHandler("app.log", maxBytes=1_000_000, backupCount=3)
_file.setLevel(logging.INFO)

# Formatter
_fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
_console.setFormatter(_fmt)
_file.setFormatter(_fmt)

# Attach handlers (avoid duplicates if reload)
if not logger.handlers:
    logger.addHandler(_console)
    logger.addHandler(_file)

# ---------------- Pydantic schemas ----------------
class PredictionInput(BaseModel):
    sepal_length: float = Field(..., ge=0, description="Sepal length in cm")
    sepal_width:  float = Field(..., ge=0, description="Sepal width in cm")
    petal_length: float = Field(..., ge=0, description="Petal length in cm")
    petal_width:  float = Field(..., ge=0, description="Petal width in cm")

class PredictionOutput(BaseModel):
    prediction: str
    confidence: Optional[float] = None  # 0..1

class BatchPredictionOutput(BaseModel):
    predictions: List[PredictionOutput]

# ---------------- Model loading ----------------
MODEL_BUNDLE = None

@app.on_event("startup")
def load_model():
    global MODEL_BUNDLE
    try:
        MODEL_BUNDLE = joblib.load("model.pkl")
        logger.info("Model loaded: type=%s trained_at=%s",
                    MODEL_BUNDLE.get("model_type"),
                    MODEL_BUNDLE.get("trained_at"))
    except Exception as e:
        logger.exception("Failed to load model.pkl. Did you run `python train_model.py`?")
        raise RuntimeError("Failed to load model.pkl. Did you run `python train_model.py`?") from e

# ---------------- Request logging middleware ----------------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    rid = str(uuid4())
    start = time.time()
    logger.info("rid=%s | start | %s %s", rid, request.method, request.url.path)
    try:
        response = await call_next(request)
        dt_ms = (time.time() - start) * 1000
        logger.info("rid=%s | done  | %s %s | %d | %.2fms",
                    rid, request.method, request.url.path, response.status_code, dt_ms)
        return response
    except Exception as e:
        dt_ms = (time.time() - start) * 1000
        logger.exception("rid=%s | error | %s %s | %.2fms | %s",
                         rid, request.method, request.url.path, dt_ms, repr(e))
        raise

# ---------------- Endpoints ----------------
@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        if MODEL_BUNDLE is None:
            raise RuntimeError("Model is not loaded.")
        model = MODEL_BUNDLE["model"]
        target_names = MODEL_BUNDLE["target_names"]

        features = np.array([[
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width
        ]])

        class_idx = int(model.predict(features)[0])
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(features)[0][class_idx])
        else:
            proba = None

        pred_label = target_names[class_idx]
        logger.info("predict | input=%s | pred=%s | conf=%s",
                    input_data.model_dump(), pred_label, f"{proba:.4f}" if proba is not None else None)

        return PredictionOutput(prediction=pred_label, confidence=proba)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Prediction error: %s", repr(e))
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict-batch", response_model=BatchPredictionOutput)
def predict_batch(items: List[PredictionInput]):
    try:
        if MODEL_BUNDLE is None:
            raise RuntimeError("Model is not loaded.")
        model = MODEL_BUNDLE["model"]
        target_names = MODEL_BUNDLE["target_names"]

        features = np.array([
            [it.sepal_length, it.sepal_width, it.petal_length, it.petal_width] for it in items
        ])

        class_indices = model.predict(features)
        probas = model.predict_proba(features) if hasattr(model, "predict_proba") else None

        outputs: List[PredictionOutput] = []
        for i, idx in enumerate(class_indices):
            conf = float(probas[i][idx]) if probas is not None else None
            outputs.append(PredictionOutput(prediction=target_names[int(idx)], confidence=conf))

        logger.info("predict-batch | n=%d | preds=%s",
                    len(items), [o.prediction for o in outputs])

        return BatchPredictionOutput(predictions=outputs)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Batch prediction error: %s", repr(e))
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    if MODEL_BUNDLE is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    meta = {
        "model_type": MODEL_BUNDLE.get("model_type", "Unknown"),
        "problem_type": MODEL_BUNDLE.get("problem_type", "classification"),
        "features": MODEL_BUNDLE.get("feature_names", []),
        "classes": MODEL_BUNDLE.get("target_names", []),
        "trained_at": MODEL_BUNDLE.get("trained_at"),
        "metrics": {
            "accuracy": MODEL_BUNDLE.get("metrics", {}).get("accuracy", None)
        }
    }
    return meta

# ---------------- Simple HTML demo form ----------------
@app.get("/demo", response_class=HTMLResponse)
def demo_form():
    # Self-contained HTML served from the same origin → no CORS issues
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Iris Predictor Demo</title>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <style>
    body { font-family: system-ui, Arial, sans-serif; max-width: 650px; margin: 2rem auto; padding: 0 1rem; }
    .card { border: 1px solid #ddd; border-radius: 12px; padding: 1rem 1.25rem; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
    label { display:block; margin-top: .5rem; font-weight: 600; }
    input { width: 100%; padding: .6rem; margin-top: .25rem; border: 1px solid #ccc; border-radius: 8px; }
    button { margin-top: 1rem; padding: .7rem 1rem; border-radius: 10px; border: 0; cursor: pointer; }
    .ok { background:#1f7aec; color:#fff; }
    .out { margin-top: 1rem; padding:.8rem; background:#f7f8fa; border-radius:8px; }
    .muted { color:#666; font-size:.9rem; }
  </style>
</head>
<body>
  <h1>Iris Predictor Demo</h1>
  <p class="muted">Enter four numbers (cm) and click Predict.</p>
  <div class="card">
    <label>Sepal length <input id="sl" type="number" step="0.01" value="5.1"></label>
    <label>Sepal width  <input id="sw" type="number" step="0.01" value="3.5"></label>
    <label>Petal length <input id="pl" type="number" step="0.01" value="1.4"></label>
    <label>Petal width  <input id="pw" type="number" step="0.01" value="0.2"></label>
    <button class="ok" onclick="predict()">Predict</button>
    <div id="out" class="out"></div>
  </div>

  <script>
    async function predict() {
      const payload = {
        sepal_length: parseFloat(document.getElementById('sl').value),
        sepal_width:  parseFloat(document.getElementById('sw').value),
        petal_length: parseFloat(document.getElementById('pl').value),
        petal_width:  parseFloat(document.getElementById('pw').value)
      };
      const out = document.getElementById('out');
      out.textContent = 'Predicting...';

      try {
        const res = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || res.statusText);
        out.textContent = `Prediction: ${data.prediction}  |  Confidence: ${data.confidence !== null ? data.confidence.toFixed(4) : 'N/A'}`;
      } catch (err) {
        out.textContent = 'Error: ' + err.message;
      }
    }
  </script>
</body>
</html>
"""
