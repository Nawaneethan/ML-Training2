# train_model.py
from datetime import datetime
import joblib
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def main():
    # 1) Load dataset
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    feature_names = list(X.columns)
    target_names = list(iris.target_names)

    # 2) Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) Build a simple pipeline
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=200))
    ])

    # 4) Train
    pipe.fit(X_train, y_train)

    # 5) Evaluate
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)

    # 6) Save model "bundle" (model + metadata) in one file
    bundle = {
        "model": pipe,
        "feature_names": feature_names,
        "target_names": target_names,
        "metrics": {
            "accuracy": acc,
            "classification_report": report
        },
        "trained_at": datetime.utcnow().isoformat() + "Z",
        "model_type": "LogisticRegression",
        "problem_type": "classification"
    }

    joblib.dump(bundle, "model.pkl")

    # (Optional) also save a small JSON with example payloads
    examples = {
        "single": {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        },
        "batch": [
            {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
            {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3}
        ]
    }
    with open("examples.json", "w") as f:
        json.dump(examples, f, indent=2)

    print("Model saved to model.pkl")
    print(f"Test accuracy: {acc:.4f}")

if __name__ == "__main__":
    main()
