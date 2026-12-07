"""Classical baseline classifiers: TF-IDF + Logistic Regression for queue and priority.

Run with: python -m src.model.classifier
Writes: models/classifier.joblib (dict: {"queue": Pipeline, "priority": Pipeline})
        models/metrics.json
        models/routing.json (calibrated threshold + conformal quantile, ADR-011)

Why classical models come first (see docs/decisions.md ADR-003): they're cheap,
fast, and give every ticket a confidence score (predict_proba) that drives the
human-in-the-loop threshold. The Claude API layer (src/llm/) only runs on top
of this, adding summary/suggested-response/rationale — not replacing it.
"""

import json
import sys
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from model.calibration import evaluate_routing, fit_routing
from pipeline.clean import clean
from pipeline.ingest import load_raw_data

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
RANDOM_STATE = 42
TARGETS = ["queue", "priority"]


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english", min_df=2),
            ),
            (
                "clf",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            ),
        ]
    )


def train_and_evaluate(df, target: str, test_size: float = 0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df[target], test_size=test_size, stratify=df[target], random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    train_seconds = round(time.time() - t0, 2)

    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "weighted_f1": f1_score(y_test, y_pred, average="weighted"),
        "per_class_f1": {k: v["f1-score"] for k, v in report.items() if k in df[target].unique()},
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_classes": df[target].nunique(),
        "train_seconds": train_seconds,
    }
    return pipeline, metrics, (X_train, y_train, X_test, y_test)


def main():
    import joblib

    print("Loading and cleaning data...")
    df = clean(load_raw_data())
    print(f"  {len(df)} English tickets after cleaning")

    pipelines = {}
    all_metrics = {}
    for target in TARGETS:
        print(f"Training classifier for '{target}' ({df[target].nunique()} classes)...")
        pipeline, metrics, (X_train, y_train, X_test, y_test) = train_and_evaluate(df, target)
        print(f"  accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")
        if target == "queue":
            print("  calibrating routing on out-of-fold probabilities...")
            routing = fit_routing(pipeline, X_train, y_train)
            metrics["routing"] = evaluate_routing(pipeline, X_test, y_test, routing)
            print(f"  routing={routing}")
            print(f"  test={metrics['routing']}")
        pipelines[target] = pipeline
        all_metrics[target] = metrics

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipelines, MODELS_DIR / "classifier.joblib")
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    with open(MODELS_DIR / "routing.json", "w") as f:
        json.dump(routing, f, indent=2)

    print(f"\nSaved classifiers to {MODELS_DIR / 'classifier.joblib'}")
    print(f"Saved metrics to {MODELS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
