"""Compact deployment classifier that reuses the RAG embedding model."""

import json
from pathlib import Path

import joblib
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT / "models" / "intent_classifier_lite"


class IntentClassifier:
    """Classify intents with a small calibrated SVM over shared text embeddings."""

    def __init__(self, model_dir=MODEL_DIR, confidence_threshold=0.45, embedder=None):
        if embedder is None:
            raise ValueError("The RAG embedder must be shared with the intent classifier.")

        model_path = Path(model_dir) / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Deployment intent model not found: {model_path}")

        self.embedder = embedder
        self.model = joblib.load(model_path)
        self.confidence_threshold = confidence_threshold
        self.id2label = {
            index: label for index, label in enumerate(self.model.classes_)
        }

    def predict(self, text, top_k=3):
        vector = self.embedder.encode(
            [f"query: {str(text).strip()}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        probabilities = self.model.predict_proba(vector)[0]
        ranked_indices = np.argsort(probabilities)[::-1]
        best_idx = int(ranked_indices[0])
        best_intent = self.id2label[best_idx]
        best_confidence = float(probabilities[best_idx])

        top_candidates = [
            {
                "intent": self.id2label[int(index)],
                "confidence": round(float(probabilities[int(index)]), 4),
            }
            for index in ranked_indices[:top_k]
        ]

        return {
            "intent": best_intent,
            "confidence": round(best_confidence, 4),
            "low_confidence": best_confidence < self.confidence_threshold,
            "top_candidates": top_candidates,
        }


def train_deployment_model(
    train_path=PROJECT / "data" / "datasets" / "intents_train.csv",
    test_path=PROJECT / "data" / "datasets" / "intents_test.csv",
    output_dir=MODEL_DIR,
):
    import pandas as pd
    from sentence_transformers import SentenceTransformer
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import LinearSVC

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    encoder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
    train_vectors = encoder.encode(
        [f"query: {text}" for text in train["text"]],
        normalize_embeddings=True,
    )
    test_vectors = encoder.encode(
        [f"query: {text}" for text in test["text"]],
        normalize_embeddings=True,
    )

    model = CalibratedClassifierCV(
        LinearSVC(C=10),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=42),
    )
    model.fit(train_vectors, train["intent"])
    predictions = model.predict(test_vectors)
    metrics = {
        "classifier": "Calibrated LinearSVC over multilingual-e5-small embeddings",
        "train_examples": len(train),
        "test_examples": len(test),
        "accuracy": round(float(accuracy_score(test["intent"], predictions)), 4),
        "macro_f1": round(float(f1_score(test["intent"], predictions, average="macro")), 4),
        "base_transformer_accuracy": 0.8542,
        "base_transformer_macro_f1": 0.8574,
        "test_note": "Metrics use the existing 48-example test set.",
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib", compress=3)
    (output_dir / "eval_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics
