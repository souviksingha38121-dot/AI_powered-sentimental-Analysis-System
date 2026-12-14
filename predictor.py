"""Inference helpers used by the Streamlit app (no Streamlit import, so they are easy to test)."""
import json
from pathlib import Path

import joblib

import text_utils  # noqa: F401  (the saved pipeline references text_utils.clean_text)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "sentiment_pipeline.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"

LOW_CONFIDENCE = 0.60   # below this the app warns that the prediction is uncertain


def load_pipeline(path=MODEL_PATH):
    """Load the serialised scikit-learn pipeline (vectoriser + classifier)."""
    return joblib.load(path)


def load_metrics(path=METRICS_PATH):
    """Load the evaluation summary written by the notebook / train.py (None if missing)."""
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def predict_sentiment(pipeline, text):
    """Return (label, confidence, {class: probability}) for one raw review string."""
    probs = pipeline.predict_proba([text])[0]
    scores = {str(c): float(p) for c, p in zip(pipeline.classes_, probs)}
    label = max(scores, key=scores.get)
    return label, scores[label], scores
