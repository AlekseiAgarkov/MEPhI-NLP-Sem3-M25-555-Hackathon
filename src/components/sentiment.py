import gzip
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.sentiment_data import SENTIMENT_DIR, WINDOWS, normalize_turn

LABELS = ("negative", "neutral", "positive")
MODEL_PATH = SENTIMENT_DIR / "model" / "weights.json.gz"
MODEL_FORMAT = 1

FEATURES = {
    "word": ("word", (1, 2), 1.0),
    "characters": ("char_wb", (3, 5), 0.6),
    "last_word": ("word", (1, 2), 0.8),
}
MODEL_FEATURES = {
    "word_tfidf": ("word",),
    "word_char_tfidf": ("word", "characters"),
    "word_last_tfidf": ("word", "last_word"),
}


class SentimentPrediction(TypedDict):
    label: str
    confidence: float
    scores: dict[str, float]
    n_turns: int


def build_vectorizer(feature: str, vocabulary: dict[str, int] | None = None):
    analyzer, ngram_range, _ = FEATURES[feature]
    options = {"token_pattern": r"(?u)\b\w[\w']*\b"} if analyzer == "word" else {}
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        min_df=2,
        max_features=18000,
        strip_accents="unicode",
        sublinear_tf=True,
        vocabulary=vocabulary,
        **options,
    )


def feature_text(turns: Sequence[str], feature: str) -> str:
    if feature == "last_word":
        return turns[-1]
    return " __turn__ ".join(turns)


class SentimentClassifier:
    """Load once and call predict as a conversation progresses."""

    def __init__(self, path: str | Path = MODEL_PATH):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            model = json.load(file)
        if model["format"] != MODEL_FORMAT or tuple(model["labels"]) != LABELS:
            raise ValueError(f"Unsupported sentiment model format in {path}")
        self._features = []
        for feature in model["features"]:
            name = feature["name"]
            vectorizer = build_vectorizer(name, feature["vocabulary"])
            vectorizer.idf_ = np.array(feature["idf"])
            self._features.append((name, vectorizer, np.array(feature["coefficients"])))
        self._intercept = np.array(model["intercept"])

    def predict(self, customer_turns: str | Sequence[str]) -> SentimentPrediction:
        """Return the label and uncalibrated scores using the latest 1–10 client turns."""
        if isinstance(customer_turns, str):
            customer_turns = [customer_turns]
        turns = [text for turn in customer_turns if (text := normalize_turn(turn))]
        turns = turns[-max(WINDOWS) :]
        if not turns:
            raise ValueError("At least one non-empty customer turn is required")

        logits = self._intercept.copy()
        for name, vectorizer, coefficients in self._features:
            vector = vectorizer.transform([feature_text(turns, name)])
            logits += (vector @ coefficients.T)[0] * FEATURES[name][2]
        probabilities = softmax(logits)
        index = int(np.argmax(probabilities))
        return {
            "label": LABELS[index],
            "confidence": float(probabilities[index]),
            "scores": dict(zip(LABELS, map(float, probabilities))),
            "n_turns": len(turns),
        }
