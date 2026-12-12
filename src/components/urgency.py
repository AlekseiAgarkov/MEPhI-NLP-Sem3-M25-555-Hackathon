import gzip
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer

from src.components.urgency_rules import (
    HIGH_SIGNALS,
    LABELS,
    SIGNALS,
    priority_evidence,
    rule_priority,
)
from src.data.sentiment_data import normalize_turn
from src.data.urgency_data import URGENCY_DIR, WINDOWS

MODEL_PATH = URGENCY_DIR / "model" / "weights.json.gz"
MODEL_FORMAT = 1


class UrgencyPrediction(TypedDict):
    label: str
    model_scores: dict[str, float]
    evidence: list[str]
    decision_source: str
    n_turns: int


def vectorizer(vocabulary: dict[str, int] | None = None) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=16000,
        sublinear_tf=True,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w[\w']*\b",
        vocabulary=vocabulary,
    )


def feature_text(turns: Sequence[str]) -> str:
    return " __turn__ ".join(turns[-max(WINDOWS) :])


def signal_features(evidence: frozenset[str]) -> list[float]:
    return [float(signal in evidence) for signal in SIGNALS]


def apply_policy(
    label: str, evidence: frozenset[str], *, impact_floor: bool = False
) -> tuple[str, str]:
    if evidence.intersection(HIGH_SIGNALS):
        return "high", "critical_evidence"
    if "confirmed_resolution" in evidence and rule_priority(evidence) == "low":
        return "low", "confirmed_resolution"
    if impact_floor and label == "low" and rule_priority(evidence) == "medium":
        return "medium", "active_impact"
    return label, "model"


class UrgencyClassifier:
    """Load once. Pass only chronological customer turns, or a single message."""

    def __init__(self, path: str | Path = MODEL_PATH):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            model = json.load(file)
        if model["format"] != MODEL_FORMAT or tuple(model["labels"]) != LABELS:
            raise ValueError(f"Unsupported urgency model format in {path}")
        self._tfidf = vectorizer(model["vocabulary"])
        self._tfidf.idf_ = np.asarray(model["idf"])
        self._coefficients = np.asarray(model["coefficients"])
        signals = model["signal_coefficients"]
        self._signal_coefficients = np.asarray(signals) if signals is not None else None
        self._intercept = np.asarray(model["intercept"])
        self._impact_floor = model["impact_floor"]

    def predict(self, customer_turns: str | Sequence[str]) -> UrgencyPrediction:
        if isinstance(customer_turns, str):
            customer_turns = [customer_turns]
        turns = [text for turn in customer_turns if (text := normalize_turn(turn))]
        if not turns:
            raise ValueError("At least one non-empty customer turn is required")

        evidence = priority_evidence(turns)
        vector = self._tfidf.transform([feature_text(turns)])
        logits = self._intercept + (vector @ self._coefficients.T)[0]
        if self._signal_coefficients is not None:
            logits += self._signal_coefficients @ signal_features(evidence)
        probabilities = softmax(logits)
        model_label = LABELS[int(np.argmax(probabilities))]
        label, source = apply_policy(
            model_label, evidence, impact_floor=self._impact_floor
        )
        return {
            "label": label,
            "model_scores": dict(zip(LABELS, map(float, probabilities))),
            "evidence": [signal for signal in SIGNALS if signal in evidence],
            "decision_source": source,
            "n_turns": len(turns),
        }
