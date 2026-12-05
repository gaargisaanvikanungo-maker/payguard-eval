from abc import ABC, abstractmethod
import json
import os
from pathlib import Path
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models import EvalConfig

VALID_CATEGORIES = (
    "card_declined",
    "fraud_alert",
    "billing_refund",
    "account_access",
)


class BaseTicketClassifier(ABC):
    """Abstract base class so local ML and LLM classifiers share one interface."""

    @abstractmethod
    def predict(self, text: str) -> Tuple[str, float]:
        """Return (predicted_category, confidence_score)."""


class SklearnTicketClassifier(BaseTicketClassifier):
    """TF-IDF + LogisticRegression classifier trained on local labeled tickets."""

    def __init__(self, config: EvalConfig, train_path: Path) -> None:
        self.config = config
        with open(train_path, "r", encoding="utf-8") as f:
            rows = json.load(f)

        texts: List[str] = [row["text"] for row in rows]
        labels: List[str] = [row["category"] for row in rows]

        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, config.ngram_max),
                        max_features=config.max_features,
                        lowercase=True,
                        stop_words="english",
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=config.regularization_c,
                        max_iter=500,
                        random_state=42,
                    ),
                ),
            ]
        )
        self.pipeline.fit(texts, labels)

    def predict(self, text: str) -> Tuple[str, float]:
        probs = self.pipeline.predict_proba([text])[0]
        best_idx = int(probs.argmax())
        category = str(self.pipeline.classes_[best_idx])
        return category, round(float(probs[best_idx]), 4)


class OpenAITicketClassifier(BaseTicketClassifier):
    """Optional LLM classifier using OpenAI-compatible API key from environment."""

    def __init__(self, config: EvalConfig) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is required for provider='openai'."
            )
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model_name = config.model_name
        self.system_prompt = config.system_prompt or (
            "Classify the payment support ticket into exactly one category from: "
            "card_declined, fraud_alert, billing_refund, account_access. "
            'Respond ONLY with JSON: {"category": "...", "confidence": 0.0-1.0}.'
        )

    def predict(self, text: str) -> Tuple[str, float]:
        response = self.client.chat.completions.create(
            model=self.model_name,
            temperature=0,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": text},
            ],
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        parsed = json.loads(raw)
        category = parsed.get("category", "card_declined")
        if category not in VALID_CATEGORIES:
            category = "card_declined"
        confidence = float(parsed.get("confidence", 0.5))
        return category, round(max(0.0, min(1.0, confidence)), 4)


def build_classifier(config: EvalConfig, train_path: Path) -> BaseTicketClassifier:
    """Factory function selecting the configured classifier implementation."""
    if config.provider == "openai":
        return OpenAITicketClassifier(config)
    return SklearnTicketClassifier(config, train_path)
