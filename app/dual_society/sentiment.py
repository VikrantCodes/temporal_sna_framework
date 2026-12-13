"""Small transparent offline lexicon baseline. Not a clinical or validated affect model."""
from __future__ import annotations
import re
from typing import Iterable

POSITIVE = {
    "good", "better", "best", "benefit", "benefits", "hope", "help", "helpful", "improve", "improved",
    "positive", "success", "successful", "support", "supported", "safe", "safety", "trust", "trusted",
    "fair", "fairness", "welcome", "progress", "effective", "agree", "clear", "growth", "reliable", "calm",
}
NEGATIVE = {
    "bad", "worse", "worst", "harm", "harmful", "risk", "risks", "danger", "dangerous", "fail", "failed",
    "negative", "crisis", "fear", "angry", "anger", "hate", "unsafe", "misinformation", "false", "fraud",
    "unfair", "unfairness", "threat", "threaten", "concern", "concerns", "problem", "problems", "crash",
}
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]{1,30}")

def score_text(text: str | None) -> float | None:
    if not text:
        return None
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    if not tokens:
        return None
    # bounded valence; lexicon coverage is deliberately exposed rather than implied comprehensive.
    p = sum(t in POSITIVE for t in tokens)
    n = sum(t in NEGATIVE for t in tokens)
    return max(-1.0, min(1.0, (p - n) / max(1, len(tokens))))

def summarize_sentiment(scores: Iterable[float | None]) -> dict:
    values = [float(x) for x in scores if x is not None]
    if not values:
        return {"sentiment_available": False, "sentiment_method": "offline_lexicon_v1", "sentiment_n": 0,
                "sentiment_mean": None, "sentiment_sd": None, "positive_ratio": None, "negative_ratio": None}
    n = len(values)
    mean = sum(values) / n
    sd = (sum((x - mean) ** 2 for x in values) / n) ** 0.5
    return {
        "sentiment_available": True, "sentiment_method": "offline_lexicon_v1", "sentiment_n": n,
        "sentiment_mean": mean, "sentiment_sd": sd,
        "positive_ratio": sum(x > 0 for x in values) / n,
        "negative_ratio": sum(x < 0 for x in values) / n,
    }
