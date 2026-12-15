import logging
import os
import time
from dataclasses import dataclass, field

from app.config import MODEL_PRICES, TIER_MODELS
from app.pricing import calculate_cost
from app.providers.base import BaseProvider, LLMResponse
from app.providers.gemini_provider import GeminiProvider
from app.providers.groq_provider import GroqProvider

logger = logging.getLogger(__name__)

HARD_KEYWORDS = ["code", "debug", "analyse", "analyze", "step by step", "prove", "architecture", "compare"]
MEDIUM_KEYWORDS = ["summarise", "summarize", "explain in detail", "rewrite", "list"]


def keyword_classify(prompt: str) -> str:
    """The original rule-based classifier, kept as the baseline in the eval results."""
    text = prompt.lower()
    if len(prompt) > 2000 or any(word in text for word in HARD_KEYWORDS):
        return "hard"
    if len(prompt) > 500 or any(word in text for word in MEDIUM_KEYWORDS):
        return "medium"
    return "simple"


classify = keyword_classify  # backwards-compatible name


@dataclass
class Classification:
    tier: str
    method: str  # "learned" or "keyword"
    confidence: float | None = None


class KeywordClassifier:
    method = "keyword"

    def classify(self, prompt: str) -> Classification:
        return Classification(keyword_classify(prompt), self.method)


class LearnedTierClassifier:
    """MiniLM + logistic regression (app/learned_router.py), with the keyword rules as a safety net."""

    method = "learned"

    def __init__(self, model=None):
        self._model = model
        self._failed = False

    def _get_model(self):
        if self._model is None and not self._failed:
            try:
                from app.learned_router import LearnedClassifier

                self._model = LearnedClassifier.load()
            except Exception as exc:  # missing weights, no network for the first download, ...
                logger.warning("learned router unavailable, using keyword rules: %s", exc)
                self._failed = True
        return self._model

    def classify(self, prompt: str) -> Classification:
        model = self._get_model()
        if model is None:
            return Classification(keyword_classify(prompt), "keyword")
        tier, confidence = model.predict(prompt)
        return Classification(tier, self.method, round(confidence, 3))


def default_classifier():
    """ROUTER=keyword | learned (default: learned when app/router_model.json exists)."""
    from app.learned_router import MODEL_PATH

    choice = os.getenv("ROUTER", "auto").lower()
    if choice == "keyword" or (choice == "auto" and not MODEL_PATH.exists()):
        return KeywordClassifier()
    return LearnedTierClassifier()


@dataclass
class RouteResult:
    response: LLMResponse
    tier: str
    cost_usd: float
    latency_ms: int
    failed_attempts: list[str] = field(default_factory=list)
    router: str = "keyword"
    router_confidence: float | None = None


class AllProvidersFailed(Exception):
    pass


class Router:
    def __init__(self, providers: dict[str, BaseProvider] | None = None, classifier=None):
        self.classifier = classifier if classifier is not None else default_classifier()
        if providers is None:
            providers = {}
            # A provider whose API key is missing is skipped instead of crashing the server.
            for name, cls in (("groq", GroqProvider), ("gemini", GeminiProvider)):
                try:
                    providers[name] = cls()
                except ValueError:
                    pass
        self.providers = providers

    def route(self, prompt: str) -> RouteResult:
        decision = self.classifier.classify(prompt)
        tier = decision.tier
        failed_attempts = []

        for model in TIER_MODELS[tier]:
            provider = self.providers.get(MODEL_PRICES[model]["provider"])
            if provider is None:
                failed_attempts.append(f"{model}: provider not configured (missing API key)")
                continue
            start = time.perf_counter()
            try:
                response = provider.generate(prompt, model)
                if not (response.text or "").strip():
                    # reasoning models sometimes return an empty answer; treat it as a failure
                    raise ValueError("empty answer")
            except Exception as error:
                failed_attempts.append(f"{model}: {type(error).__name__}: {error}")
                continue

            latency_ms = int((time.perf_counter() - start) * 1000)
            cost = calculate_cost(model, response.input_tokens, response.output_tokens)
            return RouteResult(
                response, tier, cost, latency_ms, failed_attempts, decision.method, decision.confidence
            )

        raise AllProvidersFailed(f"All models failed for tier '{tier}': {failed_attempts}")