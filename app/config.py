import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DAILY_BUDGET_USD = float(os.getenv("DAILY_BUDGET_USD", "0.01"))

# Prices in USD per 1 million tokens.
# Sources: console.groq.com/docs/models, ai.google.dev/pricing (checked 2026-11-20)
# gemini-3.6-flash doubles on 2027-01-01: input 1.50, output 7.50
MODEL_PRICES = {
    "openai/gpt-oss-20b": {"provider": "groq", "input_per_1m": 0.075, "output_per_1m": 0.30},
    "openai/gpt-oss-120b": {"provider": "groq", "input_per_1m": 0.15, "output_per_1m": 0.60},
    "gemini-3.5-flash-lite": {"provider": "gemini", "input_per_1m": 0.30, "output_per_1m": 2.50},
    "gemini-3.6-flash": {"provider": "gemini", "input_per_1m": 0.75, "output_per_1m": 3.75},
}

# Order matters: the first model is tried first, the next ones are fallbacks.
# These are the hand-picked defaults. `python -m evals.run_evals order` replaces them with
# an order chosen from the eval results (cost per correct answer, reasoning tokens
# included) and saves it to app/tier_models.json, which is loaded below when it exists.
DEFAULT_TIER_MODELS = {
    "simple": ["openai/gpt-oss-20b", "gemini-3.5-flash-lite"],
    "medium": ["openai/gpt-oss-120b", "gemini-3.5-flash-lite"],
    "hard": ["gemini-3.6-flash", "openai/gpt-oss-120b"],
}
TIER_MODELS_PATH = Path(__file__).with_name("tier_models.json")


def load_tier_models(path: Path = TIER_MODELS_PATH) -> dict[str, list[str]]:
    if not path.exists():
        return DEFAULT_TIER_MODELS
    tiers = json.loads(path.read_text(encoding="utf-8"))["tiers"]
    known = {t: [m for m in models if m in MODEL_PRICES] for t, models in tiers.items()}
    if set(known) != set(DEFAULT_TIER_MODELS) or not all(known.values()):
        return DEFAULT_TIER_MODELS
    return known


TIER_MODELS = load_tier_models()

# Sent with every request so short prompts don't get answers in a random language or LaTeX.
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "Reply in the same language as the user's message; if unsure, reply in English. "
    "Be concise and use plain text, without LaTeX.",
)
