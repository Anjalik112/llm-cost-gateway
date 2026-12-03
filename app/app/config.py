import os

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
TIER_MODELS = {
    "simple": ["openai/gpt-oss-20b", "gemini-3.5-flash-lite"],
    "medium": ["openai/gpt-oss-120b", "gemini-3.5-flash-lite"],
    "hard": ["gemini-3.6-flash", "openai/gpt-oss-120b"],
}

# Sent with every request so short prompts don't get answers in a random language or LaTeX.
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "Reply in the same language as the user's message; if unsure, reply in English. "
    "Be concise and use plain text, without LaTeX.",
)
