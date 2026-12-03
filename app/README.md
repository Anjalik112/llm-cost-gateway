---
title: Cost-Aware LLM Gateway
emoji: 💸
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.10"
app_file: space_app.py
pinned: false
license: mit
short_description: Routes prompts to the cheapest capable LLM with fallback
---

Cost-aware LLM gateway in front of Groq and Gemini: tiered routing, provider fallback,
response cache, daily budget, and per-call cost logging.

- `POST /chat` with `{"prompt": "..."}` · `GET /costs` · `GET /health` · `/docs`

Secrets: `GROQ_API_KEY` (required), `GEMINI_API_KEY` (optional; without it, Gemini routes fall back to Groq).
Variables: `DAILY_BUDGET_USD` (default 0.01), `ALLOWED_ORIGINS`, `REDIS_URL` (optional; without Redis the cache is skipped).
