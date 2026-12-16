# TokenSaver · cost-aware LLM gateway

![tests](https://github.com/Anjalik112/llm-cost-gateway/actions/workflows/tests.yml/badge.svg)

One API in front of several LLM providers (Groq and Gemini). Each prompt goes to the cheapest model that is likely to get it right. If that provider fails, the gateway falls back to another provider. It also caches repeated prompts, enforces a daily budget and logs tokens (reasoning tokens included), cost and latency for every call.

- **Try it:** [anjalik112.github.io/#lab-gateway](https://anjalik112.github.io/#lab-gateway). Ask the same prompt twice: the second answer comes from the Redis cache at $0.
- **API:** a free Hugging Face Space ([askulkarniii/llm-cost-gateway](https://huggingface.co/spaces/askulkarniii/llm-cost-gateway)) with Upstash Redis for the cache. If Redis is unreachable, the gateway uses an in-memory cache with the same 24-hour TTL instead of failing.

## Results

I asked 4 models the same 120 questions, and the code graded every answer. Then I replayed each routing strategy over those same answers ([evals/report.md](evals/report.md)).

| Strategy | Accuracy | Cost | Cost vs always-120B |
| --- | --- | --- | --- |
| Always gpt-oss-120b (strongest) | 97% (116/120) | $0.0214 | 100% |
| Always gpt-oss-20b | 88% (105/120) | $0.0124 | 58% |
| Keyword router (the original rules) | 68% | $0.0097 | 45% |
| **Learned router** (MiniLM + logistic regression, 5-fold CV) | **92% (110/120)** | **$0.0122** | **57%** |
| Perfect router (ceiling: cheapest model that was right) | 98% | $0.0095 | 44% |

**What this shows, and what it doesn't**

- The learned router keeps 95% of the strongest model's accuracy at 57% of its cost. The 95% bootstrap interval for the cost is 48–66% of always-120B. The router's predictions are out-of-fold: each prompt was routed by a model that never saw it.
- It loses 6 answers to always-120B (7 lost, 1 gained; McNemar p = 0.07).
- Against simply always using gpt-oss-20b, it gets 5 more right at the same cost (12 vs 7 discordant), but that difference is **not significant** (p = 0.36). On this data, "always use the 20B model" is a strong, simple baseline.
- The keyword router got worse once the tier order was chosen from data: it labels 95 of 120 prompts "simple", which now goes to the cheapest model. Its routing accuracy is 26%.
- The perfect router (98% at 44%) shows how much routing could still save. The learned router predicts the right tier for only 62% of prompts, so there is a lot of room between it and the ceiling.
- The tier order was chosen from the same 120 results that it is scored on, so the router rows are somewhat optimistic. Treat this as a first measurement on a small set, not a benchmark.
- **A confound to know about:** each tier comes from a different benchmark (simple = BIG-bench general knowledge, medium = GSM8K maths, hard = logical deduction and CRUXEval code). So the router can partly learn *which benchmark a prompt looks like* rather than *how hard it is*. A fair next test is a mixed set where easy and hard prompts come from the same source, for example easy and hard GSM8K problems.

**Per model**

| Model | Overall | Simple | Medium | Hard | Cost | Reasoning share of output tokens |
| --- | --- | --- | --- | --- | --- | --- |
| openai/gpt-oss-120b (Groq) | 97% | 97% | 95% | 98% | $0.0214 | 95% |
| openai/gpt-oss-20b (Groq) | 88% | 93% | 95% | 78% | $0.0124 | 96% |
| gemini-3.5-flash-lite | 62% | 97% | 50% | 50% | $0.0064 | 0% |
| gemini-3.6-flash | only 20/120 answered (free-tier daily quota), left out of all comparisons | | | | | |

About 95% of the gpt-oss models' output tokens are hidden reasoning. Counting only the visible answer would understate their output-token cost by roughly 20×, so every cost here includes reasoning tokens.

## How it works

```
prompt ─► router ─► tier (simple / medium / hard) ─► first model in that tier's order
                                                    └─ on a provider error: next model (other provider)
         cache (Redis, key = normalised prompt + system prompt)   daily budget   per-call log
```

- **Router** (`app/router.py`, `app/learned_router.py`): MiniLM sentence embeddings (fastembed, ONNX) plus logistic regression. It is trained on **outcome labels**: for each prompt, the cheapest tier whose model actually got it right. The keyword rules are kept as the baseline and as the fallback when no trained model is present. `ROUTER=keyword` switches back to them.
- **Tier order** (`app/tier_models.json`, written by `python -m evals.run_evals order`): for each tier, the models within 5 points of the best accuracy, cheapest per correct answer first. A model from a second provider is kept in second place for fallback.
- **Cache** (`app/cache.py`): the key is the normalised prompt plus the system prompt, so the same question with a different system prompt is not served the wrong answer. `/cache/stats` reports hits and misses.
- **Budget and logs:** `DAILY_BUDGET_USD` (default $0.01 on the demo); `/costs` gives spend by model.

## The eval

- `evals/dataset.json`: 120 prompts, built with seed 42 from public benchmarks.
  - simple: 30 BIG-bench general-knowledge questions
  - medium: 40 GSM8K maths problems
  - hard: 25 BIG-bench logical-deduction (7 objects) and 25 CRUXEval Python output prediction
- `evals/grading.py`: code grading by answer type (choice, number, letter, Python value). No LLM judge.
- `evals/run_evals.py`: runs the models, resuming where it stopped, with retries and a stop at a free-tier daily limit. `report` prints the tables; `order` writes the tier order.
- `evals/train_router.py`: trains the router and writes `app/router_model.json`, plus `evals/router_cv.json` with the 5-fold out-of-fold predictions.

```bash
python -m evals.run_evals openai/gpt-oss-20b openai/gpt-oss-120b gemini-3.5-flash-lite
python -m evals.run_evals order
python -m evals.train_router
python -m evals.run_evals report
```

One known noisy label: BIG-bench item 6 expects "red" for a question every model answered "pink". It is kept as published.

## Run it

Python 3.13 (what the Dockerfile uses), with `GROQ_API_KEY` and `GEMINI_API_KEY` in `.env` (`REDIS_URL` is optional).

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload          # POST /chat, GET /health, /costs, /cache/stats
pip install -r requirements-dev.txt && pytest -q
```

A `Dockerfile` is included.
