# Cost-Aware LLM Gateway

![tests](https://github.com/Anjalik112/llm-cost-gateway/actions/workflows/tests.yml/badge.svg)

One API in front of several LLM providers: routes each prompt to the cheapest model that is good enough, falls back across providers, caches repeated prompts, enforces a daily budget, and logs tokens, cost and latency for every call.

Full documentation coming soon.

## Live demo

- **Try it:** [anjalik112.github.io/#lab-gateway](https://anjalik112.github.io/#lab-gateway). Ask the same prompt twice: the second answer comes from the Redis cache at $0.
- **API:** runs on a free Hugging Face Space ([askulkarniii/llm-cost-gateway](https://huggingface.co/spaces/askulkarniii/llm-cost-gateway)), with Upstash Redis for the response cache.
- If Redis can't be reached, the gateway falls back to an in-memory cache with the same 24h TTL instead of failing.
