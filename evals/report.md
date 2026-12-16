# TokenSaver eval report

120 prompts (30 simple, 40 medium, 50 hard).

## Models

| Model | Answered | Overall | Simple | Medium | Hard | Errors | Total cost | Cost per correct | Reasoning share of output |
|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | 120/120 | 62% | 97% | 50% | 50% | 0 | $0.00644 | $0.00009 | 0% |
| gemini-3.6-flash | 20/120 (incomplete) | 95% | 95% | 0% | 0% | 0 | $0.01398 | $0.00074 | 99% |
| openai/gpt-oss-120b | 120/120 | 97% | 97% | 95% | 98% | 0 | $0.02136 | $0.00018 | 95% |
| openai/gpt-oss-20b | 120/120 | 88% | 93% | 95% | 78% | 0 | $0.01237 | $0.00012 | 96% |

## Routing accuracy (expected tier vs predicted)

Expected = the dataset's tier for the keyword router; for the learned router, the labels it was trained on (outcome labels: the cheapest tier whose model got the prompt right).

**Keyword router (baseline)**: 26% overall · simple 100% · medium 0% · hard 2%

| expected ↓ / predicted → | simple | medium | hard |
|---|---|---|---|
| simple | 30 | 0 | 0 |
| medium | 39 | 0 | 1 |
| hard | 26 | 23 | 1 |

**Learned router (MiniLM + LR, outcome labels, 5-fold CV)**: 62% overall · simple 59% · medium 63% · hard 82%

| expected ↓ / predicted → | simple | medium | hard |
|---|---|---|---|
| simple | 44 | 20 | 10 |
| medium | 7 | 22 | 6 |
| hard | 1 | 1 | 9 |

## Strategies (replayed over the same answers; models: gemini-3.5-flash-lite, openai/gpt-oss-120b, openai/gpt-oss-20b)

| Strategy | Accuracy | Total cost | Accuracy vs strongest | Cost vs strongest |
|---|---|---|---|---|
| Always the lowest list price (openai/gpt-oss-20b) | 88% | $0.01237 | 91% | 58% |
| Always the strongest (openai/gpt-oss-120b) | 97% | $0.02136 | 100% | 100% |
| Keyword router (baseline) | 68% | $0.00970 | 71% | 45% |
| Learned router (MiniLM + LR, outcome labels, 5-fold CV) | 92% | $0.01224 | 95% | 57% |
| Perfect router (ceiling) | 98% | $0.00948 | 101% | 44% |

**Headline:** the learned router reaches 95% of the strongest model's accuracy at 57% of its cost.

Tier order used: simple: gemini-3.5-flash-lite → openai/gpt-oss-20b → openai/gpt-oss-120b; medium: openai/gpt-oss-20b → gemini-3.5-flash-lite → openai/gpt-oss-120b; hard: openai/gpt-oss-120b → gemini-3.5-flash-lite → openai/gpt-oss-20b
