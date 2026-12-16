"""Turns per-model eval results into the tables in the README.

Everything here is a pure function of the results rows, so it is unit-tested with fake
data and needs no API keys. A "row" is one model's answer to one eval item:
{id, tier, model, correct, cost_usd, output_tokens, reasoning_tokens, error}.
"""

from __future__ import annotations

from collections import defaultdict

TIERS = ("simple", "medium", "hard")
QUALITY_MARGIN = 0.05  # a model within 5 points of the best accuracy on a tier is "good enough"


def index_rows(rows: list[dict]) -> dict[tuple[str, int], dict]:
    return {(r["model"], r["id"]): r for r in rows}


def models_in(rows: list[dict]) -> list[str]:
    return sorted({r["model"] for r in rows})


def complete_models(rows: list[dict], items: list[dict]) -> list[str]:
    """Models with a result for every item (a strategy can only be replayed on those)."""
    have = index_rows(rows)
    return [m for m in models_in(rows) if all((m, it["id"]) in have for it in items)]


def model_stats(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(bool(r["correct"]) for r in rows)
    cost = sum(float(r["cost_usd"]) for r in rows)
    output = sum(int(r.get("output_tokens") or 0) for r in rows)
    reasoning = sum(int(r.get("reasoning_tokens") or 0) for r in rows)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "errors": sum(1 for r in rows if r.get("error")),
        "cost": cost,
        "cost_per_correct": cost / correct if correct else float("inf"),
        "reasoning_share": reasoning / output if output else 0.0,
    }


def per_model_table(rows: list[dict]) -> dict[str, dict]:
    table = {}
    for model in models_in(rows):
        mine = [r for r in rows if r["model"] == model]
        table[model] = {"all": model_stats(mine)}
        for tier in TIERS:
            table[model][tier] = model_stats([r for r in mine if r["tier"] == tier])
    return table


def choose_tier_order(rows: list[dict], providers: dict[str, str]) -> dict[str, list[str]]:
    """Per tier: models within QUALITY_MARGIN of the best accuracy, cheapest per correct
    answer first; then the rest by accuracy. A model from a second provider is kept in
    second place so a provider outage still has somewhere to fall back to."""
    table = per_model_table(rows)
    order = {}
    for tier in TIERS:
        stats = {m: table[m][tier] for m in table if table[m][tier]["n"]}
        if not stats:
            continue
        best = max(s["accuracy"] for s in stats.values())
        good = sorted((m for m, s in stats.items() if s["accuracy"] >= best - QUALITY_MARGIN),
                      key=lambda m: (stats[m]["cost_per_correct"], -stats[m]["accuracy"]))
        rest = sorted((m for m in stats if m not in good), key=lambda m: -stats[m]["accuracy"])
        ranked = good + rest
        first_provider = providers[ranked[0]]
        other = next((m for m in ranked[1:] if providers[m] != first_provider), None)
        if other is not None and providers[ranked[1]] == first_provider:
            ranked.remove(other)
            ranked.insert(1, other)
        order[tier] = ranked
    return order


def confusion(items: list[dict], predicted: dict[int, str]) -> dict:
    """Expected (human label) vs predicted tier."""
    matrix = {e: {p: 0 for p in TIERS} for e in TIERS}
    for it in items:
        if it["id"] in predicted:
            matrix[it["tier"]][predicted[it["id"]]] += 1
    per_tier = {t: (matrix[t][t] / sum(matrix[t].values()) if sum(matrix[t].values()) else 0.0) for t in TIERS}
    total = sum(sum(row.values()) for row in matrix.values())
    overall = sum(matrix[t][t] for t in TIERS) / total if total else 0.0
    return {"matrix": matrix, "per_tier": per_tier, "overall": overall}


def replay_strategy(items: list[dict], rows: list[dict], pick) -> dict:
    """Cost and accuracy if each item had been sent to the model `pick(item)` chose.
    A model error counts as a wrong answer (no fallback in the replay)."""
    have = index_rows(rows)
    chosen = [have[(pick(it), it["id"])] for it in items]
    return {"accuracy": sum(bool(r["correct"]) for r in chosen) / len(items),
            "cost": sum(float(r["cost_usd"]) for r in chosen),
            "models": dict(_count(r["model"] for r in chosen))}


def _count(values):
    counts = defaultdict(int)
    for v in values:
        counts[v] += 1
    return counts


def strategies(items: list[dict], rows: list[dict], prices: dict, tier_models: dict[str, list[str]],
               routers: dict[str, dict[int, str]]) -> dict[str, dict]:
    """Always-cheapest, always-strongest, each router, and the perfect router (ceiling)."""
    models = complete_models(rows, items)
    if not models:
        return {}
    have = index_rows(rows)

    def list_price(m):
        return prices[m]["input_per_1m"] + prices[m]["output_per_1m"]

    cheapest = min(models, key=list_price)
    table = per_model_table([r for r in rows if r["model"] in models])
    strongest = max(models, key=lambda m: (table[m]["all"]["accuracy"], -table[m]["all"]["cost"]))

    result = {
        f"Always the lowest list price ({cheapest})": replay_strategy(items, rows, lambda it: cheapest),
        f"Always the strongest ({strongest})": replay_strategy(items, rows, lambda it: strongest),
    }
    for name, predicted in routers.items():
        def pick(it, predicted=predicted):
            ranked = [m for m in tier_models.get(predicted[it["id"]], []) if m in models]
            return ranked[0] if ranked else strongest
        if all(it["id"] in predicted for it in items):
            result[name] = replay_strategy(items, rows, pick)

    def perfect(it):
        right = [m for m in models if have[(m, it["id"])]["correct"]]
        pool = right or models
        return min(pool, key=lambda m: float(have[(m, it["id"])]["cost_usd"]))

    result["Perfect router (ceiling)"] = replay_strategy(items, rows, perfect)
    strong = result[f"Always the strongest ({strongest})"]
    for r in result.values():
        r["pct_of_strong_accuracy"] = r["accuracy"] / strong["accuracy"] if strong["accuracy"] else 0.0
        r["pct_of_strong_cost"] = r["cost"] / strong["cost"] if strong["cost"] else 0.0
    return result
