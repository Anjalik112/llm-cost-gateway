import pytest

from evals.analysis import choose_tier_order, confusion, per_model_table, strategies

PRICES = {
    "cheap": {"provider": "a", "input_per_1m": 0.1, "output_per_1m": 0.1},
    "mid": {"provider": "b", "input_per_1m": 0.5, "output_per_1m": 0.5},
    "strong": {"provider": "a", "input_per_1m": 1.0, "output_per_1m": 1.0},
}
ITEMS = [{"id": i, "tier": t} for i, t in enumerate(["simple"] * 4 + ["hard"] * 4, start=1)]


def row(model, item, correct, cost):
    return {"id": item["id"], "tier": item["tier"], "model": model, "correct": correct,
            "cost_usd": cost, "output_tokens": 100, "reasoning_tokens": 40, "error": ""}


# cheap: right on simple, wrong on hard. strong: right on everything. mid: right on simple only.
ROWS = ([row("cheap", it, it["tier"] == "simple", 1.0) for it in ITEMS]
        + [row("mid", it, it["tier"] == "simple", 3.0) for it in ITEMS]
        + [row("strong", it, True, 10.0) for it in ITEMS])
TIERS_ORDER = {"simple": ["cheap", "mid", "strong"], "medium": ["strong"], "hard": ["strong", "mid"]}


def test_cost_per_correct_and_reasoning_share():
    table = per_model_table(ROWS)
    assert table["cheap"]["all"]["accuracy"] == 0.5
    assert table["cheap"]["all"]["cost_per_correct"] == pytest.approx(8.0 / 4)
    assert table["strong"]["hard"]["accuracy"] == 1.0
    assert table["cheap"]["all"]["reasoning_share"] == pytest.approx(0.4)


def test_tier_order_prefers_cheapest_good_model_and_keeps_a_second_provider():
    order = choose_tier_order(ROWS, {m: p["provider"] for m, p in PRICES.items()})
    assert order["simple"][0] == "cheap"
    assert order["simple"][1] == "mid"  # different provider kept second for fallback
    assert order["hard"][0] == "strong"


def test_confusion_matrix():
    predicted = {1: "simple", 2: "simple", 3: "hard", 4: "simple", 5: "hard", 6: "hard", 7: "simple", 8: "hard"}
    c = confusion(ITEMS, predicted)
    assert c["matrix"]["simple"]["hard"] == 1
    assert c["per_tier"]["simple"] == 0.75
    assert c["overall"] == 0.75


def test_strategies_include_ceiling_and_compare_to_strongest():
    perfect_labels = {it["id"]: it["tier"] for it in ITEMS}
    result = strategies(ITEMS, ROWS, PRICES, TIERS_ORDER, {"Learned router": perfect_labels})

    cheapest = result["Always the lowest list price (cheap)"]
    strongest = result["Always the strongest (strong)"]
    router = result["Learned router"]
    ceiling = result["Perfect router (ceiling)"]

    assert cheapest["accuracy"] == 0.5 and strongest["accuracy"] == 1.0
    assert router["accuracy"] == 1.0 and router["cost"] == pytest.approx(4 * 1.0 + 4 * 10.0)
    assert router["pct_of_strong_cost"] == pytest.approx(44 / 80)
    assert ceiling["cost"] <= router["cost"] and ceiling["accuracy"] == 1.0
