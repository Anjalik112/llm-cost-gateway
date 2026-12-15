import json

from app.cache import ResponseCache
from app.config import DEFAULT_TIER_MODELS, load_tier_models


def make_cache(system_prompt="be brief"):
    return ResponseCache("not-a-redis-url", system_prompt=system_prompt)  # memory backend


def test_case_and_spacing_do_not_change_the_key():
    cache = make_cache()
    assert cache.make_key("  What is an API? ") == cache.make_key("what is   an api?")


def test_system_prompt_is_part_of_the_key():
    assert make_cache("be brief").make_key("hi") != make_cache("be detailed").make_key("hi")


def test_hit_rate_is_counted():
    cache = make_cache()
    assert cache.get("What is an API?") is None
    cache.set("What is an API?", {"answer": "x"})
    assert cache.get("what is an API?") == {"answer": "x"}
    stats = cache.stats()
    assert (stats["hits"], stats["misses"], stats["hit_rate"]) == (1, 1, 0.5)


def test_tier_order_file_is_used_when_valid(tmp_path):
    path = tmp_path / "tier_models.json"
    order = {"simple": ["gemini-3.5-flash-lite"], "medium": ["openai/gpt-oss-20b"], "hard": ["openai/gpt-oss-120b"]}
    path.write_text(json.dumps({"tiers": order}))
    assert load_tier_models(path) == order


def test_missing_or_broken_tier_order_falls_back_to_defaults(tmp_path):
    assert load_tier_models(tmp_path / "missing.json") == DEFAULT_TIER_MODELS
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"tiers": {"simple": ["no-such-model"]}}))
    assert load_tier_models(path) == DEFAULT_TIER_MODELS
