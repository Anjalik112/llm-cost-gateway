import json
from pathlib import Path

import pytest

from app.providers.base import LLMResponse
from evals import run_evals

ITEMS = json.loads((Path(__file__).parents[1] / "evals" / "dataset.json").read_text(encoding="utf-8"))


class ScriptedProvider:
    """Answers correctly on simple and medium items, wrongly on hard ones."""
    name = "groq"

    def generate(self, prompt, model):
        item = next(it for it in ITEMS if prompt.startswith(it["question"]))
        text = item["answer"] if item["tier"] != "hard" else "no idea"
        return LLMResponse(text=text, input_tokens=100, output_tokens=50, model=model,
                           provider="groq", reasoning_tokens=20)


def test_daily_limit_is_detected_and_rate_limit_wait_is_parsed():
    with pytest.raises(run_evals.DailyLimitReached):
        run_evals._retry_wait(Exception("Rate limit reached on tokens per day (TPD)"), 1)
    assert run_evals._retry_wait(Exception("Please try again in 1m2.5s"), 1) == pytest.approx(64.5)


def test_run_report_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(run_evals, "PAUSE_SECONDS", 0)
    monkeypatch.setattr(run_evals, "CV_PATH", tmp_path / "missing.json")
    rows = []
    for model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        rows += run_evals.run_model(ScriptedProvider(), model, ITEMS, set(), lambda r: None)
    path = tmp_path / "results.csv"
    run_evals.save_csv(rows, path)
    rows = run_evals.load_csv(path)

    assert len(rows) == 2 * len(ITEMS)
    assert sum(r["correct"] for r in rows) == 2 * 70  # 30 simple + 40 medium right per model
    report = run_evals.build_report(rows, ITEMS, run_evals.TIER_MODELS)
    assert "Keyword router (baseline)" in report
    assert "Perfect router (ceiling)" in report
    assert "Headline" in report


def test_incomplete_models_are_marked_and_left_out_of_strategies(tmp_path, monkeypatch):
    monkeypatch.setattr(run_evals, "PAUSE_SECONDS", 0)
    monkeypatch.setattr(run_evals, "CV_PATH", tmp_path / "missing.json")
    rows = run_evals.run_model(ScriptedProvider(), "openai/gpt-oss-20b", ITEMS, set(), lambda r: None)
    rows += run_evals.run_model(ScriptedProvider(), "openai/gpt-oss-120b", ITEMS[:20], set(), lambda r: None)

    report = run_evals.build_report(rows, ITEMS, run_evals.TIER_MODELS)

    assert "20/120 (incomplete)" in report
    assert "needs at least two models" in report
