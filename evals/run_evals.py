"""Runs every model on the eval set, then scores the models and the router.

    python -m evals.run_evals                 run all models (resumes: done answers are kept)
    python -m evals.run_evals MODEL [MODEL]   run only these models
    python -m evals.run_evals report          print the tables and save evals/report.md
    python -m evals.run_evals order           choose each tier's model order from the results
                                              and save it to app/tier_models.json

Each model answers every prompt once, so routers are compared by replaying their choices
over the same recorded answers: no extra API calls, and every strategy sees identical
answers. The cost of an answer includes its reasoning tokens (billed as output tokens).
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path

from app.config import MODEL_PRICES, TIER_MODELS, TIER_MODELS_PATH, load_tier_models
from app.pricing import calculate_cost
from app.router import keyword_classify
from evals.analysis import (
    TIERS,
    choose_tier_order,
    complete_models,
    confusion,
    per_model_table,
    strategies,
)
from evals.grading import is_correct

EVAL_DIR = Path(__file__).parent
DATASET_PATH = EVAL_DIR / "dataset.json"
RESULTS_PATH = EVAL_DIR / "results.csv"
REPORT_PATH = EVAL_DIR / "report.md"
CV_PATH = EVAL_DIR / "router_cv.json"
INSTRUCTION = "\n\nGive only the final answer, with no explanation."
PAUSE_SECONDS = 2
MAX_ATTEMPTS = 4
FIELDS = ["id", "tier", "model", "answer", "correct", "input_tokens", "output_tokens",
          "reasoning_tokens", "cost_usd", "latency_ms", "error"]


class EmptyAnswer(Exception):
    pass


class DailyLimitReached(Exception):
    pass


def _retry_wait(error: Exception, attempt: int) -> float:
    text = str(error)
    if re.search(r"per day|tokens per day|requests per day|\bTPD\b|\bRPD\b|daily", text, re.IGNORECASE):
        raise DailyLimitReached(text[:200]) from error
    match = re.search(r"(?:try again|retry) in (?:(\d+)m)?([\d.]+)s", text, re.IGNORECASE)
    if match:
        return int(match.group(1) or 0) * 60 + float(match.group(2)) + 2
    return 15 * attempt


def call_with_retry(provider, prompt: str, model: str):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = provider.generate(prompt, model)
            if not (response.text or "").strip():
                raise EmptyAnswer("model returned an empty answer")
            return response
        except DailyLimitReached:
            raise
        except Exception as e:
            if attempt == MAX_ATTEMPTS:
                raise
            wait = _retry_wait(e, attempt)
            print(f"    retry {attempt} after {type(e).__name__}: {str(e)[:80]} (waiting {wait:.0f}s)")
            time.sleep(wait)


def run_model(provider, model: str, items: list[dict], done: set[int], save) -> list[dict]:
    rows = []
    for item in items:
        if item["id"] in done:
            continue
        start = time.perf_counter()
        try:
            response = call_with_retry(provider, item["question"] + INSTRUCTION, model)
        except DailyLimitReached as e:
            print(f"  daily limit reached for {model}: {e}\n  Run the same command tomorrow to continue.")
            break
        except Exception as e:
            response, error = None, f"{type(e).__name__}: {e}"[:300]
        else:
            error = ""
        latency_ms = int((time.perf_counter() - start) * 1000)
        answer = response.text.strip() if response else ""
        row = {
            "id": item["id"], "tier": item["tier"], "model": model, "answer": answer,
            "correct": is_correct(answer, item),
            "input_tokens": response.input_tokens if response else 0,
            "output_tokens": response.output_tokens if response else 0,
            "reasoning_tokens": getattr(response, "reasoning_tokens", 0) if response else 0,
            "cost_usd": calculate_cost(model, response.input_tokens, response.output_tokens) if response else 0.0,
            "latency_ms": latency_ms, "error": error,
        }
        rows.append(row)
        save(row)
        status = "ERROR" if error else ("PASS" if row["correct"] else "FAIL")
        print(f"  {status} [{item['tier']}] #{item['id']} {(error or answer)[:70]!r}")
        time.sleep(PAUSE_SECONDS)
    return rows


def load_csv(path: Path = RESULTS_PATH) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if rows and "reasoning_tokens" not in rows[0]:
        return []  # results from the old 20-question format
    for r in rows:
        r["id"] = int(r["id"])
        r["correct"] = r["correct"] == "True"
        for key in ("input_tokens", "output_tokens", "reasoning_tokens", "latency_ms"):
            r[key] = int(r[key] or 0)
        r["cost_usd"] = float(r["cost_usd"])
    return rows


def save_csv(rows: list[dict], path: Path = RESULTS_PATH) -> None:
    rows = sorted(rows, key=lambda r: (r["model"], r["id"]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({k: r[k] for k in FIELDS} for r in rows)


def router_predictions(items: list[dict]) -> tuple[dict[str, dict[int, str]], dict[str, dict[int, str]]]:
    """Each router's predicted tier per prompt, and the labels it is scored against."""
    source = {it["id"]: it["tier"] for it in items}
    routers = {"Keyword router (baseline)": {it["id"]: keyword_classify(it["question"]) for it in items}}
    targets = {"Keyword router (baseline)": source}
    if CV_PATH.exists():
        cv = json.loads(CV_PATH.read_text(encoding="utf-8"))
        name = f"Learned router (MiniLM + LR, {cv.get('labels', 'source')} labels, 5-fold CV)"
        routers[name] = {int(k): v for k, v in cv["predictions"].items()}
        targets[name] = {int(k): v for k, v in cv.get("targets", source).items()}
    return routers, targets


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def money(x: float) -> str:
    return f"${x:.5f}"


def build_report(rows: list[dict], items: list[dict], tier_models: dict[str, list[str]]) -> str:
    counts = ", ".join(f"{sum(i['tier'] == t for i in items)} {t}" for t in TIERS)
    out = [f"# TokenSaver eval report\n\n{len(items)} prompts ({counts}).\n"]

    table = per_model_table(rows)
    complete = set(complete_models(rows, items))
    out.append("## Models\n")
    out.append("| Model | Answered | Overall | Simple | Medium | Hard | Errors | Total cost | Cost per correct | Reasoning share of output |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for model, t in table.items():
        a = t["all"]
        answered = f"{a['n']}/{len(items)}" + ("" if model in complete else " (incomplete)")
        out.append(f"| {model} | {answered} | {pct(a['accuracy'])} | {pct(t['simple']['accuracy'])} | {pct(t['medium']['accuracy'])} "
                   f"| {pct(t['hard']['accuracy'])} | {a['errors']} | {money(a['cost'])} | {money(a['cost_per_correct'])} "
                   f"| {pct(a['reasoning_share'])} |")

    routers, targets = router_predictions(items)
    out.append("\n## Routing accuracy (expected tier vs predicted)\n")
    out.append("Expected = the dataset's tier for the keyword router; for the learned router, the labels it was "
               "trained on (outcome labels: the cheapest tier whose model got the prompt right).\n")
    for name, predicted in routers.items():
        expected = [{**it, "tier": targets[name][it["id"]]} for it in items]
        c = confusion(expected, predicted)
        out.append(f"**{name}**: {pct(c['overall'])} overall · "
                   + " · ".join(f"{t} {pct(c['per_tier'][t])}" for t in TIERS) + "\n")
        out.append("| expected ↓ / predicted → | simple | medium | hard |")
        out.append("|---|---|---|---|")
        for e in TIERS:
            out.append(f"| {e} | " + " | ".join(str(c["matrix"][e][p]) for p in TIERS) + " |")
        out.append("")

    if len(complete) < 2:
        out.append("\nStrategy table needs at least two models with an answer for every prompt; "
                   f"complete so far: {', '.join(sorted(complete)) or 'none'}.")
        return "\n".join(out) + "\n"
    result = strategies(items, rows, MODEL_PRICES, tier_models, routers)
    if result:
        used = complete_models(rows, items)
        out.append(f"## Strategies (replayed over the same answers; models: {', '.join(used)})\n")
        out.append("| Strategy | Accuracy | Total cost | Accuracy vs strongest | Cost vs strongest |")
        out.append("|---|---|---|---|---|")
        for name, r in result.items():
            out.append(f"| {name} | {pct(r['accuracy'])} | {money(r['cost'])} | {pct(r['pct_of_strong_accuracy'])} "
                       f"| {pct(r['pct_of_strong_cost'])} |")
        best_router = [n for n in result if n.startswith("Learned")] or [n for n in result if "router" in n.lower() and "Perfect" not in n]
        if best_router:
            r = result[best_router[0]]
            out.append(f"\n**Headline:** the {best_router[0].split(' (')[0].lower()} reaches "
                       f"{pct(r['pct_of_strong_accuracy'])} of the strongest model's accuracy at "
                       f"{pct(r['pct_of_strong_cost'])} of its cost.")
        out.append("\nTier order used: " + "; ".join(f"{t}: {' → '.join(tier_models[t])}" for t in TIERS))
    else:
        out.append("\nStrategy table needs at least one model with an answer for every prompt.")
    return "\n".join(out) + "\n"


def main() -> None:
    items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    args = sys.argv[1:]

    if args == ["report"]:
        report = build_report(load_csv(), items, TIER_MODELS)
        REPORT_PATH.write_text(report, encoding="utf-8")
        print(report)
        print(f"(saved to {REPORT_PATH})")
        return

    if args == ["order"]:
        rows = load_csv()
        complete = set(complete_models(rows, items))
        skipped = sorted({r["model"] for r in rows} - complete)
        if skipped:
            print(f"Leaving out models without an answer for every prompt: {', '.join(skipped)}")
        rows = [r for r in rows if r["model"] in complete]
        order = choose_tier_order(rows, {m: p["provider"] for m, p in MODEL_PRICES.items()})
        TIER_MODELS_PATH.write_text(json.dumps({
            "_how": "Chosen by `python -m evals.run_evals order`: per tier, models within 5 points of the "
                    "best accuracy, cheapest per correct answer first (reasoning tokens included in cost); "
                    "a second provider is kept in second place for fallback.",
            "tiers": order}, indent=1) + "\n", encoding="utf-8")
        for t in TIERS:
            print(f"{t}: {' -> '.join(order.get(t, []))}")
        print(f"saved {TIER_MODELS_PATH}; now run: python -m evals.run_evals report")
        assert load_tier_models() == order
        return

    selected = args or list(MODEL_PRICES)
    unknown = [m for m in selected if m not in MODEL_PRICES]
    if unknown:
        raise SystemExit(f"Unknown model(s): {unknown}. Choose from: {list(MODEL_PRICES)}")

    from app.providers.gemini_provider import GeminiProvider
    from app.providers.groq_provider import GroqProvider

    all_rows = [r for r in load_csv() if not r["error"]]  # errors are retried
    providers = {"groq": GroqProvider(), "gemini": GeminiProvider()}

    def save(row):
        all_rows.append(row)
        save_csv(all_rows)

    for model in selected:
        done = {r["id"] for r in all_rows if r["model"] == model}
        print(f"\n=== {model} ({len(items) - len(done)} to go) ===")
        run_model(providers[MODEL_PRICES[model]["provider"]], model, items, done, save)

    print(build_report(all_rows, items, TIER_MODELS))


if __name__ == "__main__":
    main()
