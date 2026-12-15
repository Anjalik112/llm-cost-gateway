"""Trains the learned router: MiniLM embeddings + logistic regression on the eval prompts.

    python -m evals.train_router              outcome labels if evals/results.csv has them
    python -m evals.train_router source       the dataset's tier labels

Labels
  source   the tier each prompt was filed under (simple = trivia, medium = GSM8K, hard =
           logic puzzles and code). Easy to learn, because each tier is a different
           dataset with its own style, so a high score here mostly means "can tell the
           datasets apart".
  outcome  the cheapest tier whose first model actually answered the prompt correctly in
           the eval run (hard if none did). This is what a router should predict: which
           prompts the cheap model can handle. It is learned from the results, so run the
           evals and `python -m evals.run_evals order` first.

Writes
  app/router_model.json   weights used by the gateway (trained on all labelled prompts)
  evals/router_cv.json    out-of-fold predictions from 5-fold cross-validation: each prompt
                          is classified by a model that never saw it. These, not the final
                          model's own predictions, are what the eval report scores.

Needs scikit-learn (pip install -r requirements-dev.txt). The first run downloads the
MiniLM model (~90 MB).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.config import TIER_MODELS
from app.learned_router import (
    EMBEDDING_MODEL,
    MODEL_PATH,
    fastembed_embedder,
    save_model,
)
from evals.analysis import TIERS

EVAL_DIR = Path(__file__).parent
CV_PATH = EVAL_DIR / "router_cv.json"
FOLDS = 5
SEED = 42


def make_classifier() -> LogisticRegression:
    return LogisticRegression(max_iter=5000, class_weight="balanced")


def outcome_labels(items: list[dict], rows: list[dict], tier_models: dict[str, list[str]]) -> dict[int, str] | None:
    have = {(r["model"], r["id"]): r for r in rows}
    labels = {}
    for it in items:
        firsts = [tier_models[t][0] for t in TIERS]
        if not all((m, it["id"]) in have for m in firsts):
            return None  # results incomplete
        labels[it["id"]] = next((t for t, m in zip(TIERS, firsts) if have[(m, it["id"])]["correct"]), "hard")
    return labels


def merge_small_tiers(labels: dict[int, str], minimum: int = FOLDS) -> dict[int, str]:
    """A tier with fewer than `minimum` prompts can't be cross-validated: fold it into its
    neighbour (hard -> medium, simple -> medium), so the router simply never picks it."""
    labels = dict(labels)
    for small, into in (("hard", "medium"), ("simple", "medium"), ("medium", "simple")):
        n = sum(v == small for v in labels.values())
        if 0 < n < minimum:
            print(f"only {n} '{small}' prompts: merging them into '{into}'")
            labels = {k: (into if v == small else v) for k, v in labels.items()}
    return labels


def train(items: list[dict], embed, labels: dict[int, str] | None = None
          ) -> tuple[LogisticRegression, dict[int, str], float]:
    texts = [it["question"] for it in items]
    labels = np.array([(labels or {}).get(it["id"], it["tier"]) for it in items])
    x = embed(texts)
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    out_of_fold = cross_val_predict(make_classifier(), x, labels, cv=folds)
    accuracy = float((out_of_fold == labels).mean())
    model = make_classifier().fit(x, labels)
    return model, {it["id"]: str(p) for it, p in zip(items, out_of_fold)}, accuracy


def main() -> None:
    from evals.run_evals import load_csv

    items = json.loads((EVAL_DIR / "dataset.json").read_text(encoding="utf-8"))
    wanted = (sys.argv[1:] or ["outcome"])[0]
    labels = outcome_labels(items, load_csv(), TIER_MODELS) if wanted == "outcome" else None
    kind = "outcome" if labels else "source"
    if wanted == "outcome" and labels is None:
        print("No complete eval results yet, so training on the dataset's tier labels.")
    if labels:
        counts = {t: sum(v == t for v in labels.values()) for t in TIERS}
        print(f"outcome labels: {counts}")
        labels = merge_small_tiers(labels)
    model, predictions, accuracy = train(items, fastembed_embedder(EMBEDDING_MODEL), labels)
    save_model(MODEL_PATH, list(model.classes_), model.coef_, model.intercept_,
               trained_on=len(items), labels=kind, cv_accuracy=round(accuracy, 4))
    CV_PATH.write_text(json.dumps({"folds": FOLDS, "labels": kind, "accuracy": round(accuracy, 4),
                                   "targets": labels or {it["id"]: it["tier"] for it in items},
                                   "predictions": predictions}, indent=1) + "\n", encoding="utf-8")
    print(f"labels: {kind}; 5-fold cross-validated accuracy: {accuracy:.1%} on {len(items)} prompts")
    print(f"saved {MODEL_PATH} and {CV_PATH}")


if __name__ == "__main__":
    main()
