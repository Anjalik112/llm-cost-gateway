import numpy as np
import pytest

from app.learned_router import LearnedClassifier, save_model

WORDS = ["capital", "rupees", "train", "def", "return", "finished", "options"]


def fake_embed(texts):
    """Bag of words over a tiny vocabulary: enough to test the maths without MiniLM."""
    vectors = np.array([[t.lower().count(w) for w in WORDS] for t in texts], dtype=np.float32)
    return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


def test_saved_weights_round_trip_and_predict(tmp_path):
    coef = np.zeros((3, len(WORDS)))
    coef[0, WORDS.index("def")] = 5      # hard
    coef[1, WORDS.index("rupees")] = 5   # medium
    coef[2, WORDS.index("capital")] = 5  # simple
    path = tmp_path / "router_model.json"
    save_model(path, ["hard", "medium", "simple"], coef, np.zeros(3), embedding_model="fake")

    model = LearnedClassifier.load(path, embed=fake_embed)

    assert model.predict("What is the capital of France?")[0] == "simple"
    assert model.predict("def f(x): return x")[0] == "hard"
    tier, confidence = model.predict("A pen costs 12 rupees")
    assert tier == "medium" and 0.5 < confidence <= 1.0


def test_training_produces_out_of_fold_predictions():
    pytest.importorskip("sklearn")
    from evals.train_router import train

    items = []
    for i in range(10):
        items.append({"id": 3 * i + 1, "tier": "simple", "question": f"What is the capital of country {i}?"})
        items.append({"id": 3 * i + 2, "tier": "medium", "question": f"A train costs {i} rupees per km"})
        items.append({"id": 3 * i + 3, "tier": "hard", "question": f"def f(x): return x + {i}"})

    model, predictions, accuracy = train(items, fake_embed)

    assert set(predictions) == {it["id"] for it in items}
    assert accuracy == 1.0
    assert sorted(model.classes_) == ["hard", "medium", "simple"]


def test_outcome_labels_pick_the_cheapest_tier_that_was_right():
    from evals.train_router import outcome_labels

    tiers = {"simple": ["cheap"], "medium": ["mid"], "hard": ["strong"]}
    items = [{"id": 1}, {"id": 2}, {"id": 3}]
    right = {("cheap", 1): True, ("mid", 1): True, ("strong", 1): True,
             ("cheap", 2): False, ("mid", 2): True, ("strong", 2): True,
             ("cheap", 3): False, ("mid", 3): False, ("strong", 3): False}
    rows = [{"model": m, "id": i, "correct": c} for (m, i), c in right.items()]

    assert outcome_labels(items, rows, tiers) == {1: "simple", 2: "medium", 3: "hard"}
    assert outcome_labels(items, rows[:-1], tiers) is None  # incomplete results


def test_tiny_tiers_are_merged_before_cross_validation():
    from evals.train_router import merge_small_tiers

    labels = {i: "simple" for i in range(20)} | {20 + i: "medium" for i in range(8)} | {30: "hard", 31: "hard"}
    merged = merge_small_tiers(labels)
    assert merged[30] == "medium" and sum(v == "hard" for v in merged.values()) == 0
