"""Learned prompt classifier: MiniLM sentence embeddings + logistic regression.

Training (evals/train_router.py) embeds the labelled eval prompts and fits a logistic
regression; the weights are saved to app/router_model.json (3 classes x 384 numbers).
At runtime only numpy and the embedding model are needed, not scikit-learn.

The embedding model (sentence-transformers/all-MiniLM-L6-v2, ~90 MB, ONNX via fastembed)
runs on CPU and is downloaded once on first use. If it can't be loaded, the router
falls back to the keyword classifier instead of failing.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).with_name("router_model.json")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

Embedder = Callable[[Sequence[str]], np.ndarray]


@lru_cache(maxsize=2)
def fastembed_embedder(model_name: str = EMBEDDING_MODEL) -> Embedder:
    from fastembed import (
        TextEmbedding,  # imported lazily: tests and the keyword path don't need it
    )

    model = TextEmbedding(model_name=model_name)

    def embed(texts: Sequence[str]) -> np.ndarray:
        vectors = np.array(list(model.embed(list(texts))), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-12, None)

    return embed


class LearnedClassifier:
    def __init__(self, classes: list[str], coef: np.ndarray, intercept: np.ndarray, embed: Embedder):
        self.classes = classes
        self.coef = np.asarray(coef, dtype=np.float32)
        self.intercept = np.asarray(intercept, dtype=np.float32)
        self.embed = embed

    @classmethod
    def load(cls, path: Path = MODEL_PATH, embed: Embedder | None = None) -> LearnedClassifier:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if embed is None:
            embed = fastembed_embedder(data.get("embedding_model", EMBEDDING_MODEL))
        return cls(data["classes"], np.array(data["coef"]), np.array(data["intercept"]), embed)

    def predict_proba(self, prompts: Sequence[str]) -> np.ndarray:
        logits = self.embed(prompts) @ self.coef.T + self.intercept
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, prompt: str) -> tuple[str, float]:
        probs = self.predict_proba([prompt])[0]
        best = int(np.argmax(probs))
        return self.classes[best], float(probs[best])


def save_model(path: Path, classes: list[str], coef, intercept, **meta) -> None:
    data = {
        "embedding_model": meta.pop("embedding_model", EMBEDDING_MODEL),
        "classes": list(classes),
        "coef": np.round(np.asarray(coef, dtype=float), 6).tolist(),
        "intercept": np.round(np.asarray(intercept, dtype=float), 6).tolist(),
        **meta,
    }
    Path(path).write_text(json.dumps(data) + "\n", encoding="utf-8")
