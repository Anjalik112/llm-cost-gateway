import os

# Tests never download the embedding model: the app's default router uses the keyword rules.
os.environ["ROUTER"] = "keyword"

import pytest
from fastapi.testclient import TestClient

from app import db
from app import router as router_module
from app.config import DEFAULT_TIER_MODELS
from app.main import app
from app.router import Router
from tests.fakes import FakeCache, FakeProvider


@pytest.fixture(autouse=True)
def default_tier_order(monkeypatch):
    """Tests check routing logic against the built-in tier order, not the order the
    latest eval run wrote to app/tier_models.json."""
    monkeypatch.setattr(router_module, "TIER_MODELS", DEFAULT_TIER_MODELS)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    db.init_db()

    app.state.router = Router(providers={
        "groq": FakeProvider("groq"),
        "gemini": FakeProvider("gemini"),
    })
    app.state.cache = FakeCache()

    return TestClient(app)