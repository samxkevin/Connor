"""Resource-light hosted embedding path remains 384-dimensional and normalized."""
from __future__ import annotations

import sys
import types

import app.rag.service as rag


def test_fastembed_backend_uses_mini_lm_model_and_normalizes(monkeypatch):
    captured = {}

    class FakeTextEmbedding:
        @staticmethod
        def list_supported_models():
            return [{"model": "sentence-transformers/all-MiniLM-L6-v2", "dim": 384}]

        def __init__(self, model_name: str, cache_dir: str | None = None):
            captured["model_name"] = model_name
            captured["cache_dir"] = cache_dir

        def embed(self, texts):
            assert texts == ["annual leave request"]
            yield [3.0, 4.0] + [0.0] * 382

    fake_module = types.ModuleType("fastembed")
    fake_module.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fake_module)
    monkeypatch.setenv("EMBEDDING_BACKEND", "fastembed")
    # The hosted Render Blueprint explicitly selects MiniLM; local defaults may use BGE.
    monkeypatch.setattr(rag.settings, "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "/tmp/fastembed-test-cache")
    rag.embedder.cache_clear()
    try:
        vector = rag.embed("annual leave request")
    finally:
        rag.embedder.cache_clear()

    assert captured == {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "cache_dir": "/tmp/fastembed-test-cache",
    }
    assert len(vector) == 384
    assert vector[0] == 0.6
    assert vector[1] == 0.8
    assert abs(sum(value * value for value in vector) ** 0.5 - 1.0) < 1e-9
