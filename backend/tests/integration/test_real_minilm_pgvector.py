"""Validate real Hugging Face MiniLM weights through the production pgvector path.

This is intentionally separate from the deterministic offline suite. Enable it
only in the dedicated HF model-validation workflow with
RUN_HF_MODEL_VALIDATION=1.
"""
from __future__ import annotations

import math
import os
import uuid

import psycopg
import pytest
from psycopg import conninfo

from app.config import settings

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EXPECTED_SOURCES = {
    "leave-and-attendance.md",
    "sick-leave.md",
    "work-from-home.md",
    "it-equipment.md",
    "password-and-access.md",
    "helpdesk-escalation.md",
}

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_HF_MODEL_VALIDATION") != "1",
        reason="requires downloaded Hugging Face weights and a disposable pgvector database",
    ),
]


def _policy_fingerprint(database_url: str) -> tuple:
    """Fingerprint the configured database to prove this test never mutates it."""
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        exists = connection.execute(
            "SELECT to_regclass('policy_chunks') IS NOT NULL"
        ).fetchone()[0]
        if not exists:
            return ("absent",)
        rows = connection.execute(
            "SELECT count(*), coalesce(max(id), 0) FROM policy_chunks"
        ).fetchone()
        indexes = tuple(
            tuple(row)
            for row in connection.execute(
                "SELECT indexname, indexdef FROM pg_indexes "
                "WHERE tablename = 'policy_chunks' ORDER BY indexname"
            ).fetchall()
        )
        sequence = connection.execute(
            "SELECT last_value, is_called FROM policy_chunks_id_seq"
        ).fetchone()
        return ("present", tuple(rows), indexes, tuple(sequence))


def _database_url_with_name(database_url: str, database_name: str) -> str:
    values = conninfo.conninfo_to_dict(database_url)
    values["dbname"] = database_name
    return conninfo.make_conninfo(**values)


def test_real_minilm_weights_index_and_retrieve_all_six_policies(monkeypatch):
    """Use unmocked Hub weights, real embeddings and real PostgreSQL/pgvector."""
    import app.rag.service as rag

    assert settings.embedding_model == MODEL_ID
    assert settings.resolved_embedding_model_revision == MODEL_REVISION
    assert settings.embedding_device == "cpu"

    # This loads the real SentenceTransformer snapshot from the pinned Hub
    # revision. No deterministic embedding shim or mocked model is installed.
    model = rag.embedder()
    assert model.get_sentence_embedding_dimension() == rag.EMBEDDING_DIMENSIONS

    probe = rag.embed(
        "How many working days before annual leave should I submit a request?"
    )
    assert len(probe) == 384
    assert math.isclose(
        math.sqrt(sum(value * value for value in probe)),
        1.0,
        rel_tol=1e-4,
        abs_tol=1e-4,
    )

    active_url = settings.database_url
    before = _policy_fingerprint(active_url)
    admin_url = _database_url_with_name(active_url, "postgres")
    test_database = f"connor_hf_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    test_url = _database_url_with_name(active_url, test_database)

    with psycopg.connect(admin_url, autocommit=True, connect_timeout=5) as connection:
        connection.execute(f'CREATE DATABASE "{test_database}"')

    try:
        with psycopg.connect(test_url, autocommit=True, connect_timeout=5) as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")

        # Redirect only this test's RAG calls to the disposable database.
        monkeypatch.setattr(settings, "database_url", test_url)

        indexed_chunks = rag.index_policies()
        assert indexed_chunks > 0

        with psycopg.connect(test_url, connect_timeout=5) as connection:
            stored_sources = {
                row[0]
                for row in connection.execute(
                    "SELECT DISTINCT source_path FROM policy_chunks"
                ).fetchall()
            }
            stored_model_versions = {
                row[0]
                for row in connection.execute(
                    "SELECT DISTINCT embedding_model FROM policy_chunks"
                ).fetchall()
            }
            stored_vectors = connection.execute(
                "SELECT count(*) FROM policy_chunks WHERE embedding IS NOT NULL"
            ).fetchone()[0]

        assert stored_sources == EXPECTED_SOURCES
        assert stored_vectors == indexed_chunks
        assert stored_model_versions == {f"{MODEL_ID}@{MODEL_REVISION}"}

        # These paraphrases cover each source. Retrieval uses the application's
        # actual threshold and pgvector cosine ordering, not a test-only cutoff.
        questions = [
            (
                "What is the minimum notice period for requesting annual leave, "
                "and does a manager need to approve it?",
                "leave-and-attendance.md",
            ),
            (
                "When should I tell my manager that I am sick, and when might "
                "a medical certificate be required?",
                "sick-leave.md",
            ),
            (
                "How can I request remote work and record an approved arrangement?",
                "work-from-home.md",
            ),
            (
                "What should I do if my company laptop is lost or damaged?",
                "it-equipment.md",
            ),
            (
                "How do I protect my account from phishing and unauthorized access?",
                "password-and-access.md",
            ),
            (
                "What information should I include when opening a helpdesk ticket?",
                "helpdesk-escalation.md",
            ),
        ]

        retrieval_results = []
        for question, expected_source in questions:
            hits = rag.retrieve(question, limit=4)
            ranked_sources = [hit["source_path"] for hit in hits]
            if expected_source not in ranked_sources:
                # Diagnose the nearest neighbours below the application's
                # evidence threshold. This distinguishes a ranking problem
                # from a conservative threshold refusal without changing it.
                nearest = rag.retrieve(question, limit=6, threshold=-1.0)
                nearest_summary = [
                    (hit["source_path"], round(hit["score"], 4))
                    for hit in nearest
                ]
                pytest.fail(
                    f"{expected_source} was not returned at RETRIEVAL_MIN_SCORE="
                    f"{settings.retrieval_min_score} for {question!r}; "
                    f"unfiltered nearest neighbours: {nearest_summary}"
                )
            expected_hit = next(
                hit for hit in hits if hit["source_path"] == expected_source
            )
            retrieval_results.append(
                (expected_source, ranked_sources.index(expected_source) + 1, expected_hit["score"])
            )

        print(f"Model: {MODEL_ID}@{MODEL_REVISION}")
        print(f"Dimensions: {len(probe)}; normalized L2 norm: {math.sqrt(sum(v * v for v in probe)):.6f}")
        print(f"Indexed chunks: {indexed_chunks}; real pgvector rows: {stored_vectors}")
        for source, rank, score in retrieval_results:
            print(f"Retrieved {source}: rank={rank}, cosine_score={score:.4f}")

    finally:
        rag.embedder.cache_clear()
        with psycopg.connect(admin_url, autocommit=True, connect_timeout=5) as connection:
            connection.execute(f'DROP DATABASE "{test_database}" WITH (FORCE)')

    assert _policy_fingerprint(active_url) == before, (
        "the configured database changed during isolated HF model validation"
    )
    with psycopg.connect(admin_url, connect_timeout=5) as connection:
        leftover = connection.execute(
            "SELECT datname FROM pg_database WHERE datname = %s",
            (test_database,),
        ).fetchone()
    assert leftover is None, "the disposable HF validation database was not removed"
