"""Compare real Hub sentence encoders through CONNOR's PostgreSQL/pgvector path.

The baseline model is measured honestly. The candidate must retrieve every
supported policy query at the application's configured evidence threshold.
This runs only in the dedicated HF validation workflow.
"""
from __future__ import annotations

import math
import os
import uuid

import psycopg
import pytest
from psycopg import conninfo

from app.config import settings

MODEL_CANDIDATES = (
    (
        "MiniLM baseline",
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
    (
        "BGE small candidate",
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    ),
)
EXPECTED_SOURCES = {
    "leave-and-attendance.md",
    "sick-leave.md",
    "work-from-home.md",
    "it-equipment.md",
    "password-and-access.md",
    "helpdesk-escalation.md",
}
QUESTIONS = (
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
)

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


def test_real_hub_embedding_models_against_policy_retrieval(monkeypatch):
    """Compare the current MiniLM baseline with a 384D BGE retrieval candidate."""
    import app.rag.service as rag

    assert settings.embedding_device == "cpu"
    active_url = settings.database_url
    before = _policy_fingerprint(active_url)
    admin_url = _database_url_with_name(active_url, "postgres")
    test_database = f"connor_hf_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    test_url = _database_url_with_name(active_url, test_database)

    with psycopg.connect(admin_url, autocommit=True, connect_timeout=5) as connection:
        connection.execute(f'CREATE DATABASE "{test_database}"')

    candidate_failures = []
    baseline_recall = None
    try:
        with psycopg.connect(test_url, autocommit=True, connect_timeout=5) as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")

        # Only this test is redirected. The configured database is fingerprinted
        # before and after and is never used for test indexing or retrieval.
        monkeypatch.setattr(settings, "database_url", test_url)

        for label, model_id, revision in MODEL_CANDIDATES:
            monkeypatch.setattr(settings, "embedding_model", model_id)
            monkeypatch.setattr(settings, "embedding_model_revision", revision)
            rag.embedder.cache_clear()

            # Load real, immutable Hub weights. There is no mocked embedding path.
            model = rag.embedder()
            dimensions = model.get_sentence_embedding_dimension()
            assert dimensions == rag.EMBEDDING_DIMENSIONS == 384

            probe = rag.embed(
                "How many working days before annual leave should I submit a request?"
            )
            norm = math.sqrt(sum(value * value for value in probe))
            assert len(probe) == 384
            assert math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4)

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
            assert stored_model_versions == {f"{model_id}@{revision}"}

            successes = 0
            for question, expected_source in QUESTIONS:
                hits = rag.retrieve(question, limit=4)
                ranked_sources = [hit["source_path"] for hit in hits]
                if expected_source in ranked_sources:
                    successes += 1
                    selected = next(
                        hit for hit in hits if hit["source_path"] == expected_source
                    )
                    print(
                        f"{label}: {expected_source} rank="
                        f"{ranked_sources.index(expected_source) + 1}, "
                        f"cosine={selected['score']:.4f}"
                    )
                else:
                    # Collect unfiltered nearest neighbours for diagnostics.
                    nearest = rag.retrieve(question, limit=6, threshold=-1.0)
                    nearest_summary = [
                        (hit["source_path"], round(hit["score"], 4))
                        for hit in nearest
                    ]
                    print(
                        f"{label}: MISS {expected_source}; "
                        f"nearest={nearest_summary}"
                    )
                    if label == "BGE small candidate":
                        candidate_failures.append(
                            f"{expected_source} for {question!r}: {nearest_summary}"
                        )

            if label == "MiniLM baseline":
                baseline_recall = successes

            print(
                f"{label}: model={model_id}@{revision}; dimensions={dimensions}; "
                f"normalized_probe_norm={norm:.6f}; indexed_chunks={indexed_chunks}; "
                f"threshold={settings.retrieval_min_score}; "
                f"supported_sources_retrieved={successes}/{len(QUESTIONS)}"
            )

            # Release the model before loading the next full checkpoint.
            del model
            rag.embedder.cache_clear()

        assert baseline_recall is not None
        print(f"MiniLM baseline recall: {baseline_recall}/{len(QUESTIONS)}")
        if candidate_failures:
            pytest.fail(
                "BGE did not retrieve all supported policy questions at the "
                f"configured threshold {settings.retrieval_min_score}: "
                + "; ".join(candidate_failures)
            )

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
