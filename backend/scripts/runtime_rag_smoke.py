"""Run local model-backed RAG checks against PostgreSQL + pgvector."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.schema import initialize
from app.rag.service import default_policy_directory, embed, index_policies, retrieve
from app.agent.workflow import build_graph
import psycopg


def main() -> None:
    policy_dir = default_policy_directory()
    files = sorted(policy_dir.glob("*.md"))
    if len(files) != 6:
        raise SystemExit(f"Expected six policy files; found {len(files)}")

    initialize()
    row_count = index_policies(policy_dir)
    probe = embed("annual leave request notice and manager approval")
    if len(probe) != 384:
        raise SystemExit(f"Embedding dimensions should be 384, received {len(probe)}")

    with psycopg.connect(__import__("app.config", fromlist=["settings"]).settings.database_url) as connection:
        sources = connection.execute(
            "SELECT source_path, count(*), min(vector_dims(embedding)), max(vector_dims(embedding)) "
            "FROM policy_chunks GROUP BY source_path ORDER BY source_path"
        ).fetchall()
    expected = {path.name for path in files}
    if {row[0] for row in sources} != expected or not all(row[2] == row[3] == 384 for row in sources):
        raise SystemExit("Real PostgreSQL/pgvector index metadata or dimensions do not match the six policies")

    question = "What is the procedure for requesting annual leave, and how much advance notice is required?"
    hits = retrieve(question, limit=6)
    if not hits or not any(hit["source_path"] == "leave-and-attendance.md" for hit in hits):
        raise SystemExit("Real vector retrieval did not return the annual-leave policy source")

    graph = build_graph()
    answer = graph.invoke({"question": question})
    if answer.get("refusal") or not any(
        citation.get("source_path") == "leave-and-attendance.md"
        for citation in answer.get("citations", [])
    ):
        raise SystemExit("Local model answer was refused or lacked the actual annual-leave source citation")

    unsupported = graph.invoke({
        "question": "What is the annual-leave cash payout policy when an employee resigns?"
    })
    if unsupported.get("refusal") is not True:
        raise SystemExit("The guarded local model workflow did not refuse the unsupported question")

    print(json.dumps({
        "status": "PASS",
        "scope": "Real local model, sentence-transformer embeddings, PostgreSQL and pgvector",
        "source_files": len(sources),
        "indexed_chunks": row_count,
        "embedding_dimensions": len(probe),
        "top_hits": [
            {"source": hit["source_path"], "section": hit["section"], "score": round(hit["score"], 4)}
            for hit in hits[:4]
        ],
        "annual_leave_citations": answer.get("citations", []),
        "unsupported_policy_refusal": unsupported.get("refusal"),
        "guardrail_limit": "Lexical/numeric grounding is heuristic, not a proof of semantic entailment.",
    }, indent=2))


if __name__ == "__main__":
    main()
