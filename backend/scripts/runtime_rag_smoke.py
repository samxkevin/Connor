"""Opt-in live RAG + Claude check against the real sentence-transformers/pgvector stack.

Run from the repository root only after PostgreSQL is initialized and reachable. This
indexes the bundled six synthetic Markdown policies using the configured embedding
model and makes paid Anthropic calls; it never prints credentials.
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--confirm-costs", action="store_true", help="Confirm live Claude requests may incur charges")
args = parser.parse_args()
if os.getenv("CONNOR_LIVE_PROVIDER_TESTS") != "1" or not args.confirm_costs:
    raise SystemExit("Opt-in required: set CONNOR_LIVE_PROVIDER_TESTS=1 and pass --confirm-costs")

from app.config import settings
if not settings.anthropic_api_key:
    raise SystemExit("ANTHROPIC_API_KEY is not configured in this backend process; no provider call made")
if settings.anthropic_model != "claude-haiku-5-5":
    print(f"Note: using operator-configured Anthropic model {settings.anthropic_model!r}")

import psycopg
from pgvector.psycopg import register_vector
from app.rag.service import default_policy_directory, index_policies, retrieve
from app.agent.workflow import build_graph

policy_dir = default_policy_directory()
files = sorted(policy_dir.glob("*.md"))
if len(files) != 6:
    raise SystemExit(f"Expected six bundled policy files; found {len(files)} at {policy_dir}")
print(f"Indexing {len(files)} real policy files with {settings.embedding_model!r} …")
row_count = index_policies()
with psycopg.connect(settings.database_url, connect_timeout=5) as conn:
    register_vector(conn)
    stats = conn.execute("""
        SELECT count(*), count(DISTINCT source_path), count(DISTINCT embedding_model),
               min(vector_dims(embedding)), max(vector_dims(embedding)),
               count(*) FILTER (WHERE source_path IS NULL OR content_hash IS NULL OR embedding_model IS NULL)
        FROM policy_chunks
    """).fetchone()
if stats[0] < 6 or stats[1] != 6 or stats[2] != 1 or (stats[3], stats[4]) != (384, 384) or stats[5]:
    raise SystemExit(f"Runtime index verification failed (rows={stats[0]}, sources={stats[1]}, models={stats[2]}, dims={stats[3]}..{stats[4]}, incomplete_metadata={stats[5]})")
print(f"PASS real index: {row_count} chunks, {stats[1]} source files, {stats[3]}-dimension vectors, model={settings.embedding_model}")

question = "What is the procedure for requesting annual leave, and how much advance notice is required?"
hits = retrieve(question, limit=6)
if not hits or not any(hit["source_path"] == "leave-and-attendance.md" and hit["section"] == "Annual leave" for hit in hits):
    raise SystemExit("Runtime pgvector retrieval did not return the expected leave policy source/section")
print("PASS real pgvector retrieval: annual-leave source/section present; top scores=" + ",".join(f"{hit['score']:.3f}" for hit in hits[:3]))

graph = build_graph()
answer = graph.invoke({"question": question})
citations = answer.get("citations", [])
if answer.get("refusal") or not any(c.get("source_path") == "leave-and-attendance.md" and c.get("section") == "Annual leave" for c in citations):
    raise SystemExit("Live Claude answer was refused or did not cite the actual annual-leave source/section")
print("PASS live Claude grounded answer: route=rag, validated citations=" + repr(citations))
print("Answer (synthetic-policy content): " + str(answer.get("answer", ""))[:700])

unsupported = "What is the annual-leave cash payout policy when an employee resigns?"
unsupported_result = graph.invoke({"question": unsupported})
if unsupported_result.get("refusal") is not True:
    raise SystemExit("FAIL: live answer did not refuse an unsupported annual-leave cash-payout claim")
print("PASS live unsupported-policy check: refusal=true; answer withheld")

# Exercise the contradiction branch without mutating the real policy index. One item is
# actual DB retrieval; the opposing item is explicitly labeled, in-memory test evidence.
from app.agent.workflow import evidence_conflicts
conflict_question = "How many annual leave days do full-time employees receive per calendar year?"
actual_hits = retrieve(conflict_question, limit=6)
if not any(hit["source_path"] == "leave-and-attendance.md" and hit["section"] == "Annual leave" for hit in actual_hits):
    raise SystemExit("Conflict check could not retrieve the actual annual-leave policy passage")
fixture = {"title":"Synthetic contradiction fixture", "section":"Test only", "source_path":"in-memory-fixture-not-policy.md", "content":"Full-time employees receive 20 annual leave days per calendar year."}
conflicting = actual_hits + [fixture]
if not evidence_conflicts(conflict_question, conflicting):
    raise SystemExit("The runtime conflict detector did not flag actual leave evidence plus the explicit test fixture")
conflict_result = build_graph(
    retriever=lambda _query: conflicting,
    model=lambda *_args: (_ for _ in ()).throw(AssertionError("Model must not run on conflicting evidence")),
).invoke({"question": conflict_question})
if conflict_result.get("refusal") is not True:
    raise SystemExit("The guarded workflow did not refuse contradictory evidence")
print("PASS conflict branch: real retrieved leave evidence + explicitly synthetic in-memory contradiction; no DB row was written; model bypassed")
print("Note: numeric/lexical evidence validation is heuristic, not a proof of semantic entailment.")
