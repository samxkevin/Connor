"""Version-aware pgvector policy ingestion and cosine-similarity retrieval."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import hashlib
import math
import os
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from app.config import settings

EMBEDDING_DIMENSIONS = 384

@lru_cache(maxsize=1)
def embedder():
    backend = os.getenv("EMBEDDING_BACKEND", "sentence-transformers").strip().lower()
    if backend == "fastembed":
        from fastembed import TextEmbedding

        models = TextEmbedding.list_supported_models()
        info = next((item for item in models if item.get("model") == settings.embedding_model), None)
        if info is None:
            raise ValueError(f"FastEmbed does not support {settings.embedding_model!r}")
        dimension = int(info.get("dim", 0))
        if dimension != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Embedding model must return {EMBEDDING_DIMENSIONS} dimensions; got {dimension}"
            )
        cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
        return TextEmbedding(model_name=settings.embedding_model, cache_dir=cache_dir)

    if backend not in {"sentence-transformers", "sentence_transformers", "torch"}:
        raise ValueError(f"Unsupported EMBEDDING_BACKEND: {backend!r}")

    from sentence_transformers import SentenceTransformer
    device = settings.embedding_device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    revision = settings.resolved_embedding_model_revision
    model = SentenceTransformer(settings.embedding_model, device=device, revision=revision or None)
    dimension = model.get_sentence_embedding_dimension()
    if dimension != EMBEDDING_DIMENSIONS:
        raise ValueError(f"Embedding model must return {EMBEDDING_DIMENSIONS} dimensions; got {dimension}")
    return model

def chunks(text: str, size: int = 180, overlap: int = 30) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0")
    words = text.split()
    return [" ".join(words[start:start + size]) for start in range(0, len(words), size - overlap) if words[start:start + size]]

def embed(text: str) -> list[float]:
    backend = os.getenv("EMBEDDING_BACKEND", "sentence-transformers").strip().lower()
    if backend == "fastembed":
        encoded = next(embedder().embed([text]))
        vector = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
        vector = [float(value) for value in vector]
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
    else:
        vector = embedder().encode(text, normalize_embeddings=True).tolist()
    if len(vector) != EMBEDDING_DIMENSIONS:
        raise ValueError("Embedding dimension mismatch")
    return vector

def _ensure_policy_schema(conn) -> None:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute("""CREATE TABLE IF NOT EXISTS policy_chunks (
        id bigserial PRIMARY KEY,
        title text NOT NULL,
        section text NOT NULL,
        content text NOT NULL,
        embedding vector(384) NOT NULL,
        source_path text,
        content_hash text,
        chunk_index integer,
        embedding_model text
    )""")
    # Upgrade the initial prototype schema without dropping policy data.
    for name, sql_type in (("source_path", "text"), ("content_hash", "text"), ("chunk_index", "integer"), ("embedding_model", "text")):
        conn.execute(f"ALTER TABLE policy_chunks ADD COLUMN IF NOT EXISTS {name} {sql_type}")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_policy_chunk_source ON policy_chunks(source_path, chunk_index)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_policy_chunks_embedding ON policy_chunks USING hnsw (embedding vector_cosine_ops)")

def _sections(markdown: str) -> list[tuple[str, str]]:
    """Extract actual markdown heading sections; headings stay tied to their source file."""
    current = "Overview"
    body: list[str] = []
    result: list[tuple[str, str]] = []
    for line in markdown.splitlines():
        if line.startswith("## "):
            content = "\n".join(body).strip()
            if content: result.append((current, content))
            current, body = line[3:].strip(), []
        elif line.startswith("# ") and current == "Overview" and not body:
            # The H1 identifies document title, not a policy section.
            continue
        else:
            body.append(line)
    content = "\n".join(body).strip()
    if content: result.append((current, content))
    return result

def default_policy_directory() -> Path:
    """Repository policy location, independent of process working directory."""
    return Path(__file__).resolve().parents[3] / "data" / "policies"

def index_policies(directory: str | Path | None = None) -> int:
    """Atomically add/update changed sources, preserve unchanged vectors, and remove deleted sources."""
    root = Path(directory).expanduser().resolve() if directory is not None else default_policy_directory().resolve()
    files = sorted(root.glob("*.md"))
    if not files: raise ValueError(f"No Markdown policy files found in {root}")
    revision = settings.resolved_embedding_model_revision
    model_version = f"{settings.embedding_model}@{revision}" if revision else settings.embedding_model
    with psycopg.connect(settings.database_url, connect_timeout=5, application_name="connor-policy-index") as conn:
        register_vector(conn)
        _ensure_policy_schema(conn)
        # Discard rows from an earlier prototype that lack source identity.
        conn.execute("DELETE FROM policy_chunks WHERE source_path IS NULL")
        current_paths = [path.name for path in files]
        conn.execute("DELETE FROM policy_chunks WHERE source_path <> ALL(%s)", (current_paths,))
        indexed = 0
        for path in files:
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            title = path.stem.replace("-", " ").title()
            existing = conn.execute(
                "SELECT content_hash, embedding_model FROM policy_chunks WHERE source_path=%s LIMIT 1", (path.name,)
            ).fetchone()
            if existing and existing == (digest, model_version):
                indexed += conn.execute("SELECT count(*) FROM policy_chunks WHERE source_path=%s", (path.name,)).fetchone()[0]
                continue
            conn.execute("DELETE FROM policy_chunks WHERE source_path=%s", (path.name,))
            chunk_no = 0
            for section, section_text in _sections(raw.decode("utf-8")):
                for part in chunks(section_text):
                    conn.execute(
                        "INSERT INTO policy_chunks(title, section, content, embedding, source_path, content_hash, chunk_index, embedding_model) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                        (title, section, part, Vector(embed(part)), path.name, digest, chunk_no, model_version),
                    )
                    chunk_no += 1
            indexed += chunk_no
        conn.commit()
    return indexed

def retrieve(query: str, limit: int = 4, threshold: float | None = None) -> list[dict]:
    if not query.strip(): return []
    if not 1 <= limit <= 20: raise ValueError("limit must be between 1 and 20")
    if threshold is None:
        threshold = settings.retrieval_min_score
    if not -1 <= threshold <= 1: raise ValueError("threshold must be a cosine similarity")
    vector = embed(query)
    with psycopg.connect(settings.database_url, connect_timeout=5, application_name="connor-policy-search") as conn:
        register_vector(conn)
        conn.execute("SET LOCAL statement_timeout = '5000ms'")
        # Do not turn DB outages/schema errors into false 'no evidence' responses.
        rows = conn.execute(
            "SELECT title, section, content, source_path, content_hash, 1-(embedding <=> %s) AS score "
            "FROM policy_chunks ORDER BY embedding <=> %s LIMIT %s",
            (Vector(vector), Vector(vector), limit),
        ).fetchall()
    return [
        {"title": row[0], "section": row[1], "content": row[2], "source_path": row[3], "content_hash": row[4], "score": float(row[5])}
        for row in rows if float(row[5]) >= threshold
    ]
