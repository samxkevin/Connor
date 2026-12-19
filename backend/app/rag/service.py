"""PostgreSQL/pgvector policy index with deterministic local embeddings."""
from pathlib import Path
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from app.config import settings

@lru_cache(maxsize=1)
def embedder():
    return SentenceTransformer(settings.embedding_model)

def chunks(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size-overlap)]

def embed(text: str) -> list[float]:
    return embedder().encode(text, normalize_embeddings=True).tolist()

def index_policies(directory: str = "data/policies") -> int:
    import psycopg
    from pgvector.psycopg import register_vector
    root = Path(directory)
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE TABLE IF NOT EXISTS policy_chunks (id bigserial primary key, title text not null, section text not null, content text not null, embedding vector(384) not null)")
        conn.execute("TRUNCATE policy_chunks")
        count = 0
        for path in sorted(root.glob("*.md")):
            title, section = path.stem.replace("-", " ").title(), "Overview"
            for block in path.read_text().split("\n## "):
                lines = block.splitlines()
                if lines and lines[0].startswith("#"):
                    section = lines[0].lstrip("# ").strip() or section
                    body = "\n".join(lines[1:]).strip()
                else: body = block.strip()
                for part in chunks(body):
                    if part:
                        conn.execute("INSERT INTO policy_chunks(title,section,content,embedding) VALUES (%s,%s,%s,%s)", (title, section, part, embed(part)))
                        count += 1
        conn.commit()
    return count

def retrieve(query: str, limit: int = 4, threshold: float = 0.42) -> list[dict]:
    import psycopg
    from pgvector.psycopg import register_vector
    vector = embed(query)
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        try:
            rows = conn.execute("SELECT title, section, content, 1-(embedding <=> %s) AS score FROM policy_chunks ORDER BY embedding <=> %s LIMIT %s", (vector, vector, limit)).fetchall()
        except Exception:
            return []
    return [{"title": r[0], "section": r[1], "content": r[2], "score": float(r[3])} for r in rows if float(r[3]) >= threshold]
