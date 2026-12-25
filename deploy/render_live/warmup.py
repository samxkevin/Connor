"""Download and validate the lightweight 384-d MiniLM ONNX model at build time."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]
os.environ.setdefault("EMBEDDING_BACKEND", "fastembed")
os.environ.setdefault("FASTEMBED_CACHE_PATH", str(ROOT / ".fastembed-cache"))

from app.rag.service import embed

vector = embed("CONNOR hosted demo model warmup: annual leave policy.")
if len(vector) != 384:
    raise SystemExit(f"Expected 384 embedding dimensions, got {len(vector)}")
norm = sum(value * value for value in vector) ** 0.5
if not 0.999 <= norm <= 1.001:
    raise SystemExit(f"Expected a normalized embedding, got L2 norm {norm:.6f}")
print("[CONNOR] FastEmbed MiniLM ONNX model ready; embedding dimensions=384; normalized=True.")
