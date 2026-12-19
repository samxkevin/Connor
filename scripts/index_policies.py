import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.db.schema import initialize
from app.rag.service import index_policies

if __name__ == "__main__":
    initialize()
    print(f"Indexed {index_policies('../data/policies')} synthetic policy chunks")
