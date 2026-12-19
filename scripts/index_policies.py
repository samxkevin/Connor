import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.db.schema import initialize
from app.rag.service import index_policies

if __name__ == "__main__":
    # Anchor the default to this checkout, not the caller's current directory.
    policy_dir = Path(__file__).resolve().parents[1] / "data" / "policies"
    initialize()
    print(f"Indexed {index_policies(str(policy_dir))} synthetic policy chunks")
