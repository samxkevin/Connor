import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "Connor_Gradio_Demo.ipynb"


def test_notebook_is_valid_ordered_python_document():
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert document["nbformat"] == 4
    code_cells = [cell for cell in document["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for index, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"notebook-cell-{index}")


def test_notebook_contains_all_runtime_sections_and_no_saved_outputs():
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in document["cells"]
        if cell["cell_type"] == "markdown"
    )
    required = [
        "Hardware and runtime detection",
        "Dependency installation",
        "Repository checkout",
        "PostgreSQL and actual pgvector startup",
        "Database initialization and synthetic seed data",
        "Independent MCP process and protocol verification",
        "Embedding model and six-policy vector index",
        "Local LLM loading and measured memory benchmark",
        "FastAPI startup",
        "Automated integration and acceptance checks",
        "Gradio interactive demonstration",
    ]
    for section in required:
        assert section.lower() in markdown.lower()
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == []
            assert cell.get("execution_count") is None


def test_notebook_is_local_first_and_does_not_publish_a_share_url():
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in document["cells"]
    )
    assert "127.0.0.1:8000" in source
    assert "127.0.0.1:8001" in source
    assert "share=False" in source
    assert "CONNOR_API_URL" not in source
    assert "ANTHROPIC_API_KEY" not in source
    assert "OPENAI_API_KEY" not in source
