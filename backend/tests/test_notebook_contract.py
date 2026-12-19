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


def test_notebook_selects_one_matching_postgres_cluster_and_checks_loopback():
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    setup = "".join(document["cells"][7]["source"])
    assert "expected_major = PG_VERSION" in setup
    assert 'columns[2] == "5432"' in setup
    assert "len(target_clusters) != 1" in setup
    assert 'os.environ["PGPORT"] = "5432"' in setup
    assert "database_owner != \"connor\"" in setup
    assert "will not be modified" in setup
    assert "current_setting('listen_addresses')" in setup
    assert 'allowed_listeners = {"localhost", "127.0.0.1", "::1"}' in setup


def test_pyav_constraint_uses_a_wheel_available_release_with_expected_resampler():
    import tomllib
    project = tomllib.loads((ROOT / "backend" / "pyproject.toml").read_text(encoding="utf-8"))
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    dependencies = "".join(document["cells"][3]["source"])
    assert "av>=12,<14.3" in project["project"]["optional-dependencies"]["local-voice"]
    assert "av>=12,<14.3" in project["project"]["optional-dependencies"]["test"]
    assert '"av>=12,<14.3"' in dependencies


def test_cuda_quantization_install_does_not_replace_existing_torch():
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    dependencies = "".join(document["cells"][3]["source"])
    assert 'Version("2.6")' in dependencies
    assert '"bitsandbytes>=0.50,<0.51"' in dependencies
    assert '"bitsandbytes>=0.51,<0.52"' in dependencies
    assert '"--no-deps"' in dependencies
    assert '"bitsandbytes>=0.45"' not in dependencies


def test_remote_gradio_access_limitation_is_explicit_without_public_fallback():
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in document["cells"]
        if cell["cell_type"] == "markdown"
    )
    launch_source = "".join(document["cells"][-1]["source"])
    assert "browser user's own machine" in markdown
    assert "authenticated port proxy" in markdown
    assert "No public link or listener is created" in launch_source
    assert 'server_name="127.0.0.1"' in launch_source
    assert "share=False" in launch_source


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
