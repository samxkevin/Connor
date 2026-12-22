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
        "Local answer generation configuration",
        "FastAPI startup",
        "Automated integration and acceptance checks",
        "CONNOR conversational workspace, continuous voice, and audio fallback",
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
    assert '"apt-get", *apt_source_options, "update"]' in setup
    assert '"apt-get", *apt_source_options, "install", "-y", *missing_packages]' in setup
    assert '"-qq"' not in setup
    assert "result.returncode" in setup and "command stderr" in setup and "capture_output=True" in setup
    assert '"Dir::Etc::sourceparts=-"' in setup
    assert "archive.ubuntu.com/ubuntu" in setup and "deb.debian.org/debian" in setup
    assert "AllowInsecureRepositories" not in setup
    assert "dpkg-query" in setup and "if missing_packages" in setup
    assert '"vector.control"' in setup and '"pgvector.control"' not in setup


def test_pyav_constraint_uses_a_wheel_available_release_with_expected_resampler():
    import tomllib
    project = tomllib.loads((ROOT / "backend" / "pyproject.toml").read_text(encoding="utf-8"))
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    dependencies = "".join(document["cells"][3]["source"])
    assert "av>=12,<14.3" in project["project"]["optional-dependencies"]["local-voice"]
    assert "av>=12,<14.3" in project["project"]["optional-dependencies"]["test"]
    assert '"av==14.2.0"' in dependencies


def test_local_answer_generation_is_credential_free_and_loads_no_notebook_model():
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = document["cells"]
    authored = "\n".join("".join(cell.get("source", [])) for cell in cells)
    # No credential prompt exists; legacy remote keys are rejected, not used.
    assert "getpass" not in authored
    assert 'importlib.util.find_spec("app.providers.cohere_answer")' in authored
    assert "Remote inference credentials are not accepted" in authored
    assert "answer_generation\": \"local\"" in authored or '"answer_generation": "local"' in authored
    assert "benchmark_local_model.py" not in authored
    assert "bitsandbytes" not in authored
    assert "accelerate==" not in authored


def test_notebook_gradio_is_primary_and_uses_configured_local_api():
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in document["cells"])
    project = (ROOT / "backend" / "pyproject.toml").read_text(encoding="utf-8")
    ui = (ROOT / "notebooks" / "connor_gradio_demo.py").read_text(encoding="utf-8")
    assert "127.0.0.1:8001" in source
    assert 'API_URL = f"http://127.0.0.1:{API_PORT}"' in source
    assert "launch_notebook_ui(API_URL)" in source
    assert '"fastapi==0.135.2"' in source
    assert '"langgraph==1.1.4"' in source
    assert '"starlette==0.52.1"' in source
    assert '"opentelemetry-api": "1.37.0"' not in source
    assert "unrelated preinstalled-runtime issue" in source
    assert "Dependency consistency check failed" not in source
    assert "spec_from_file_location(\"connor_gradio_demo\"" in source
    assert "traceback.print_exc()" in source
    assert "ipywidgets" not in source and "connor_widgets" not in source
    assert 'gradio==5.50.0' in project
    assert '"inline": True' in ui and '"share": True' in ui and '"debug": True' in ui
    assert "getUserMedia" in ui and "MediaRecorder" in ui and "AudioContext" in ui
    assert "localStorage" in ui and "connor-voice/turn" in ui
    assert "connor-voice/session" in ui and "received_audio_bytes" in ui
    assert "fetch('/connor-voice/turn'" in ui
    assert '"server_name": "0.0.0.0"' in ui
    assert "pyright: ignore[reportMissingImports]" in source
    assert "/api/ask" in ui and "/api/voice" in ui
    assert "127.0.0.1:8000" not in source
    assert "CONNOR_API_URL" not in source
    assert "ANTHROPIC_API_KEY" not in source
    assert "OPENAI_API_KEY" not in source


def test_notebook_has_no_credential_cell_and_rejects_legacy_remote_keys_in_both_copies():
    for path in (NOTEBOOK, ROOT / "f2b945b9-connor" / "notebooks" / "Connor_Gradio_Demo.ipynb"):
        document = json.loads(path.read_text(encoding="utf-8"))
        cells = document["cells"]
        startup = next(i for i, cell in enumerate(cells) if cell["cell_type"] == "markdown" and "".join(cell.get("source", [])).startswith("## 9. FastAPI startup"))
        credential_cells = [cell for cell in cells[:startup] if cell["cell_type"] == "code" and "getpass.getpass" in "".join(cell.get("source", []))]
        assert credential_cells == []
        local_cells = [cell for cell in cells[:startup] if cell["cell_type"] == "code" and "COHERE_API_KEY" in "".join(cell.get("source", []))]
        assert len(local_cells) == 2  # presence-rejecting guard cells only
        for cell in local_cells:
            source = "".join(cell["source"])
            assert "os.environ[\"COHERE_API_KEY\"] = " not in source
            assert cell.get("outputs", []) == []
        assert any("Remote inference credentials are not accepted" in "".join(cell.get("source", [])) for cell in local_cells)


def test_acceptance_cell_uses_exact_annual_leave_regression_and_prints_failed_payload():
    source = "".join(json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"][20]["source"])
    assert 'ask_local("How do I request annual leave?")' in source
    assert "Annual-leave regression API response" in source
    assert "Actual response:" in source
    assert "generation_diagnostics" in source
    assert "fresh_api_runtime.start_api()" in source
    assert "gpu_runtime_restarted" in source
    assert '"git", "fetch"' in source
    assert "leave-and-attendance.md" in source
    assert all(term in source for term in ("employee portal", "five working days", "manager approval"))
    assert 'ask_local("What is the procedure for requesting annual leave' not in source
    assert "Actual response:" in source


def test_notebook_checkout_targets_portfolio_branch_with_d1_d7_commit_anchor():
    """A fresh notebook run must clone the portfolio branch and require the D1-D7 commit.

    Regression for the branch-mismatch defect: cell 5 used to hardcode the
    baseline branch, so a fresh checkout would silently run without the
    D1-D7 repairs.
    """
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    checkout_cells = [
        cell
        for cell in document["cells"]
        if cell["cell_type"] == "code" and 'BRANCH = ' in "".join(cell.get("source", []))
    ]
    assert len(checkout_cells) == 1, "expected exactly one repository-checkout cell"
    checkout = "".join(checkout_cells[0]["source"])
    assert 'BRANCH = "antigravity/connor-portfolio"' in checkout
    assert 'START_COMMIT = "91c5852496346a429d9afb03b54abae8ff0a85ee"' in checkout
    # The required-commit verification must still guard the checkout:
    assert "merge-base" in checkout and "START_COMMIT" in checkout
    assert "D1-D7 repair commit {START_COMMIT} is not in checkout history" in checkout
    # No stale baseline anchor may remain anywhere in the notebook:
    assert "arena/ca2cc9d2-connor" not in NOTEBOOK.read_text(encoding="utf-8")
