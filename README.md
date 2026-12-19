# CONNOR

**C**onversational **O**perations **N**avigator for **N**eeds, **O**nboarding & **R**esolution.

CONNOR is a synthetic HR/IT helpdesk engineering demonstration. Its primary execution path is a self-contained interactive notebook demonstration. PostgreSQL with the actual pgvector extension, a separate MCP Streamable HTTP process, FastAPI, LangGraph, local embeddings, local LLM inference, local speech recognition/synthesis, and Gradio all run inside the notebook's Jupyter runtime.

> **Synthetic data only.** E102 and E103 are demonstration employee records. The fixed E102 context is not employee authentication or authorization for real employee data. Do not use real HR records.

## Phase 5 architecture

```mermaid
flowchart TB
  J[Jupyter notebook runtime]
  UI[Gradio text and microphone UI]
  API[FastAPI on 127.0.0.1:8000]
  LG[Existing guarded LangGraph workflow]
  LLM[Local instruction model]
  STT[Local speech recognition]
  TTS[Local speech synthesis]
  RAG[Local embedding and retrieval]
  PG[(Local PostgreSQL + pgvector)]
  MCP[MCP Streamable HTTP process on 127.0.0.1:8001]
  UI --> API
  API --> LG
  LG --> RAG
  RAG <--> PG
  LG --> LLM
  LG --> MCP
  MCP <--> PG
  UI --> STT
  STT --> API
  API --> TTS
  TTS --> UI
  J --- PG
  J --- MCP
  J --- API
```

All service listeners are loopback-only in the notebook workflow. The MCP server is a separate process and its tools are discovered and invoked through the actual Streamable HTTP protocol. The FastAPI endpoint calls the same LangGraph graph for text and transcribed speech. Employee and ticket operations remain database-backed MCP tools.

## Start the demonstration

Open `notebooks/Connor_Gradio_Demo.ipynb` in a Python 3 Jupyter environment and run the cells from top to bottom.

The notebook is ordered as follows:

1. Hardware and runtime detection.
2. Dependency installation.
3. Repository checkout and automated unit tests.
4. Local PostgreSQL and actual pgvector installation/startup.
5. Existing schema initialization and synthetic E102/E103 records.
6. Separate MCP startup, protocol discovery, E102 balance and IT asset tool calls.
7. Local sentence-transformer initialization, six-policy indexing and vector-similarity retrieval.
8. Local instruction model selection, real model load and generation benchmark.
9. FastAPI startup and readiness checks.
10. Automated end-to-end policy, guardrail, MCP and database acceptance checks.
11. Local Gradio text and microphone demonstration.

The database startup cell currently targets a Debian/Ubuntu-style Linux runtime with package-manager access. It installs PostgreSQL and builds the matching pgvector extension from source when the extension is not already available. Unsupported or restricted runtimes stop with the specific unmet prerequisite; the notebook does not substitute a remote database.

No Docker daemon, remote database, hosted API URL, API key, paid inference endpoint, or public Gradio share URL is required. Internet access is needed for initial open-source package and model-weight downloads. Those downloads use no paid inference service. The notebook sets `share=False` and binds the UI and backend processes to localhost.

## Local models

- **Policy embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, verified at 384 dimensions before indexing.
- **Local LLM:** Qwen2.5 instruction-tuned 1.5B in four-bit mode when detected GPU memory is at least 8 GB; the 0.5B model is selected for smaller GPUs; CPU-only environments use the compact model in float32 when system memory is sufficient.
- **Speech recognition:** faster-whisper with GPU inference when available and CPU fallback when practical.
- **Speech synthesis:** Kokoro, with GPU inference when available and CPU fallback when practical.

Model weights are loaded in the notebook runtime. The notebook performs a real generation benchmark in a short-lived process and records the detected hardware, selected model, load time, model footprint, generation time and CUDA peak allocation where available. A load or inference error is reported explicitly. There is no hidden external-provider fallback.

## Data and guardrails

The notebook seeds only synthetic E102/E103 employee rows and the demo laptop asset. It indexes all six Markdown files in `data/policies/` using local sentence-transformer embeddings. PostgreSQL stores the 384-dimensional vectors, policy section, source filename, content hash and embedding model. Retrieval uses pgvector cosine similarity.

The existing LangGraph workflow remains the single guarded path for text and voice. It retains input validation, prompt-injection checks, HR/IT scope checks, employee-ID boundaries, retrieved-document screening, evidence conflict checks, answer-grounding checks, source citations, MCP routing and output PII redaction. The local TTS adapter receives only the redacted final answer.

These controls are deterministic safeguards and heuristics, not a security certification or proof of semantic entailment. The fixed E102 identity is not user authentication. The demo must not be connected to real employee data.

## Tests and evidence

Run the backend unit suite from the repository root:

```bash
python -m pytest -q -c backend/pyproject.toml backend/tests
```

The notebook runs the unit suite before starting its local PostgreSQL and MCP processes, then performs actual local acceptance requests through FastAPI and LangGraph. Those checks verify annual-leave citations, unsupported-policy refusal, E102 balance through MCP/PostgreSQL, E103 denial, direct prompt-injection refusal, out-of-scope refusal, PII redaction, and a generated helpdesk ticket persisted in PostgreSQL.

The microphone-to-STT-to-LangGraph-to-redacted-TTS flow requires an actual interactive microphone session and audible playback. The notebook labels that check as interactive and does not automatically mark it passed. GPU availability, CUDA model loading, local voice model loading, runtime package installation, and audio intelligibility must be recorded from the actual notebook session.

**Current verification boundary:** code and notebook changes are committed as an implementation candidate. No fresh interactive Jupyter/GPU/database/audio session has been executed in this editing environment. Do not interpret a test definition or an older CI result as Phase 5 live acceptance.

## Repository layout

```text
backend/
  app/agent/       Existing LangGraph orchestration and guardrails
  app/api/         FastAPI text and voice boundaries
  app/db/          PostgreSQL schema and synthetic data initialization
  app/mcp/         Independent MCP Streamable HTTP server/client
  app/providers/   Local LLM hardware detection, loading and generation
  app/rag/         Local embeddings and PostgreSQL/pgvector retrieval
  app/voice/       Local STT, audio validation and local TTS
  tests/           Unit, notebook, runtime and service-integration tests
data/policies/     Six synthetic Markdown policy sources
notebooks/         Self-contained notebook and local Gradio process manager
docs/              Architecture and acceptance evidence
frontend/           Optional existing secondary web client
```

No public deployment or permanent hosted infrastructure is claimed.
