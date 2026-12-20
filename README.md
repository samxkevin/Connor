# CONNOR

**C**onversational **O**perations **N**avigator for **N**eeds, **O**nboarding & **R**esolution.

CONNOR is a synthetic HR/IT helpdesk engineering demonstration. Its primary demonstration is a self-contained notebook using standard Jupyter widgets. PostgreSQL with pgvector, a separate MCP Streamable HTTP process, FastAPI, LangGraph, local embeddings, local LLM inference, local speech recognition/synthesis, and the notebook UI run inside the notebook runtime.

> **Synthetic data only.** E102 and E103 are demonstration employee records. The fixed E102 context is not employee authentication or authorization for real employee data. Do not use real HR records.

## Phase 5 architecture

```mermaid
flowchart TB
  B[Notebook browser output: ipywidgets]
  K[Jupyter Python kernel]
  API[FastAPI on loopback, configured API_PORT]
  LG[Existing guarded LangGraph workflow]
  LLM[Local instruction model]
  STT[Local speech recognition]
  TTS[Local speech synthesis]
  RAG[Local embedding and retrieval]
  PG[(Local PostgreSQL + pgvector)]
  MCP[MCP Streamable HTTP process on 127.0.0.1:8001]
  B <-->|Jupyter widget comms; uploaded file bytes| K
  K -->|POST /api/ask or /api/voice| API
  API --> LG
  LG --> RAG
  RAG <--> PG
  LG --> LLM
  LG --> MCP
  MCP <--> PG
  API --> STT
  API --> TTS
  API -->|answer, citations, transcript, WAV bytes| K
  K -->|widget text and inline audio output| B
  K --- PG
  K --- MCP
```

All application service listeners remain loopback-only. The browser interacts with widget controls through the normal Jupyter widget mechanism; it does not issue HTTP requests to service ports. The Python kernel sends requests to the configured local FastAPI endpoint. No tunnel, reverse proxy, public listener, sharing URL, or named notebook-host integration is used.

## First run: notebook-native interface

Open `notebooks/Connor_Gradio_Demo.ipynb` in a Python 3 Jupyter environment and run all cells from top to bottom. The runtime installs `ipywidgets` with the other notebook dependencies and then starts local PostgreSQL/pgvector, MCP, embeddings, the local model benchmark, and FastAPI. The API listens on loopback at `API_PORT` (default `8000`); configure `API_PORT` in the kernel environment before starting Jupyter if a different local port is needed. The last cell displays the primary notebook-native interface.

**Text demonstration:** enter a question in **Question** and press **Submit text**. The kernel posts JSON to `POST /api/ask`; the output shows the answer, citations, route, refusal status, and MCP tool names.

**Voice demonstration:** record a genuine audio sample on your device using a voice you are comfortable sharing, then upload the file using **Choose recorded audio** and press **Submit uploaded audio**. WAV, MP3, WebM, MP4, and M4A are accepted by the widget where the installed local decoder supports the codec. The Python kernel submits the bytes as multipart form data to `POST /api/voice`. The returned transcript, guarded answer, citations/details, and inline generated WAV player appear in the notebook. The widget does not record from the browser microphone.

If the Jupyter frontend cannot render widgets, it lacks widget-manager support; use a Jupyter frontend with standard ipywidgets support. There is no public-UI fallback. The existing Gradio module remains optional (`backend[gradio-ui]`) for environments with a verified authenticated route to the local service; it is not the primary notebook interface and is not guaranteed to work in generic remote Jupyter.

The notebook is ordered as follows:

1. Hardware and runtime detection.
2. Dependency installation, including notebook widgets without replacing the existing CUDA PyTorch build.
3. Repository checkout and automated unit tests.
4. Local PostgreSQL and actual pgvector installation/startup.
5. Existing schema initialization and synthetic E102/E103 records.
6. Separate MCP startup, protocol discovery, E102 balance and IT asset tool calls.
7. Local sentence-transformer initialization, six-policy indexing and vector-similarity retrieval.
8. Local instruction model selection, real model load and generation benchmark.
9. FastAPI startup and readiness checks on configurable `API_PORT`.
10. Automated integration and acceptance checks.
11. Notebook-native text and human-recorded audio-file interface.

The database startup cell targets a Debian/Ubuntu-style Linux runtime with package-manager access. It installs PostgreSQL and builds the matching pgvector extension from source if unavailable. Unsupported or restricted runtimes stop with the unmet prerequisite; the notebook does not substitute a remote database.

No Docker daemon, remote database, hosted API URL, API key, paid inference endpoint, public listener, tunnel, or Gradio share URL is required. Internet access is needed for initial open-source package and model-weight downloads. Inference remains local; there is no remote fallback.

## Local models

- **Policy embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, verified at 384 dimensions before indexing.
- **Local LLM:** Qwen2.5 instruction-tuned 1.5B in four-bit mode when detected free GPU memory is at least 8 GB; the 0.5B model is selected for smaller GPUs; CPU-only environments use the compact model in float32 only when available system memory is sufficient.
- **Speech recognition:** faster-whisper with GPU inference when available and explicit CPU fallback.
- **Speech synthesis:** Kokoro, with GPU inference when available and explicit CPU fallback.

Model weights are loaded in the notebook runtime. The notebook performs a real generation benchmark in a short-lived process and records hardware, selected model, load time, model footprint, generation time, and CUDA peak allocation where available. Load or inference errors are reported; there is no external-provider fallback.

## Data and guardrails

The notebook seeds only synthetic E102/E103 employee rows and the demo laptop asset. It indexes all six Markdown files in `data/policies/` using local sentence-transformer embeddings. PostgreSQL stores the 384-dimensional vectors, policy section, source filename, content hash, and embedding model. Retrieval uses pgvector cosine similarity.

The existing LangGraph workflow remains the single guarded path for text and voice. It retains input validation, prompt-injection checks, HR/IT scope checks, employee-ID boundaries, retrieved-document screening, evidence conflict checks, answer-grounding checks, source citations, MCP routing, and output PII redaction. The local TTS adapter receives only the redacted final answer. Voice uses the existing FastAPI `/api/voice` endpoint; notebook widgets do not implement helpdesk logic.

These controls are deterministic safeguards and heuristics, not a security certification or proof of semantic entailment. The fixed E102 identity is not user authentication. The demo must not be connected to real employee data.

## Tests and evidence

Run the backend suite from the repository root:

```bash
python -m pytest -q -c backend/pyproject.toml backend/tests
```

The notebook also runs unit tests before starting its local database and MCP processes, then performs local acceptance requests through FastAPI and LangGraph. Those checks verify annual-leave citations, unsupported-policy refusal, E102 balance through MCP/PostgreSQL, E103 denial, prompt-injection and out-of-scope refusals, PII redaction, and a generated ticket persisted in PostgreSQL.

Voice acceptance must record each stage separately: (1) a genuine human-recorded file was uploaded, (2) local STT produced and was checked against the recording, (3) the guarded workflow returned its answer/citations/route/refusal/tool details, (4) PII redaction was applied before TTS, (5) local TTS generated the WAV, and (6) the WAV was played and judged intelligible. Mocked tests, widget construction, and API fixtures do not verify these live stages.

**Verification boundary:** no fresh interactive Jupyter/GPU/database/voice session is implied by automated test results. Do not infer real model download/generation, local STT/TTS, browser widget rendering, or audible playback from unit tests or CI.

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
notebooks/         Notebook, native widget UI, and optional Gradio helper
docs/              Architecture and acceptance evidence
frontend/           Optional existing secondary web client
```

No public deployment or permanent hosted infrastructure is claimed.
