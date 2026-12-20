# CONNOR

**C**onversational **O**perations **N**avigator for **N**eeds, **O**nboarding & **R**esolution.

CONNOR is a synthetic HR/IT helpdesk engineering demonstration. Its primary demonstration is a self-contained notebook using an inline Gradio Blocks interface. PostgreSQL with pgvector, a separate MCP Streamable HTTP process, FastAPI, LangGraph, local embeddings, local LLM inference, local speech recognition/synthesis, and the notebook UI run inside the notebook runtime.

> **Synthetic data only.** E102 and E103 are demonstration employee records. The fixed E102 context is not employee authentication or authorization for real employee data. Do not use real HR records.

## Phase 5 architecture

```mermaid
flowchart TB
  B[Notebook-embedded Gradio Blocks]
  K[Jupyter Python kernel]
  API[FastAPI on loopback, configured API_PORT]
  LG[Existing guarded LangGraph workflow]
  LLM[Local instruction model]
  STT[Local speech recognition]
  TTS[Local speech synthesis]
  RAG[Local embedding and retrieval]
  PG[(Local PostgreSQL + pgvector)]
  MCP[MCP Streamable HTTP process on 127.0.0.1:8001]
  B <-->|Gradio UI events and results| K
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
  K -->|Gradio answer, citations and audio output| B
  K --- PG
  K --- MCP
```

Application service listeners remain loopback-only. The notebook Gradio UI optionally exposes a temporary public share URL for demonstration; its Python callbacks send requests to the configured loopback FastAPI endpoint, and browser-side code does not call API, MCP, or database ports directly. Anyone with the temporary share URL can access the demo, so use synthetic data only and keep the notebook runtime running during the demonstration.

## First run: embedded Gradio interface

Open `notebooks/Connor_Gradio_Demo.ipynb` in a Python 3.12 Jupyter environment and run all cells from top to bottom. The notebook installs Gradio 5.50.0 with the local dependencies, then starts local PostgreSQL/pgvector, MCP, embeddings, the local model benchmark, and FastAPI. The API listens on loopback at `API_PORT` (default `8000`); configure `API_PORT` in the kernel environment before starting Jupyter if needed. The final cell launches `gr.Blocks` inline with Gradio sharing enabled and binds the Gradio server to loopback; Gradio provides a temporary share URL (typically expiring after one week). Re-executing the cell closes the notebook-managed prior Gradio instance first.

**Text demonstration:** in the **Text question** tab, enter a question and press **Submit question**. The Python callback posts JSON to the existing `POST /api/ask`; the interface shows the answer, citations/source paths, route, refusal state, MCP tools, and request status.

**Audio demonstration:** record a sample on your device, then upload it in **Upload recorded audio** and press **Submit audio**. WAV, MP3, WebM, MP4, and M4A are supported where the local decoder supports the codec. The callback sends multipart data to the existing `POST /api/voice`; the interface displays transcript, guarded answer, citations/details, and returned WAV playback. The Gradio interface does not record from a microphone.

The browser communicates with the Gradio interface only; the Python callback sends requests to the loopback FastAPI service. The UI uses Gradio’s temporary public share link for external demonstration; the link works only while the notebook runtime and app remain active. No paid hosting or third-party widget manager is needed. A notebook frontend must be able to render inline Gradio output. Launch exceptions are printed in the final cell. Construction and CI tests do not prove that a remote notebook browser can render the iframe or that local model/audio inference works.

The notebook is ordered as follows:

1. Hardware and runtime detection.
2. Dependency installation, including Gradio without replacing the existing CUDA PyTorch build.
3. Repository checkout and automated unit tests.
4. Local PostgreSQL and actual pgvector installation/startup.
5. Existing schema initialization and synthetic E102/E103 records.
6. Separate MCP startup, protocol discovery, E102 balance and IT asset tool calls.
7. Local sentence-transformer initialization, six-policy indexing and vector-similarity retrieval.
8. Local instruction model selection, real model load and generation benchmark.
9. FastAPI startup and readiness checks on configurable `API_PORT`.
10. Automated integration and acceptance checks.
11. Gradio Blocks text and human-recorded audio-file interface.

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

The existing LangGraph workflow remains the single guarded path for text and voice. It retains input validation, prompt-injection checks, HR/IT scope checks, employee-ID boundaries, retrieved-document screening, evidence conflict checks, answer-grounding checks, source citations, MCP routing, and output PII redaction. The local TTS adapter receives only the redacted final answer. Voice uses the existing FastAPI `/api/voice` endpoint; Gradio callbacks do not implement helpdesk logic.

These controls are deterministic safeguards and heuristics, not a security certification or proof of semantic entailment. The fixed E102 identity is not user authentication. The demo must not be connected to real employee data.

## Tests and evidence

Run the backend suite from the repository root:

```bash
python -m pytest -q -c backend/pyproject.toml backend/tests
```

The notebook also runs unit tests before starting its local database and MCP processes, then performs local acceptance requests through FastAPI and LangGraph. Those checks verify annual-leave citations, unsupported-policy refusal, E102 balance through MCP/PostgreSQL, E103 denial, prompt-injection and out-of-scope refusals, PII redaction, and a generated ticket persisted in PostgreSQL.

Voice acceptance must record each stage separately: (1) a genuine human-recorded file was uploaded, (2) local STT produced and was checked against the recording, (3) the guarded workflow returned its answer/citations/route/refusal/tool details, (4) PII redaction was applied before TTS, (5) local TTS generated the WAV, and (6) the WAV was played and judged intelligible. Mocked tests, Gradio construction, and API fixtures do not verify these live stages.

**Verification boundary:** no fresh interactive Jupyter/GPU/database/voice session is implied by automated test results. Do not infer real model download/generation, local STT/TTS, inline Gradio rendering, or audible playback from unit tests or CI.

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
notebooks/         Notebook and Gradio Blocks API client
docs/              Architecture and acceptance evidence
frontend/           Optional existing secondary web client
```

No public deployment or permanent hosted infrastructure is claimed.
