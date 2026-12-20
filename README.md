# CONNOR

**C**onversational **O**perations **N**avigator for **N**eeds, **O**nboarding & **R**esolution.

CONNOR is a synthetic HR/IT helpdesk engineering demonstration. Its primary demonstration is a self-contained notebook using an inline Gradio Blocks interface. PostgreSQL with pgvector, a separate MCP Streamable HTTP process, FastAPI, LangGraph, local embeddings, local speech recognition/synthesis, and the notebook UI run inside the notebook runtime. Answer generation uses the deterministic local model by default; an optional Cohere API integration can be enabled with a server-side `COHERE_API_KEY` environment variable.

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

Application services remain loopback-only. Gradio creates a temporary HTTPS share link for the user-facing notebook UI; browser audio goes to same-origin routes on that UI, whose Python callbacks forward to the existing loopback FastAPI service. Browser code never calls database or MCP ports directly.

## First run: embedded Gradio interface

Open `notebooks/Connor_Gradio_Demo.ipynb` in a Python 3.12 Jupyter environment and run all cells from top to bottom. The notebook installs Gradio 5.50.0 with the local dependencies, then starts local PostgreSQL/pgvector, MCP, embeddings, the local model benchmark, and FastAPI. The API listens on loopback at `API_PORT` (default `8000`); configure `API_PORT` in the kernel environment before starting Jupyter if needed. The interface launches inline with Gradio sharing enabled so the notebook prints a temporary HTTPS share URL that can be opened outside the notebook. The Gradio server itself stays bound to loopback and selects an available port when `GRADIO_SERVER_PORT` is unset. Keep the notebook runtime alive while using the link; stopping the runtime or closing the Gradio app ends it. Re-executing the final cell closes the prior notebook-managed instance and creates a new share link.

**Text demonstration:** in the **Text conversation** tab, enter a question and press **Send** (or Enter). The Python callback posts JSON to the existing `POST /api/ask`; the interface shows the answer, citations/source paths, route, refusal state, MCP tools, and request status.

**Continuous voice:** open **Continuous voice**, start a session, and grant microphone permission. Browser VAD segments utterances, transfers the actual MediaRecorder bytes to same-origin UI routes, and displays live level feedback, transcript, answer, citations, route, and tool activity. Local faster-whisper ASR and Kokoro TTS surround the same guarded `/api/voice` path used by uploads. It resumes listening after each answer; speaking during playback interrupts it. **Upload a recording** remains as a fallback for WAV, MP3, WebM, OGG, MP4, or M4A where the installed decoder supports the codec.

The interface provides a persistent Light/Dark switch, conversation history, citation cards, actual route/tool/refusal details, expandable diagnostics, microphone states, and responsive full-width layout. Dark mode uses pitch-black surfaces; both themes use Roboto Serif and a layered animated aurora/grid background. Theme preference is saved in browser local storage. The temporary Gradio share tunnel exposes the UI only; application data services remain loopback-only. Launch exceptions are printed with their traceback. Automated tests do not prove notebook-browser rendering or live speech/model behavior.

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
11. Gradio Blocks conversation UI, continuous microphone voice mode, and recorded-audio fallback.

The database startup cell targets a Debian/Ubuntu-style Linux runtime with package-manager access. It installs PostgreSQL and builds the matching pgvector extension from source if unavailable. Unsupported or restricted runtimes stop with the unmet prerequisite; the notebook does not substitute a remote database.

No Docker daemon or remote database is used. The optional Cohere integration sends only PII-redacted questions and retrieved passages to its API when `COHERE_API_KEY` is set; otherwise answer generation remains local. Cohere usage may consume account credits. Gradio's temporary share tunnel is enabled only for the UI; API, database and MCP services remain loopback-only. Internet access is needed for package/model downloads and the share tunnel.

## Answer generation and optional Cohere configuration

The local backend is the default and uses greedy decoding for repeatable generation. To opt into Cohere, configure `COHERE_API_KEY` in the Python process environment **before starting FastAPI**; never paste credentials into notebook source, a tracked file, browser code, or a URL. For an interactive notebook, run this in a temporary cell before the FastAPI startup cell, then do not save the entered value or cell output:

```python
import getpass, os
os.environ["COHERE_API_KEY"] = getpass.getpass("Cohere API key: ")
```

`COHERE_MODEL` can select another model available to the account; the default is `command-a-03-2025`. The request uses temperature `0` and seed `42`, but remote model output can still vary across provider/model revisions. Only PII-redacted questions and retrieved policy text are sent, and CONNOR's answer grounding, citation, refusal, and output-redaction checks still apply. Remote use may consume account credits. A key pasted into chat or logs should be revoked and replaced before configuring the runtime.

## Local models

- **Policy embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, verified at 384 dimensions before indexing.
- **Local LLM:** Qwen2.5 instruction-tuned 1.5B in four-bit mode when detected free GPU memory is at least 8 GB; the 0.5B model is selected for smaller GPUs; CPU-only environments use the compact model in float32 only when available system memory is sufficient.
- **Speech recognition:** faster-whisper with GPU inference when available and explicit CPU fallback.
- **Speech synthesis:** Kokoro, with GPU inference when available and explicit CPU fallback.

Local model weights are loaded in the notebook runtime. The notebook performs a real generation benchmark in a short-lived process and records hardware, selected model, load time, model footprint, generation time, and CUDA peak allocation where available. When `COHERE_API_KEY` is configured in the FastAPI process environment, Cohere Command A is used instead for answer composition with temperature zero and a fixed seed. The credential is never read by browser code or included in the notebook/repository. Both answer paths retain the same evidence-grounding, citation and PII-redaction checks.

## Data and guardrails

The notebook seeds only synthetic E102/E103 employee rows and the demo laptop asset. It indexes all six Markdown files in `data/policies/` using local sentence-transformer embeddings. PostgreSQL stores the 384-dimensional vectors, policy section, source filename, content hash, and embedding model. Retrieval uses pgvector cosine similarity.

The existing LangGraph workflow remains the single guarded path for text and voice. It retains input validation, prompt-injection checks (including prior user turns), HR/IT scope checks, employee-ID boundaries, retrieved-document screening, evidence conflict checks, answer grounding, citations, MCP routing, and output PII redaction. Bounded, per-session, PII-redacted conversation context supports follow-ups without mixing separate sessions. Local TTS receives only the final redacted answer. Voice turns use the existing FastAPI `/api/voice` endpoint; the UI does not implement helpdesk rules.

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
  app/voice/       Lazy local STT, audio validation and local TTS
  tests/           Unit, notebook, runtime and service-integration tests
data/policies/     Six synthetic Markdown policy sources
notebooks/         Notebook UI, theme system, microphone transport and session manager
docs/              Architecture and acceptance evidence
frontend/           Optional existing secondary web client
```

No public deployment or permanent hosted infrastructure is claimed.
