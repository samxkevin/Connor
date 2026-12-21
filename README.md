# CONNOR

**C**onversational **O**perations **N**avigator for **N**eeds, **O**nboarding & **R**esolution.

CONNOR is a synthetic HR/IT helpdesk engineering demonstration. Its primary demonstration is a self-contained notebook using an inline Gradio Blocks interface. PostgreSQL with pgvector, a separate MCP Streamable HTTP process, FastAPI, LangGraph, local embeddings, local speech recognition/synthesis, and the notebook UI run inside the notebook runtime. Answer generation is fully local: the guarded LangGraph RAG/MCP workflow composes answers with a hardware-detected local instruction model when one is available, and otherwise falls back to a grounded extractive generator that uses only retrieved policy text. No remote or paid inference provider is called, and the workflow never silently substitutes one.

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

Open `notebooks/Connor_Gradio_Demo.ipynb` in a Python 3.12 Jupyter environment and run all cells from top to bottom. The notebook installs Gradio 5.50.0 with the local dependencies, then starts local PostgreSQL/pgvector, MCP, embeddings, and FastAPI. Answer generation is local: a local instruction model loads only when hardware allows, with a grounded extractive fallback over retrieved passages otherwise. The API listens on loopback at `API_PORT` (default `8000`); configure `API_PORT` in the kernel environment before starting Jupyter if needed. The interface launches inline with Gradio sharing enabled so the notebook prints a temporary HTTPS share URL that can be opened outside the notebook. The Gradio server itself stays bound to loopback and selects an available port when `GRADIO_SERVER_PORT` is unset. Keep the notebook runtime alive while using the link; stopping the runtime or closing the Gradio app ends it. Re-executing the final cell closes the prior notebook-managed instance and creates a new share link.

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

No Docker daemon or remote database is used. No question or retrieved passage is sent to any remote inference API; generation runs inside the local process. Gradio's temporary share tunnel is enabled only for the UI; API, database and MCP services remain loopback-only. Internet access is needed for package/model downloads and the share tunnel.

## Local answer generation

Answers are composed locally by `LocalLLMProvider` inside the existing guarded workflow. When the runtime has enough memory and a compatible instruction model is available, the model generates at temperature `0` with a fixed seed; otherwise the workflow uses the grounded extractive fallback, which stitches together sentences taken verbatim from the retrieved policy chunks and fails visibly (with coverage diagnostics) when the evidence does not support an answer. Questions and retrieved passages never leave the machine for generation, and CONNOR's grounding, citation, refusal and output-redaction checks apply to both paths. The readiness endpoint reports the active path (`answer_generation: local`, `remote_inference: false`, `answer_prompt_version`). No inference credentials exist anywhere in the repository, environment contract, or browser code.

## Local speech models

- **Policy embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, verified at 384 dimensions before indexing.
- **Speech recognition:** faster-whisper with GPU inference when available and explicit CPU fallback.
- **Speech synthesis:** Kokoro, with GPU inference when available and explicit CPU fallback.

Local language-model weights load lazily and only when hardware detection clears the memory floor; the extractive fallback needs no weights at all. FastAPI fails visibly when neither path can produce a grounded answer. There are no generation credentials to manage, and both paths pass CONNOR's same evidence-grounding, citation and PII-redaction checks.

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

## Hardest engineering challenge

The hardest problem in CONNOR has been keeping **one** guarded workflow correct at the seam where *routing*, *context*, and *grounding* meet — without weakening any safeguard to make a test pass. Three concrete failures shaped the current design:

- **Context contaminated intent.** Intent used to be classified from the contextual query (bounded history + current question), so a prior leave-balance lookup made a follow-up such as "How far in advance must I submit it?" re-route to the balance tool instead of the annual-leave policy. Intent is now decided from the current question alone, while retrieval still receives the bounded, PII-redacted context so pronouns resolve correctly.
- **Scope and equipment phrasings diverged.** Word-list scope matching missed plural/singular asset phrasings ("What assets do I have?"), and asset-like words pulled how-to requests ("How do I request a replacement laptop?") toward the MCP asset tool. The fix is deterministic phrase routing — request/how-to phrasing wins over asset nouns — not a looser scope check and not a retrieval-threshold change.
- **The grounded fallback refused legitimate answers and could not catch unsupported ones by overlap alone.** The extractive path's coverage heuristic inflated its requirement with borrowed history words, and stemming asymmetry ("submitted" vs "submit") broke lexical overlap; meanwhile a cash-payout-on-resignation question could still overlap annual-leave text. Follow-up questions are now scoped to the current turn, the stemmer collapses doubled trailing consonants, and payout-focused questions require payout-focused evidence or refuse visibly.

Each fix was made in routing or question-scoping; prompt-injection, identity, authorization, PII, grounding, citation and refusal checks were left intact, and evidence thresholds were not lowered. A separate cross-cutting trap: destructive integration tests must snapshot and restore the live `policy_chunks` index rather than dropping a user's active policy data.

## Future improvements

- Replace word-list intent/scope classification with a small locally trained intent model, keeping the deterministic guardrails as the outer gate (still fully offline).
- Upgrade grounding from lexical coverage to a local entailment/NLI check so paraphrases neither refuse nor over-accept.
- Measure and publish real local-LLM load/generation benchmarks on target hardware, with load-shedding and answer caching for interactive latency.
- Per-sentence citation mapping in the UI (each answer sentence linked to its source span).
- Human-in-the-loop voice acceptance: scripted mic sessions with recorded ASR transcripts and judged playback, run on a machine with microphone access.
- Hermetic integration fixtures (dedicated throwaway database) instead of snapshot/restore around the shared index.
- Expand the MCP allowlist (e.g., asset detail lookup) behind the same authenticated-employee boundary.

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
