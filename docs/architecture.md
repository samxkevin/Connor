# CONNOR architecture

## Primary execution environment

The primary demonstration runs all required components inside one interactive Jupyter runtime:

- PostgreSQL with the actual pgvector extension.
- A separate MCP Streamable HTTP server process.
- FastAPI and the existing LangGraph workflow.
- Local sentence-transformer embeddings and policy retrieval.
- Local answer generation through the existing guarded workflow: `LocalLLMProvider` when hardware allows, grounded extractive fallback otherwise; no remote inference credentials exist.
- Local speech recognition and synthesis.
- A notebook-embedded Gradio Blocks interface, with UI callbacks running in the notebook kernel and making requests only to the loopback API.

The notebook manages process startup, readiness checks, logs, and cleanup. Internal application service listeners use loopback addresses. PostgreSQL and MCP are not exposed as public services. The user-facing Gradio app uses Gradio's temporary HTTPS share tunnel to provide an externally accessible UI link; its same-origin voice routes proxy only to the local guarded API. Answer composition runs locally inside the process; questions and retrieved policy excerpts never leave the machine for generation. Responses remain subject to CONNOR's grounding, citation, refusal and output-redaction checks on both the local-model and extractive paths. No hosted database or Docker daemon is used.

## Request paths

**Text policy request:** inline Gradio text tab → Python callback in the notebook kernel → `POST /api/ask` on configured loopback FastAPI → request validation → existing LangGraph validation/injection/scope checks → local sentence-transformer embedding → PostgreSQL/pgvector cosine retrieval → retrieved-source screening and conflict checks → local generation (temperature zero/fixed seed when an instruction model is loaded, otherwise the grounded extractive fallback over retrieved text) → answer-grounding and citation checks → PII redaction → Gradio renders answer/citations/details.

**Employee lookup or ticket:** Gradio text callback → `POST /api/ask` → same LangGraph validation and authorization path → official MCP SDK Streamable HTTP client → independent MCP process → parameterized PostgreSQL operation → validated tool result → PII redaction → Gradio output. Employee identity is taken from service configuration, never a tool argument. E102/E103 are synthetic records only.

**Continuous voice turn:** user-authorized browser `MediaStream` → Web Audio RMS/VAD and MIME-negotiated `MediaRecorder` → raw non-empty audio bytes to same-origin Gradio session route → bounded session/turn validation and container/audio decoding → Gradio server forwards multipart media and the bounded session context to loopback `POST /api/voice` → faster-whisper transcription → same guarded LangGraph workflow and MCP allowlist → redacted final answer → lazy Kokoro TTS → validated WAV bytes returned through the same-origin route → browser playback and automatic listening resume. Session IDs isolate bounded context; per-session turn locks and a global voice inference lock serialize work; duplicate turn IDs are rejected. Barge-in cancels browser playback and invalidates stale client turns. Ending the session stops microphone tracks, closes audio resources, and deletes session state. The separate **Upload a recording** path remains available and uses the same API. The temporary Gradio share tunnel exposes only this UI origin; keep internal service ports loopback-bound.

## Notebook Gradio behavior

`notebooks/connor_gradio_demo.py` builds a responsive full-width workspace with an animated aurora/grid backdrop, Roboto Serif typography, a pure-black (`#000000`) dark palette, a separately designed light palette, conversational history, source cards, truthful route/tool/refusal activity, an immediate "CONNOR is thinking" status, expandable diagnostics, continuous voice and file-upload modes. Chat submissions are serialized to one in-flight request (identical or overlapping submissions are suppressed with `gr.skip()` before any API call), and Enter sends the composer while Shift+Enter inserts a newline. The animated backdrop lives on a scoped fixed `#connor-glow` layer fed by a cached, rAF-throttled, DPR-aware grid canvas with a debounced resize path and a static reduced-motion draw; the theme MutationObserver only writes the toggle label/ARIA when the value actually changes. Those guards removed the self-triggered observer loop that previously froze the page on text paste and on voice startup. Theme choice persists in browser storage and initially follows the system preference. The voice routes are attached to the Gradio FastAPI app and use same-origin relative requests; they forward to only the existing guarded `/api/ask` and `/api/voice` endpoints. UI callbacks do not duplicate agent logic. The server binds to loopback with Gradio sharing enabled; Gradio prints a temporary public HTTPS URL, while port selection is automatic unless explicitly configured. Keep the notebook runtime active to keep the share link available. Notebook re-execution closes the previous UI and its link before starting another.

Inline rendering and microphone permission depend on the notebook frontend and secure-origin browser permissions. If the interface cannot be rendered or the microphone is denied, errors are shown; the text mode and upload fallback remain available when the API is running.

## Speech model execution

The speech adapters use lazy, cached local weights. faster-whisper attempts CUDA first and falls back to CPU; Kokoro does the same. Audio decoding validates supported containers, duration, finite samples, and non-silence before inference. The voice endpoint passes only the redacted final answer to synthesis. Answer generation is local (`LocalLLMProvider` or the grounded extractive fallback); there is no remote provider and no generation credentials anywhere in the repository or environment contract, and generated responses pass CONNOR's grounding, citation, refusal, and output-redaction safeguards. The referenced LFM-audio2.5pro model was inspected as inspiration only and is not used as a response generator.

## Retrieval and database

The existing database schema is preserved. Notebook initialization enables the `vector` extension, seeds synthetic employee and asset rows idempotently, and initializes the policy chunk table. All six bundled Markdown policies are split by heading, chunked, and embedded with the configured 384-dimensional sentence-transformer. Each indexed chunk retains its source filename, section, content hash, chunk index, and model identifier. PostgreSQL maintains the cosine HNSW index, and retrieval executes actual pgvector similarity queries.

## Process boundaries

- **PostgreSQL:** local database process; the notebook verifies the extension version, schema, synthetic seed rows, configured port, and loopback listener.
- **MCP:** independent service process on loopback. Readiness uses the MCP protocol to initialize a session and discover the allowlisted leave, asset, and ticket tools.
- **FastAPI:** independent local API process on loopback, with configurable `API_PORT`. Readiness requires the policy schema and successful MCP tool discovery.
- **Notebook UI:** Gradio Blocks server and callbacks run in the notebook runtime, bind to loopback, and call only loopback FastAPI. Gradio temporary sharing is enabled for the user-facing UI; repeated execution closes the prior notebook-owned server and ends its old share link.
- **Share link:** Gradio temporary sharing is enabled for the user-facing interface. It does not expose PostgreSQL, MCP, or FastAPI directly; those remain loopback-only. The link exists only while the notebook UI/runtime remains active.

## Safety and evidence limits

The policy answer checks are lexical/numeric grounding heuristics, not formal semantic entailment. Prompt-injection and HR/IT scope checks are deterministic and cannot guarantee complete detection. PII patterns may miss unrecognized formats or over-redact normal text. The fixed E102 context and demo token are not employee authentication. Use synthetic records only.

Automated Gradio callback and API tests use mocked HTTP responses and establish payload handling, not inline browser rendering. The notebook's automated service acceptance makes real local API, database, and MCP calls. GPU model loading and memory measurements are only known after the notebook executes in the target runtime. A genuine uploaded recording, local STT, guarded live response, redaction before TTS, local TTS generation, and audible playback each require interactive verification; none is auto-marked as passed.
