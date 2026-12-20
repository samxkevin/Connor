# CONNOR architecture

## Primary execution environment

The primary demonstration runs all required components inside one interactive Jupyter runtime:

- PostgreSQL with the actual pgvector extension.
- A separate MCP Streamable HTTP server process.
- FastAPI and the existing LangGraph workflow.
- Local sentence-transformer embeddings and policy retrieval.
- Local instruction-tuned LLM inference.
- Local speech recognition and synthesis.
- A notebook-embedded Gradio Blocks interface, with UI callbacks running in the notebook kernel and making requests only to the loopback API.

The notebook manages process startup, readiness checks, logs, and cleanup. Internal application service listeners use loopback addresses. PostgreSQL and MCP are not exposed as public services. No external API, hosted database, Docker daemon, API key, tunnel, reverse proxy, or paid inference service is part of the primary demonstration.

## Request paths

**Text policy request:** inline Gradio text tab → Python callback in the notebook kernel → `POST /api/ask` on configured loopback FastAPI → request validation → existing LangGraph validation/injection/scope checks → local sentence-transformer embedding → PostgreSQL/pgvector cosine retrieval → retrieved-source screening and conflict checks → local LLM generation → answer-grounding and citation checks → PII redaction → Gradio renders answer/citations/details.

**Employee lookup or ticket:** Gradio text callback → `POST /api/ask` → same LangGraph validation and authorization path → official MCP SDK Streamable HTTP client → independent MCP process → parameterized PostgreSQL operation → validated tool result → PII redaction → Gradio output. Employee identity is taken from service configuration, never a tool argument. E102/E103 are synthetic records only.

**Uploaded voice request:** a human records an audio file on their device and uploads it through Gradio's file control → Python callback posts multipart file bytes to `POST /api/voice` on configured loopback FastAPI → MIME/size/audio decoding checks → local faster-whisper transcription → the same guarded LangGraph request function used by text → local policy retrieval and MCP operations as routed → PII-redacted answer → local Kokoro synthesis → response transcript, citations/details, and WAV bytes returned to the callback → Gradio audio output. This interface does not record from a microphone. Browser code does not call the API port; no browser speech-recognition or remote TTS is configured. A temporary Gradio share URL exposes only the UI for the requested demonstration; callbacks continue to call loopback FastAPI.

## Notebook Gradio behavior

`notebooks/connor_gradio_demo.py` constructs the `gr.Blocks` interface with distinct text and uploaded-audio tabs. It calls only the existing `/api/ask` and `/api/voice` routes, surfaces API failures in status fields, displays citation source metadata and route/refusal/tool details, validates upload type/size and returned WAV data, and does not implement helpdesk rules. Gradio is pinned to version 5.50.0 for launch compatibility. The notebook launches inline with Gradio sharing enabled and binds the server to loopback; a module-level manager closes the prior notebook-owned server before re-execution. Gradio’s temporary share URL is available while the notebook runtime remains active.

Inline rendering depends on the notebook frontend's support for the Gradio inline frame and its local port routing. If the local notebook iframe route is unavailable, the temporary Gradio share URL is the intended browser entry point. Launch errors are displayed.

## Local model execution

The local LLM adapter detects CUDA availability, GPU name, free VRAM and available system RAM. It chooses a 1.5B four-bit instruction model for suitable GPU memory, a 0.5B four-bit model for more limited GPUs, and a 0.5B float32 model on CPU only when available memory permits. It loads model weights into the runtime, performs actual generation, and reports measured model memory, load time, generation time, and CUDA peak allocation. Missing quantization support, insufficient memory, and download/model failures stop with explicit errors.

The speech adapters use local model weights. Speech recognition attempts CUDA first when available and falls back to CPU when initialization fails; synthesis follows the same GPU/CPU selection. Audio decoding validates duration, sample values, and non-silent content before inference. The voice endpoint passes only the redacted response to synthesis.

## Retrieval and database

The existing database schema is preserved. Notebook initialization enables the `vector` extension, seeds synthetic employee and asset rows idempotently, and initializes the policy chunk table. All six bundled Markdown policies are split by heading, chunked, and embedded with the configured 384-dimensional sentence-transformer. Each indexed chunk retains its source filename, section, content hash, chunk index, and model identifier. PostgreSQL maintains the cosine HNSW index, and retrieval executes actual pgvector similarity queries.

## Process boundaries

- **PostgreSQL:** local database process; the notebook verifies the extension version, schema, synthetic seed rows, configured port, and loopback listener.
- **MCP:** independent service process on loopback. Readiness uses the MCP protocol to initialize a session and discover the allowlisted leave, asset, and ticket tools.
- **FastAPI:** independent local API process on loopback, with configurable `API_PORT`. Readiness requires the policy schema and successful MCP tool discovery.
- **Notebook UI:** Gradio Blocks server and callbacks run in the notebook runtime, bind to loopback, and call only loopback FastAPI. A temporary share URL exposes the UI only; repeated execution closes the prior notebook-owned server.
- **Public sharing:** Gradio can create a temporary share URL for the demonstration. It exposes the UI only; backend services remain loopback-bound. Anyone with the URL can submit questions, so use synthetic demo data and keep the notebook runtime active.

## Safety and evidence limits

The policy answer checks are lexical/numeric grounding heuristics, not formal semantic entailment. Prompt-injection and HR/IT scope checks are deterministic and cannot guarantee complete detection. PII patterns may miss unrecognized formats or over-redact normal text. The fixed E102 context and demo token are not employee authentication. Use synthetic records only.

Automated Gradio callback and API tests use mocked HTTP responses and establish payload handling, not inline browser rendering. The notebook's automated service acceptance makes real local API, database, and MCP calls. GPU model loading and memory measurements are only known after the notebook executes in the target runtime. A genuine uploaded recording, local STT, guarded live response, redaction before TTS, local TTS generation, and audible playback each require interactive verification; none is auto-marked as passed.
