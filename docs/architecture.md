# CONNOR architecture

## Primary execution environment

The primary demonstration runs all required components inside one interactive Jupyter runtime:

- PostgreSQL with the actual pgvector extension.
- A separate MCP Streamable HTTP server process.
- FastAPI and the existing LangGraph workflow.
- Local sentence-transformer embeddings and policy retrieval.
- Local instruction-tuned LLM inference.
- Local speech recognition and synthesis.
- Gradio text and microphone interface.

The notebook manages process startup, readiness checks, logs, and cleanup. Internal service listeners use loopback addresses. PostgreSQL and MCP are not exposed as public services. No external API, hosted database, Docker daemon, API key or paid inference service is part of the primary demonstration.

## Request paths

**Text policy request:** Gradio → FastAPI request validation → existing LangGraph validation/injection/scope checks → local sentence-transformer embedding → PostgreSQL/pgvector cosine retrieval → retrieved-source screening and conflict checks → local LLM generation → answer-grounding and citation checks → PII redaction → Gradio.

**Employee lookup or ticket:** Gradio → FastAPI → same LangGraph validation and authorization path → official MCP SDK Streamable HTTP client → independent MCP process → parameterized PostgreSQL operation → validated tool result → PII redaction → Gradio. Employee identity is taken from service configuration, never a tool argument. E102/E103 are synthetic records only.

**Voice:** Gradio microphone upload → MIME/size/audio decoding checks → local faster-whisper transcription → the same FastAPI/LangGraph request function used by text → output PII redaction → local Kokoro synthesis using only the redacted answer → WAV playback in Gradio. No browser speech-recognition or remote TTS fallback is configured.

## Local model execution

The local LLM adapter detects CUDA availability, GPU name, VRAM and system RAM. It chooses a 1.5B four-bit instruction model for suitable GPU memory, a 0.5B four-bit model for more limited GPUs, and a 0.5B float32 model on CPU when memory permits. It loads model weights into the runtime, performs actual generation and reports measured model memory, load time, generation time and CUDA peak allocation. Missing quantization support, insufficient memory and download/model failures stop with explicit errors.

The speech adapters use local model weights. Speech recognition attempts CUDA first when available and falls back to CPU when practical; synthesis follows the same GPU/CPU selection. Audio decoding validates duration, sample values and non-silent content before inference. The voice endpoint passes only the redacted response to synthesis.

## Retrieval and database

The existing database schema is preserved. Notebook initialization enables the `vector` extension, seeds synthetic employee and asset rows idempotently, and initializes the policy chunk table. All six bundled Markdown policies are split by heading, chunked and embedded with the configured 384-dimensional sentence-transformer. Each indexed chunk retains its source filename, section, content hash, chunk index and model identifier. PostgreSQL maintains the cosine HNSW index, and retrieval executes actual pgvector similarity queries.

## Process boundaries

- **PostgreSQL:** local database process; the notebook verifies the extension version, schema and synthetic seed rows.
- **MCP:** independent service process on loopback. Readiness uses the MCP protocol to initialize a session and discover the allowlisted leave, asset and ticket tools.
- **FastAPI:** independent local API process on loopback. Readiness requires the policy schema and successful MCP tool discovery.
- **Gradio:** local UI with `share=False`. The interface calls only the local API.

## Safety and evidence limits

The policy answer checks are lexical/numeric grounding heuristics, not formal semantic entailment. Prompt-injection and HR/IT scope checks are deterministic and cannot guarantee complete detection. PII patterns may miss unrecognized formats or over-redact normal text. The fixed E102 context and demo token are not employee authentication. Use synthetic records only.

The notebook's automated acceptance checks make real local API, database and MCP calls. They are distinct from unit tests that inject deterministic collaborators. GPU model loading and memory measurements are only known after the notebook executes in the target runtime. Human microphone recording and audible TTS review require interactive verification; the notebook does not mark those as passed automatically.
