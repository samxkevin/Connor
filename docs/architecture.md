# CONNOR architecture

## Primary execution environment

The primary demonstration runs all required components inside one interactive Jupyter runtime:

- PostgreSQL with the actual pgvector extension.
- A separate MCP Streamable HTTP server process.
- FastAPI and the existing LangGraph workflow.
- Local sentence-transformer embeddings and policy retrieval.
- Local instruction-tuned LLM inference.
- Local speech recognition and synthesis.
- A notebook-native `ipywidgets` interface. The browser and kernel communicate through the normal Jupyter widget mechanism; only the kernel calls the loopback API.

The notebook manages process startup, readiness checks, logs, and cleanup. Internal application service listeners use loopback addresses. PostgreSQL and MCP are not exposed as public services. No external API, hosted database, Docker daemon, API key, tunnel, reverse proxy, or paid inference service is part of the primary demonstration.

## Request paths

**Text policy request:** notebook text widget → Jupyter widget comm → Python kernel → `POST /api/ask` on configured loopback FastAPI → request validation → existing LangGraph validation/injection/scope checks → local sentence-transformer embedding → PostgreSQL/pgvector cosine retrieval → retrieved-source screening and conflict checks → local LLM generation → answer-grounding and citation checks → PII redaction → kernel renders answer/citations/details in notebook output.

**Employee lookup or ticket:** notebook text widget → kernel → `POST /api/ask` → same LangGraph validation and authorization path → official MCP SDK Streamable HTTP client → independent MCP process → parameterized PostgreSQL operation → validated tool result → PII redaction → notebook output. Employee identity is taken from service configuration, never a tool argument. E102/E103 are synthetic records only.

**Uploaded voice request:** a human records an audio file on their device and uploads it with the notebook file-upload widget → bytes travel through Jupyter widget comms to the Python kernel → kernel posts multipart file bytes to `POST /api/voice` on configured loopback FastAPI → MIME/size/audio decoding checks → local faster-whisper transcription → the same guarded LangGraph request function used by text → local policy retrieval and MCP operations as routed → PII-redacted answer → local Kokoro synthesis → response transcript, citations/details, and WAV bytes returned to the kernel → inline notebook audio player. No browser microphone recording, direct browser request to the API port, browser speech-recognition, remote TTS, public URL, or tunnel is configured.

## Notebook widget behavior

`notebooks/connor_widgets.py` builds the text control, separate submit button, single-file upload control, separate voice submit button, transcript/answer/citation/detail outputs, and inline WAV player. It accepts the ipywidgets 8 tuple-style upload value and the older mapping-style value, extracts actual file bytes, enforces the 20 MiB API input limit, and maps WAV/MP3/WebM/MP4/M4A extensions to FastAPI-supported MIME types. It does not write uploads or response audio to visible temporary paths, and it does not display base64 as text. The UI uses only loopback API URLs and honors the configured `API_PORT`.

If the notebook frontend lacks widget-manager support, controls may not render. The notebook reports this requirement in its instructions and does not silently fall back to a public interface. The retained Gradio helper is an optional secondary UI only for an environment with a verified authenticated route to its loopback listener; generic remote Jupyter does not guarantee that route.

## Local model execution

The local LLM adapter detects CUDA availability, GPU name, free VRAM and available system RAM. It chooses a 1.5B four-bit instruction model for suitable GPU memory, a 0.5B four-bit model for more limited GPUs, and a 0.5B float32 model on CPU only when available memory permits. It loads model weights into the runtime, performs actual generation, and reports measured model memory, load time, generation time, and CUDA peak allocation. Missing quantization support, insufficient memory, and download/model failures stop with explicit errors.

The speech adapters use local model weights. Speech recognition attempts CUDA first when available and falls back to CPU when initialization fails; synthesis follows the same GPU/CPU selection. Audio decoding validates duration, sample values, and non-silent content before inference. The voice endpoint passes only the redacted response to synthesis.

## Retrieval and database

The existing database schema is preserved. Notebook initialization enables the `vector` extension, seeds synthetic employee and asset rows idempotently, and initializes the policy chunk table. All six bundled Markdown policies are split by heading, chunked, and embedded with the configured 384-dimensional sentence-transformer. Each indexed chunk retains its source filename, section, content hash, chunk index, and model identifier. PostgreSQL maintains the cosine HNSW index, and retrieval executes actual pgvector similarity queries.

## Process boundaries

- **PostgreSQL:** local database process; the notebook verifies the extension version, schema, synthetic seed rows, configured port, and loopback listener.
- **MCP:** independent service process on loopback. Readiness uses the MCP protocol to initialize a session and discover the allowlisted leave, asset, and ticket tools.
- **FastAPI:** independent local API process on loopback, with configurable `API_PORT`. Readiness requires the policy schema and successful MCP tool discovery.
- **Notebook UI:** widget callbacks execute in the Python kernel and send requests only to loopback FastAPI.
- **Optional Gradio:** secondary helper only; remote access requires an independently verified authenticated notebook proxy. It is not used by the primary notebook path.

## Safety and evidence limits

The policy answer checks are lexical/numeric grounding heuristics, not formal semantic entailment. Prompt-injection and HR/IT scope checks are deterministic and cannot guarantee complete detection. PII patterns may miss unrecognized formats or over-redact normal text. The fixed E102 context and demo token are not employee authentication. Use synthetic records only.

Automated widget and API tests use mocked HTTP responses and establish payload handling, not browser rendering. The notebook's automated service acceptance makes real local API, database, and MCP calls. GPU model loading and memory measurements are only known after the notebook executes in the target runtime. A genuine uploaded recording, local STT, guarded live response, redaction before TTS, local TTS generation, and audible playback each require interactive verification; none is auto-marked as passed.
