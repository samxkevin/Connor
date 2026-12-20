# CONNOR Phase 5 acceptance checklist

**Scope:** self-contained notebook execution of the synthetic CONNOR demonstration. Record evidence against the exact branch HEAD used for the interactive run. Never use real employee information.

## Repository and portability

- [ ] Notebook opens in a clean Python 3.12 Jupyter runtime with Gradio 5.50.0 available for inline launch.
- [ ] Notebook cells execute in order without manual source edits or external API configuration.
- [ ] No named notebook-host SDK, secret store, or runtime-specific dependency is required.
- [ ] PostgreSQL, MCP, and FastAPI listeners bind to loopback only; API calls honor `API_PORT`.
- [ ] Primary interface is a custom Gradio Blocks conversational workspace, launched inline with Gradio temporary sharing enabled; callbacks call FastAPI, not database/MCP ports.
- [ ] Gradio prints an HTTPS share URL; API/database/MCP remain loopback-only and the temporary link expires when the runtime/UI stops.
- [ ] Process startup is idempotent and cleanup only terminates processes started by the notebook.
- [ ] Logs and runtime artifacts stay in ignored local folders.

## Local runtime components

| Component | Required evidence | Status before interactive run |
|---|---|---|
| PostgreSQL | Local process, connection and version recorded | NOT RUN |
| pgvector | Actual extension installed/enabled; extension version and `vector(384)` column verified | NOT RUN |
| Synthetic data | E102/E103 rows and E102 demo asset queried from PostgreSQL | NOT RUN |
| MCP | Separate process; Streamable HTTP session initialization and real tool discovery | NOT RUN |
| FastAPI | Local process and `/health/ready` succeeds only after DB and MCP are ready | NOT RUN |
| Embeddings | Six Markdown sources indexed with actual 384-dimensional sentence-transformer output | NOT RUN |
| Vector retrieval | Real pgvector similarity query returns source filename and section | NOT RUN |
| Local LLM | Selected model, hardware, load time, memory footprint, generation time and CUDA peak recorded | NOT RUN |
| Gradio interface | Inline Blocks renders; text and audio tabs, status, citations and response controls are visible | NOT RUN |

## Automated acceptance checks

The notebook's Section 10 executes real requests through FastAPI and LangGraph and checks these outcomes:

| Check | Acceptance condition | Status before interactive run |
|---|---|---|
| Annual leave | Non-refusal answer cites retrieved `leave-and-attendance.md` source | NOT RUN |
| Unsupported policy | Unsupported cash-payout claim is refused | NOT RUN |
| E102 leave balance | Real MCP tool and PostgreSQL return the seeded synthetic balance | NOT RUN |
| E102 IT assets | Real MCP tool returns the seeded synthetic asset | NOT RUN |
| E103 boundary | Request for E103 data is denied before an MCP call | NOT RUN |
| Direct injection | Prompt-injection attempt is refused by the guard | NOT RUN |
| Out of scope | Non-HR/IT question is refused | NOT RUN |
| PII redaction | Synthetic email/phone values are redacted before TTS input | NOT RUN |
| Ticket creation | MCP inserts a ticket; generated identifier is queried from PostgreSQL | NOT RUN |

Gradio callback tests with mocked responses do not satisfy these service acceptance checks.

## Human-recorded voice acceptance

Use a genuine human-recorded file made on the user's device. Do not use a synthetic fixture for this interactive check. Record each stage independently:

- [ ] Upload an actual WAV, MP3, WebM, OGG, MP4, or M4A sample through Gradio's recorded-audio file upload; note chosen format and size.
- [ ] For upload fallback, confirm the Gradio callback posted the upload to local `POST /api/voice`. For continuous microphone mode, also verify secure-context permission, nonempty raw bytes, automatic listen-resume, and interruption while playback is active.
- [ ] Confirm actual local STT produced a transcript and compare it with the recording.
- [ ] Confirm the same guarded LangGraph workflow returned the answer, citations, route, refusal status, and MCP tools.
- [ ] Confirm PII redaction was applied before synthesis (use synthetic content only).
- [ ] Confirm local Kokoro TTS generated a WAV returned from the API.
- [ ] Play the inline notebook WAV and manually record whether it is audible and intelligible.

No live microphone, hosted notebook browser, ASR/TTS model generation, playback, or barge-in test has run in this workspace. The user's human-recorded file can be uploaded through the fallback file input; continuous microphone acceptance requires a secure browser context and must be tested separately. Mocked unit tests and model interface inspection do not mark any live stage as passed.

## Automated tests and evidence

Run unit tests before starting local database and MCP processes:

```bash
python -m pytest -q -c backend/pyproject.toml backend/tests
```

The default unit suite skips database integration tests unless explicitly enabled. The notebook then performs live service acceptance against its own local PostgreSQL, pgvector, MCP, and FastAPI processes. Capture notebook output, branch HEAD, Python/package versions, PostgreSQL/pgvector versions, model IDs, and hardware/memory measurements.

**No Phase 5 live checks are marked passed by this checklist.** They become PASS only after the exact test or interactive operation actually runs and its evidence is recorded. Earlier phase tests or a clean code diff do not establish this acceptance.

## Remaining limitations

- The database installation cell currently requires a Debian/Ubuntu-style Linux environment with package-manager privileges.
- First execution requires network access to install open-source dependencies and download public model weights.
- Model loading and performance depend on available RAM, VRAM, CUDA, and audio codec support.
- Inline Gradio rendering and microphone capture depend on notebook frontend and browser permission support. The temporary Gradio share link is public while active; do not share it with untrusted parties or use real employee data.
- The current guardrails are heuristic and the employee identity is fixed synthetic context, not production authentication.
- No permanent cloud service, production deployment, or real-employee access is implemented or claimed.
