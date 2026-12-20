# CONNOR Phase 5 acceptance checklist

**Scope:** self-contained notebook execution of the synthetic CONNOR demonstration. Record evidence against the exact branch HEAD used for the interactive run. Never use real employee information.

## Repository and portability

- [ ] Notebook opens in a clean Python 3 Jupyter runtime with standard ipywidgets rendering support.
- [ ] Notebook cells execute in order without manual source edits or external API configuration.
- [ ] No named notebook-host SDK, secret store, or runtime-specific dependency is required.
- [ ] PostgreSQL, MCP, and FastAPI listeners bind to loopback only; API calls honor `API_PORT`.
- [ ] Primary interface is notebook-native; browser communication uses Jupyter widget comms, not service-port requests.
- [ ] No public listener, sharing URL, tunnel, or reverse proxy is used.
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
| Notebook widgets | Text submission and file upload controls render in the actual Jupyter frontend | NOT RUN |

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

Widget unit tests with mocked responses do not satisfy these service acceptance checks.

## Human-recorded voice acceptance

Use a genuine human-recorded file made on the user's device. Do not use a synthetic fixture for this interactive check. Record each stage independently:

- [ ] Upload an actual WAV, MP3, WebM, MP4, or M4A sample through the notebook FileUpload control; note chosen format and size.
- [ ] Confirm upload bytes reached the kernel and were posted to the local `POST /api/voice` endpoint.
- [ ] Confirm actual local STT produced a transcript and compare it with the recording.
- [ ] Confirm the same guarded LangGraph workflow returned the answer, citations, route, refusal status, and MCP tools.
- [ ] Confirm PII redaction was applied before synthesis (use synthetic content only).
- [ ] Confirm local Kokoro TTS generated a WAV returned from the API.
- [ ] Play the inline notebook WAV and manually record whether it is audible and intelligible.

The notebook does not include a browser microphone recorder. The user's human-recorded file is uploaded through the widget. Mocked unit tests and model interface inspection do not mark any of these live stages as passed.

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
- Widget rendering depends on the Jupyter frontend having standard widget-manager support. No public-interface fallback is provided.
- The retained Gradio helper is optional; it is not the primary interface and remote use requires a separately verified authenticated route.
- The current guardrails are heuristic and the employee identity is fixed synthetic context, not production authentication.
- No permanent cloud service, production deployment, or real-employee access is implemented or claimed.
