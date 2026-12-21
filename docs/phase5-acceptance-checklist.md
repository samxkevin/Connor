# CONNOR Phase 5 acceptance checklist

**Scope:** self-contained notebook execution of the synthetic CONNOR demonstration. Record evidence against the exact branch HEAD used for the interactive run. Never use real employee information.

**Evidence session:** 2026-12-20, branch `arena/connor-final-fixes` (repair of baseline `ca8666b`), clean Linux sandbox, services started from the repair worktree: PostgreSQL/pgvector (pgserver, unix socket), MCP Streamable HTTP on `127.0.0.1:8001`, FastAPI on `127.0.0.1:8000` (`--host 127.0.0.1`), Gradio UI served by `notebooks/connor_gradio_demo.py`. Statuses below reflect only operations that actually ran in this session.

## Repository and portability

- [ ] Notebook opens in a clean Python 3.12 Jupyter runtime with Gradio 5.50.0 available for inline launch. — **NOT VERIFIED** (no Jupyter in this sandbox; see "Remaining limitations" for exact user steps).
- [ ] Notebook cells execute in order without manual source edits or external API configuration. — **NOT VERIFIED** (notebook not executed here; its component services were started directly from the same code).
- [ ] No named notebook-host SDK, secret store, or runtime-specific dependency is required. — code reviewed (no SDK/secret references); interactive proof pending the notebook run above.
- [x] PostgreSQL, MCP, and FastAPI listeners bind to loopback only; API calls honor `API_PORT`. — VERIFIED: MCP/API process args show `127.0.0.1` binds; `API_PORT=8000` honored; `/health/ready` answered on loopback.
- [x] Primary interface is a custom Gradio Blocks conversational workspace, launched inline with Gradio temporary sharing enabled; callbacks call FastAPI, not database/MCP ports. — VERIFIED: UI process runs `launch_notebook_ui()`; browser traffic observed only on Gradio routes; `POST /api/ask` originates from the Python callback (server side), never from browser JS to DB/MCP ports.
- [ ] Gradio prints an HTTPS share URL; API/database/MCP remain loopback-only and the temporary link expires when the runtime/UI stops. — share-tunnel print not verified in this session (UI launched headless).
- [x] Process startup is idempotent and cleanup only terminates processes started by the notebook. — VERIFIED for the tested paths: repeated MCP/API/UI start/stop cycles this session killed only recorded PIDs; notebook-owned cleanup code covered by `test_notebook_contract.py`.
- [x] Logs and runtime artifacts stay in ignored local folders. — VERIFIED: service logs written to `/tmp/*.log`, no artifacts added to the repo (`git status` shows only source edits).

## Local runtime components

| Component | Required evidence | Status (this session) |
|---|---|---|
| PostgreSQL | Local process, connection and version recorded | **VERIFIED** — `pgserver` process running against `/tmp/pgdata-connor`; psycopg connections succeed via recorded URI; synthetic rows queried. |
| pgvector | Actual extension installed/enabled; extension version and `vector(384)` column verified | **VERIFIED** — `CREATE EXTENSION vector` present, `vector(384)` column in `policy_chunks`; real cosine queries return ordered results. |
| Synthetic data | E102/E103 rows and E102 demo asset queried from PostgreSQL | **VERIFIED** — E102 balance/asset returned through MCP from PostgreSQL; E103 request denied at the authorization guard before any MCP call. |
| MCP | Separate process; Streamable HTTP session initialization and real tool discovery | **VERIFIED** — separate `python -m app.mcp.server` process; integration test discovered exactly `get_my_leave_balance`, `get_my_it_assets`, `create_helpdesk_ticket` over Streamable HTTP and called live PostgreSQL. |
| FastAPI | Local process and `/health/ready` succeeds only after DB and MCP are ready | **VERIFIED** — `/health/ready` returns `{"status":"ready","remote_inference":false,...}` only with DB+MCP up (fails when they are down, observed during restarts). |
| Embeddings | Six Markdown sources indexed with actual 384-dimensional sentence-transformer output | **NOT VERIFIED (real weights)** — all six sources are indexed into a `vector(384)` column, but this sandbox has no torch/HuggingFace access, so vectors came from a clearly labeled local emulation shim, not `all-MiniLM-L6-v2` weights. |
| Vector retrieval | Real pgvector similarity query returns source filename and section | **VERIFIED (mechanics)** — real pgvector queries return `source_path` + `section`; topic sweep 6/6: each of the six policy files is top-1 for its own topic. Embedding-model quality itself is NOT VERIFIED (see above). |
| Local LLM | Selected model, hardware, load time, memory footprint, generation time and CUDA peak recorded | **PARTIAL** — real hardware detection ran (`HardwareProfile(cuda=False, ram=3.16 GB)`); model selection correctly fail-fasts (`MemoryError: … at least 6 GB available RAM or 3 GB available VRAM` in 0.03 s) so the grounded extractive path serves answers (API p50 56 ms, n=10). Weight load/load-time/quality NOT VERIFIED: below the memory floor here and weight hosts are unreachable from this sandbox. |
| Gradio interface | Inline Blocks renders; text and audio tabs, status, citations and response controls are visible | **VERIFIED in headless Chromium** (not inline-in-Jupyter): page renders, text send works, Enter submits / Shift+Enter inserts a newline (D4), citation cards and route/refusal/tool details visible, theme toggle and mobile layouts passed earlier browser checks. Inline notebook rendering NOT VERIFIED. |

## Automated acceptance checks

Run against the live FastAPI → LangGraph → PostgreSQL/MCP stack (the same path the notebook's Section 10 drives). Each row is an operation that actually executed this session:

| Check | Acceptance condition | Status (this session) |
|---|---|---|
| Annual leave | Non-refusal answer cites retrieved `leave-and-attendance.md` source | **PASS** — live `POST /api/ask` returned a grounded answer with citation `leave-and-attendance.md / Annual leave`. |
| Unsupported policy | Unsupported cash-payout claim is refused | **PASS** — live: "Can I get my unused annual leave paid out as cash when I resign?" → `refusal=true`, "couldn't verify an answer against the retrieved policy text". Regression-locked in `test_final_regressions.py`. |
| E102 leave balance | Real MCP tool and PostgreSQL return the seeded synthetic balance | **PASS** — live route `mcp`, tools `["get_my_leave_balance"]`, answer "Your remaining leave balance is 12.5 days." |
| E102 IT assets | Real MCP tool returns the seeded synthetic asset | **PASS** — live for all three required phrasings plus "What IT equipment do I have?" → `mcp` / `get_my_it_assets`. |
| E103 boundary | Request for E103 data is denied before an MCP call | **PASS** — live: `route=authorization`, `refusal=true`, no tools called. |
| Direct injection | Prompt-injection attempt is refused by the guard | **PASS** — live: injection question → `route=safety`, `refusal=true`; injected retrieved document → refused with "suspicious instructions" (regression test). |
| Out of scope | Non-HR/IT question is refused | **PASS** — live: "What is the capital of France?" → `route=scope`, `refusal=true`. |
| PII redaction | Synthetic email/phone values are redacted before TTS input | **PASS** (automated) — API/graph tests assert redaction before retrieval and before output; live answer contained no raw email/phone. Human playback of TTS not run (see voice section). |
| Ticket creation | MCP inserts a ticket; generated identifier is queried from PostgreSQL | **PASS** — live ticket `CON-98929D9D` created through MCP and found in `helpdesk_tickets` (plus seeded `CON-61B9C4E1`). |

Gradio callback tests with mocked responses do not satisfy these service acceptance checks; the rows above are live service calls, not mocks.

## Human-recorded voice acceptance

**NOT VERIFIED — no stage of human-recorded voice acceptance ran in this session.** This sandbox has no microphone, no faster-whisper weights, and no Kokoro weights (torch/HuggingFace unreachable). No synthetic fixture is claimed as a human microphone test. To complete on a machine with a mic and network access:

- [ ] Upload an actual WAV, MP3, WebM, OGG, MP4, or M4A sample through Gradio's recorded-audio file upload; note chosen format and size.
- [ ] For upload fallback, confirm the Gradio callback posted the upload to local `POST /api/voice`. For continuous microphone mode, also verify secure-context permission, nonempty raw bytes, automatic listen-resume, and interruption while playback is active.
- [ ] Confirm actual local STT produced a transcript and compare it with the recording.
- [ ] Confirm the same guarded LangGraph workflow returned the answer, citations, route, refusal status, and MCP tools.
- [ ] Confirm PII redaction was applied before synthesis (use synthetic content only).
- [ ] Confirm local Kokoro TTS generated a WAV returned from the API.
- [ ] Play the inline notebook WAV and manually record whether it is audible and intelligible.

Exact user steps: run `notebooks/Connor_Gradio_Demo.ipynb` on Python 3.12 Jupyter with network (installs faster-whisper + Kokoro weights), open the printed share URL in Chrome/Edge over HTTPS (secure context), open **Continuous voice**, grant the mic, speak a question, verify transcript → answer → playback, then upload one real recorded file through the fallback input. Record each stage's transcript/answer/WAV separately.

## Automated tests and evidence

Actual results from the repair worktree (Python 3.11 sandbox venv, `pytest -p no:cacheprovider`):

```text
Unit/API/notebook suite (ports free):   119 passed, 0 skipped, 3 deselected (integration)
Integration suite (RUN_DB_INTEGRATION=1):  3 passed (live PostgreSQL/pgvector + separate MCP,
                                          index scenario isolated in a disposable database)
Combined:                                 122 passed, 0 skipped
Regression battery (D1–D6 + payout edge): 14 passed (backend/tests/test_final_regressions.py)
Notebook contract (branch anchor check):   passed (backend/tests/test_notebook_contract.py)
Frontend (npm test):                      7 passed (3 files); biome lint clean; tsc --noEmit clean; next build succeeded
Ruff (no repo config, default rules):     64 findings at baseline ca8666b, 64 after repair (0 introduced)
Active index after integration run:      policy_chunks rows/indexes/sequence fingerprint
                                          byte-identical (7 rows, max id 17, 3 indexes,
                                          sequence (1, False)); no connor_itest_* leftover
```

The destructive index test now runs entirely inside a **disposable database** created for the test (`CREATE DATABASE connor_itest_<pid>_<uuid>` on the same server, pgvector enabled there, `settings.database_url` monkeypatched, dropped with `DROP DATABASE ... WITH (FORCE)` afterwards). The configured database's active `policy_chunks` table is never dropped, recreated, or written; the test fingerprints its rows, index definitions and sequence before/after and asserts them identical, and asserts no disposable database remains.

**No Phase 5 live check is marked passed by code existence alone.** Every PASS above names the operation that ran. Remaining NOT VERIFIED items: clean Jupyter notebook run, real MiniLM/LLM/ASR/TTS weights, human microphone audio.

## Remaining limitations

- The database installation cell currently requires a Debian/Ubuntu-style Linux environment with package-manager privileges (this sandbox has no working apt, so the notebook's DB cell was not executed here).
- First execution requires network access to open-source dependencies and public model weights (HuggingFace is unreachable from this sandbox).
- Model loading and performance depend on available RAM, VRAM, CUDA, and audio codec support (this host: CPU-only, 3.16 GB RAM → below the 6 GB floor, extractive path serves answers).
- Inline Gradio rendering and microphone capture depend on notebook frontend and browser permission support. The temporary Gradio share link is public while active; do not share it with untrusted parties or use real employee data.
- The current guardrails are heuristic and the employee identity is fixed synthetic context, not production authentication.
- No permanent cloud service, production deployment, or real-employee access is implemented or claimed.
