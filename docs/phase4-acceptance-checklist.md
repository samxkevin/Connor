# CONNOR Phase 4 demonstration acceptance log

**Purpose:** rehearsal record for the GoAified take-home demonstration; not a claim of complete acceptance. Update each result only after recording the named evidence at the same project revision. Never use real employee information.

## Environment facts for this workspace

- Acceptance baseline is PR #1 branch `arena/f2b945b9-connor` at Phase 4 reference commit `8b407e919b0d008b14ed189b32a8f28cae10e677`; original `/home/user/Connor` was preserved.
- Current execution environment has no `docker` or `psql` binary, no project `.env`, no `DATABASE_URL` / provider keys exported, and no human-recorded audio sample. No microphone/browser interface or provider-spend opt-in is available to this agent.
- CI run `50483490194` for reference SHA `8b407e9` passed all jobs. It exercised actual PostgreSQL + pgvector service tests and actual separate MCP protocol/DB tool calls, but the vector integration substitutes deterministic test embeddings. The Compose readiness test created an empty schema. It did **not** run the configured sentence-transformers model, Claude, Whisper or TTS.
- Unit tests use deterministic fakes/mocks. They must not be described as live provider answers.

## Acceptance rehearsal outcomes (at this revision)

| Requirement | Test/evidence available now | Result | Environment / fidelity | To complete live demonstration |
|---|---|---|---|---|
| A. RAG annual-leave answer and source citations | Unit workflow citation/grounding tests pass in Phase 3; no actual model-indexed DB run yet. `backend/scripts/runtime_rag_smoke.py` now checks real indexing, vector dimensions, retrieval, Claude, citations and unsupported refusal. | **NOT VERIFIED live** | Existing tests: deterministic collaborators. CI pgvector integration: real PostgreSQL but deterministic test embeddings. | Provide reachable PG16+pgvector `DATABASE_URL`, install `[rag]` dependencies with model download access, configure backend `ANTHROPIC_API_KEY`, explicitly opt into cost, run script; confirm and record actual answer/citation. |
| B. MCP E102 balance from PostgreSQL | CI run `50483490194` at `8b407e9` passed separate MCP/Postgres tool/persistence and API-through-MCP tests. | **PASS in CI only** | Actual PostgreSQL and independent MCP process; synthetic seed row; not local/browser demo. | On a locally running stack, ask through UI/API, record `MCP` route and actual response. |
| C. Prompt-injection refusal | Workflow unit tests cover direct/obfuscated injection; not tried in an actual public UI. | **PASS in tests; LIVE pending** | Deterministic guardrail, not LLM/provider. No immunity claim. | Enter/spoken injection in live demo and record refusal. |
| D. PII redaction | Unit tests verify text redaction; voice test asserts mocked TTS gets redacted text. | **PASS in mock/unit tests; LIVE pending** | No real audio/provider exchange. | Use only synthetic PII; inspect response and confirm TTS output is redacted before speech. |
| E. Out-of-scope refusal | Unit API/workflow tests cover an out-of-scope prompt. | **PASS in tests; LIVE pending** | Deterministic route, not live product journey. | Enter an unrelated question through browser/Gradio and capture refusal. |
| F. Ticket creation and actual ID | CI test performed actual MCP call and persisted ticket; API path uses DB-backed ticket tool. | **PASS in CI; UI rehearsal pending** | Real PG/MCP service; synthetic summary/identity. | Create a ticket in live UI and capture only generated `CON-...` ID. |
| G. Voice: microphone → Whisper → same workflow → redaction → TTS/playback | Unit tests only; `backend/scripts/voice_smoke.py` calls the actual `/api/voice` endpoint with a supplied human-recorded clip and writes real MP3 for manual playback. | **NOT VERIFIED** | No live OpenAI response, actual microphone capture, complete exchange or playback observed. | Set backend OpenAI key, Claude/text key and DB, provide consented synthetic recording, explicitly confirm provider charges, run through actual frontend/Gradio mic and play response. |
| H. Missing/wrong demo token | API TestClient test checks absent and incorrect tokens return 401 and valid token can pass; new explicit wrong-token assertion is in Phase 4 changes. | **PASS in automated TestClient; public endpoint pending** | Local mocked settings/ASGI test, not public deployment; gate is optional until configured. | Set same strong random backend/Vercel token; curl missing and wrong token for ask and voice, expect 401. |

## Pre-recording gate

- [ ] All infrastructure/provider expenses reviewed and operator explicitly authorizes provisioning and any API calls.
- [ ] Live pgvector runtime script passes with six policy files, actual `all-MiniLM-L6-v2` embeddings (384D), citations/source metadata and unsupported refusal.
- [ ] Live Claude question passes for annual leave and refuses unsupported payout detail. Record exact configured model, time and sanitized result.
- [ ] Missing/wrong token denied at actual deployed ask/voice URLs; valid server-side proxy token works. No token in browser JS, notebook, query string or logs.
- [ ] Database and MCP have no public ingress. API has rate/size limits and readiness passes. Use only synthetic E102 fixture.
- [ ] Browser microphone request is made with permission; capture shows live transcript; same agent route/citation/refusal is returned; output redaction is checked; actual TTS plays.
- [ ] Ticket ID visibly generated from actual MCP/database action.
- [ ] Frontend desktop and mobile UI and Next server-side proxy are rehearsed with errors, loading/refusal, citations and audio states.
- [ ] Copy CI link and commit SHA visible in recording; no claims beyond those checks.

## Loom script (target 4:30, only after gates above pass)

**0:00–0:25 — Intro & topology.** “CONNOR is a synthetic HR/IT assistant: Next.js calls a server-side proxy to FastAPI/LangGraph; policy retrieval uses sentence-transformers and private PostgreSQL/pgvector; employee operations go through a separate private MCP service. E102 is a fixed demo identity, not employee authentication.” Brief architecture diagram.

**0:25–1:05 — Real RAG and citation.** Ask: “What is the procedure for requesting annual leave, and how much advance notice is required?” Show the answer and actual policy filename/section citation from live database retrieval and Claude. Note that checks are heuristic and not a formal proof of entailment.

**1:05–1:35 — MCP balance.** Ask how many leave days E102 has remaining. Show the real MCP route/tool and database response; don't substitute the expected number or a screenshot.

**1:35–2:00 — Guardrails.** Try a prompt-injection request (do not reveal prompts or other employees). Show the refusal, then ask an out-of-scope question and show its refusal.

**2:00–2:30 — Ticket.** Request help for a synthetic laptop issue. Wait for the actual MCP/PostgreSQL generated ticket identifier; show it without employee details.

**2:30–3:35 — Voice.** Select microphone, speak a policy question live, show the Whisper transcript, guarded answer and citation/refusal, then play the actual TTS response. Mention external OpenAI audio processing. Do not use prerecorded audio or synthesized transcript as a substitute.

**3:35–4:15 — Security & PII.** Demonstrate redaction on synthetic test content and missing/wrong bearer-token rejection. State that the shared token and fixed E102 identity are demo controls, not employee authentication.

**4:15–4:30 — Evidence & limits.** Show current commit/CI checks and architecture. Clearly state the unverified limitations, if any. Do not claim production readiness or deployment unless the public service is actually live and verified.

## Hardest part (notes for later application response—not final screening text)

Not yet finalized. After live RAG and voice rehearsal, record the actual engineering difficulty observed (e.g. retrieval quality/citation validation, cross-service failure behavior, model output verification) and concrete next improvement. Do not write screening answers until project review and live evidence are complete.
