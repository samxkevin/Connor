# CONNOR completion report

**Branch:** `arena/ca2cc9d2-connor` (session branch, base `9f2fad5` of `main`).
**Scope:** reconstruction of the approved second-handoff change set (the original
patch was unreachable), plus the freeze fixes, UI/voice/serialization work, and
documentation cleanup described below. Equivalent behaviour is claimed, not a
byte-for-byte reproduction of the unavailable patch.

PR #1 and `main` were not modified. The obsolete `arena/f2b945b9-connor`
branch was integrated by merge `6f8fa2f` (history preserved); deleting its
remote branch was **not** done because it would auto-close PR #1 — that needs
explicit approval first.

---

## 1. Commits (session work)

| Commit | Summary |
|---|---|
| `920d91c` | Remove Cohere; wire local generation with grounded extractive fallback |
| `b7de73a` | Harden extractive fallback and local generation contract (PII redaction, coverage guard, asset-intent widening) |
| `5ebd416` | Fix text-paste and voice-startup freezes; loading state; chat serialization; pure-black theme |
| `0a41ca3` | Docs: describe local-only answer generation; anchor notebook to session branch |

Plus the earlier integration merge `6f8fa2f` (old PR branch → session branch).
All are local on `arena/ca2cc9d2-connor`.

## 2. What was implemented

### Change 1 — Cohere removal and local answer path
- `app/providers/extractive.py`: grounded extractive fallback — best chunk as
  primary evidence, supporting sentences within `max(0.2, 0.55·primary_best)`,
  ≤5 sentences / ≤1000 chars, chunk-score floor 0.15, coverage guard
  `required = max(1, ceil(0.4·|question|))`, output verbatim from retrieved text.
- `LocalLLMProvider` (`app/providers/local_llm.py`) is the primary generator
  when hardware allows; it is wired into the real LangGraph answer path in
  `app/agent/workflow.py` and is **not** left disconnected. PII is redacted
  from prompts before generation.
- Readiness contract:
  `{"status":"ready","answer_generation":"local","remote_inference":false,
    "generation_diagnostics":true,"answer_prompt_version":"grounded-local-v2"}`.
- Deleted `test_cohere_answer.py`; added `test_local_answer_path.py`
  (asserts no `app.providers.cohere_answer`, no `api.cohere.com`, no
  `COHERE_API_KEY` reads in application source).
- Notebook guard cells now only **reject** legacy `COHERE_API_KEY`; no
  credential cell exists. Cell 20's stale `cohere_protocol` /
  `grounded-verbatim-v1` assertion was replaced with the local readiness
  contract. Notebook clone anchor (cell 5) now targets
  `arena/ca2cc9d2-connor`.

### Change 2 — chat event serialization
- Two-step event chain: `_thinking_status` (instant, `queue=False`) →
  `chat_turn` (queued), for both Send click and textbox submit.
- `chat_turn` guards **before any API call**: while any chat request is in
  flight, or for 4 s after an identical (question, history length) completed,
  the call returns `gr.skip()` for outputs (or an equivalent no-op under the
  test double) plus a “Still processing your previous message” status —
  a double click/Enter can never issue a second API call.
- Gradio 5.50.0 does not persist `concurrency_limit`/`concurrency_id` from
  `.then()` into the app config (verified in the served config JSON); the
  serialization guarantee therefore rests on the in-flight guard above
  (unit-tested) plus per-listener queue defaults.
- The composer is multiline, so Enter inserts a newline natively; a scoped
  keydown shim makes Enter send and Shift+Enter keep the newline.

### Change 3 — voice startup and cleanup
- Staged startup with visible transitions:
  `Connecting → Waiting for microphone permission → Calibrating → Listening`,
  a start token that cancels in-flight startup, `getUserMedia` raced against a
  30 s diagnostic timeout (“Microphone permission is taking too long…”),
  `AudioContext` resume raced against an 8 s timeout, calibration that samples
  the noise floor, and a `finally`-style cleanup that stops tracks, closes the
  context and deletes the session on every failure path. End session always
  reports `Session ended · microphone released`.
- Continuous hands-free loop (VAD thresholds, waveform, barge-in, raw
  MediaRecorder Blob transport to `/connor-voice/turn`, stage/status log)
  follows the Sherl0ck patterns from SceneSolver `NewChecker.ipynb` cell 7;
  no notebook-provider name or key was copied.

### Freeze fixes (root cause found with direct browser evidence)
- **Cause:** the APP_JS `MutationObserver` callback called `bindTheme()`,
  which wrote `#connor-theme-toggle`’s `textContent`; Chrome queued a childList
  record for every replacement (even same-value), so the callback re-triggered
  itself indefinitely after *any* body mutation — Gradio’s re-render on text
  paste, or our own `status()` write on voice start — starving the main thread.
  Reproduced 5/5 before the fix; a `MutationObserver`-neutered init script was
  the only bisection branch that stayed clean.
- **Fixes:** observer-driven writes are guarded (`textContent`/`title` only on
  mismatch); the pointer gradient moved to a scoped fixed `#connor-glow` layer
  (no `background-attachment: fixed` over the whole document); the grid canvas
  uses cached geometry, neighbour-candidate edge pairs, single-path batched
  strokes, DPR-aware backing store, rAF-throttled redraw, debounced resize and
  a static reduced-motion draw.
- Dark background is pure `#000000` (test contract updated from `#050605`).
- An unrelated latent bug was found during the rewrite: the grid `link()`
  helper referenced loop variables it could not lexically see, which threw
  during evaluation and killed the rest of APP_JS; it now receives indices
  explicitly.

### Documentation
- `README.md` and `docs/architecture.md`: all “required Cohere” claims
  replaced with the local-generation reality (provider, fallback, readiness
  contract, no credentials anywhere); architecture notes the freeze fixes,
  serialized chat pipeline and thinking status.
- Remaining `COHERE_API_KEY`/`cohere_answer` mentions in tracked files are
  **negative assertions** only (tests and notebook guard cells that require
  the remote provider to be absent).

## 3. Tests executed and actual results

| What ran | Result |
|---|---|
| `backend` pytest suite (`pytest -p no:cacheprovider`, root config adds `-q`) | **103 passed, 4 skipped, exit 0** — run after every change set; also after the final docs commit |
| pgserver + `scripts/index_policies.py` | local PostgreSQL up (`/tmp/connor-pg-uri.txt`), **7 policy chunks indexed** with 384-dim embeddings |
| API smoke matrix (loopback `:8000`) | all **200**: rag, mcp (`get_my_leave_balance` → 12.5 days), safety (injection refused), scope refused, authorization (E103 denied), ticket created (`CON-[A-Z0-9]{8}` at E102), follow-up |
| Chromium + Playwright harness (`/tmp/browser/browser_test.js`, fake-mic flags) | **exit 0, all 7 steps** — see below |

Browser harness highlights (real Chromium against the Gradio UI on `:7860`):

- Text paste of 2 000 chars: rAF probe **7 ms** (pre-fix: hung 5/5),
  `longTasks` empty, textarea intact.
- Pointer sweep: `longTasks` empty.
- Send: answer in **385 ms**, `longTasks` empty; thinking status captured at
  **0.1 s** (“CONNOR is thinking — retrieving policy evidence…”).
- Duplicate click: zero long tasks; suppression covered by unit test
  `test_duplicate_chat_requests_are_suppressed_before_any_api_call`.
- Voice startup: `Connecting (57 ms) → Calibrating (181 ms) → Listening
  (553 ms)`, `longTasks` empty; cancel in 66 ms with
  “Session ended · microphone released”, start button re-enabled.
- Theme toggle: dark = `rgb(0, 0, 0)` for `html` and `body` with the glow
  layer carrying the radial gradient; light restores `rgb(247, 248, 246)`.
- Console: only cosmetic `fonts.googleapis.com` preload failures
  (blocked in this sandbox).

## 4. What was **not** verified (honest limits)

- **No real model inference ran here.** The sandbox has <6 GB free and no
  torch/CDN access; answer quality was exercised through the grounded
  extractive fallback only. Real `LocalLLMProvider` loading/generation and
  quality measurement remain hosted-runtime work (the notebook’s hardware
  cell scopes this).
- **No live ASR/TTS or human microphone.** Voice used Chromium’s fake audio
  device: startup, VAD wiring, transport code and cleanup are verified;
  faster-whisper/Kokoro weights cannot download here, and no human recording
  was made. The Phase 5 voice checklist stages stay `NOT RUN`.
- **The notebook was not executed top-to-bottom** in this session (needs a
  Jupyter runtime plus model/package downloads). Its contract cells are
  asserted by `test_notebook_contract.py`.
- Gradio’s `.then()` concurrency kwargs are dropped by 5.50.0 (see above).
- The Gradio share tunnel (`share=True`) was not exercised beyond launch
  configuration; API/DB/MCP stayed loopback-only.
- Remote `arena/f2b945b9-connor` deletion pending explicit approval
  (conflicts with keeping PR #1 open).

## 5. How to re-run the evidence

```bash
# unit suite
cd backend && python -m pytest -p no:cacheprovider   # 103 passed, 4 skipped

# UI + browser acceptance (UI already launchable via /tmp/launch_ui.py with
# DATABASE_URL from /tmp/connor-pg-uri.txt and PYTHONPATH=/tmp/shims:...)
cd /tmp/browser && LD_LIBRARY_PATH=/tmp/al2023/lib FONTCONFIG_PATH=/tmp/fonts \
  node browser_test.js http://127.0.0.1:7860 <label>
```

Branch note: notebook cell 5 clones/checks out `arena/ca2cc9d2-connor`, and
cell 20 refreshes via the current checked-out branch with
`merge --ff-only FETCH_HEAD`.
