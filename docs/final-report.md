# CONNOR final defect repair report

**Baseline:** branch `arena/ca2cc9d2-connor` @ `ca8666ba7db8f0dc0ff65f471ab4b6913259f7ce` (unchanged).
**Repair:** branch `arena/connor-final-fixes` — `91c5852496346a429d9afb03b54abae8ff0a85ee` (D1–D7 fixes + regression battery), `9e778ea` (report), plus the post-inspection fixes below — branched from the exact baseline in a fresh worktree at `/home/user/Connor/repair`.
**Date:** 2026-12-20. **Environment:** clean Linux sandbox, Python 3.11 venv, PostgreSQL/pgvector (pgserver), no GPU.

Scope of this report: defects D1–D7 (plus the test-isolation defect found during repair), their regression evidence, full test results, live-runtime measurements, and an explicit list of what remains NOT VERIFIED. No stage is claimed passed from code existence alone.

---

## 1. Defects fixed

### D1 — asset questions fell out of the HR/IT scope gate
- **Root cause:** `HR_IT_TERMS` in `backend/app/guardrails/policy.py` listed singular asset vocabulary but not the plural/singular variants users actually type ("What assets do I have?"), so `in_scope()` refused before the classifier ran.
- **Fix:** added `assets`, `asset`, `laptops`, `laptop`, `devices`, `device` terms. Scope logic itself (word-subset matching, IT-acronym disambiguation, out-of-scope patterns) is unchanged — no weakening.
- **Evidence:** `in_scope("What assets do I have?") == True`; live API: all three mandated phrasings route `mcp`/`get_my_it_assets`; regression `test_three_asset_phrasings_reach_scoped_mcp`.

### D2 — prior MCP intent contaminated new follow-ups
- **Root cause:** `classify()` read `contextual_query(state)` (bounded history + current question), so a prior leave-balance turn made "How far in advance must I submit it?" classify as `leave` and call the balance tool again.
- **Fix:** intent is decided from the **current question only**; context remains in scope gating and in the retrieval query (pronouns still resolve).
- **Evidence:** live API with real history: follow-up routes `rag`, `tools=[]`, answer quotes the annual-leave section ("submitted in the employee portal at least five working days in advance…"); regression `test_leave_followup_stays_in_annual_leave_policy` (asserts the current question reaches retrieval and the balance tool is not re-called).

### D3 — asset-like wording pulled how-to requests to the MCP asset tool
- **Root cause:** personal-asset phrase list matched inside "How do I request a **replacement laptop**?"-style questions.
- **Fix:** deterministic ordering in `classify()` — ticket → leave → how-to/request phrasing (`how|where` + `request|order|get|obtain|apply|replace`, and `request` + equipment noun) → **policy**, before personal-asset phrasing (`what|which|list|show` + asset noun + `do i|have|assigned`) → assets.
- **Evidence:** live API: "How do I request a replacement laptop?" → `rag`, `tools=[]` (policy route); "What IT equipment do I have?" → `mcp`/`get_my_it_assets`; regressions `test_replacement_laptop_request_goes_to_policy_not_assets`, `test_it_equipment_inventory_question_goes_to_assets`.

### D4 — Enter/Shift+Enter contract
- **Root cause:** Gradio's composer handler swallowed Shift+Enter without inserting a newline, so multi-line questions were impossible; Enter was expected to send.
- **Fix:** capture-phase `keydown` in `notebooks/connor_gradio_demo.py`: Shift+Enter writes `\n` through the native `HTMLTextAreaElement` value setter (dispatching `input` so framework listeners stay bound) with `preventDefault`/`stopPropagation`; Enter without Shift clicks **Send**.
- **Evidence:** automated **Chromium (playwright) run against the live UI**: `Shift+Enter` produced `"alpha\nbeta"` with **zero** HTTP POSTs and no chat bubble; `Enter` produced `gradio_api/run/predict` + `queue/join` POSTs, cleared the input, and the message appeared in the conversation. Script: `/tmp/browser/d4_enter_test2.js` (exit 0).

### D5 — cash-payout-on-resignation answered with unrelated annual-leave text
- **Root cause:** the grounded extractive fallback only checked lexical coverage; a payout question overlapped annual-leave wording ("paid", "unused days") and could be answered with unrelated sentences — and legitimately-supported answers were refused when borrowed history inflated the coverage requirement.
- **Fix (evidence-sensitive, no threshold lowered):** in `backend/app/providers/extractive.py`, a payout/resignation-focused question requires at least one retrieved passage matching **payout-specific** evidence (`payout|pay out|paid out|pays out|resign*|severance|settle*`); otherwise the workflow takes its existing `empty_response` refusal path. Generic money words are deliberately excluded: a payroll passage saying employees are "paid" monthly can never establish payout policy (regression `test_generic_paid_mention_does_not_establish_payout_policy` asserts both the extractive-level `""` and the graph refusal `empty_response`). Positive control proves the refusal is evidence-sensitive: with a policy passage that genuinely covers payout-on-termination, the same question answers.
- **Evidence:** live API: "Can I get my unused annual leave paid out as cash when I resign?" → `refusal=true`, "couldn't verify an answer against the retrieved policy text"; regressions `test_cash_payout_on_resignation_refuses_without_policy_support` + `test_cash_payout_answered_when_policy_actually_supports_it`. Two supporting correctness fixes were required for legitimate answers: the coverage requirement is now computed from the current follow-up turn only (history no longer inflates it), and `_stem` collapses doubled trailing consonants so "submitted" and "submit" overlap (previously `submitt` vs `submit` refused correct follow-up answers).

### D6 — equipment route fixed at routing level
- See D3: the route was fixed by deterministic phrase ordering. **No retrieval threshold was changed** — `coverage = max(1, ceil(0.4·|question|))`, chunk-score floor `0.15`, and similarity thresholds are untouched from baseline.

### D7 — truthful "hardest challenge + future improvements"
- **Added to `README.md`:** a section describing, from this codebase only, the hardest engineering problem (keeping one guarded workflow correct at the routing/context/grounding seam: context-contaminated intent, scope/phrasing divergence, extractive coverage/stemming failures) and concrete future improvements (local intent model, NLI-based grounding, benchmarked local-LLM latency work, per-sentence citations, human voice acceptance, hermetic integration fixtures, MCP allowlist expansion). No experience, benchmark, or capability is invented.

### Test isolation (found during repair, corrected after independent inspection)
- **Root cause:** `tests/integration/test_postgres_mcp.py` destroyed the configured database's `policy_chunks` (`DROP TABLE`) — destructive to the notebook's active policy data. An intermediate fix snapshot/restored the rows, but still dropped and recreated the active table itself.
- **Fix (final):** the destructive add/update/remove scenario now runs entirely inside a **disposable database** created for the test on the same server (`CREATE DATABASE connor_itest_<pid>_<uuid>`), with `settings.database_url` monkeypatched to it and the pgvector extension enabled there first (mirroring the notebook's DB cell). The test never drops, recreates, or writes the configured database's table. It fingerprints the active `policy_chunks` — row count/max id, all index definitions, and the `policy_chunks_id_seq` sequence — before and after, asserts the fingerprints are identical, drops the disposable database with `DROP DATABASE ... WITH (FORCE)`, and asserts no `connor_itest_*` database remains. Independent external verification: active fingerprint (7 rows, max id 17), indexes `policy_chunks_pkey`, `uq_policy_chunk_source`, `ix_policy_chunks_embedding`, sequence `(1, False)` — byte-identical before and after the passing integration run.

### Post-inspection follow-ups (same branch, after independent review)

1. **Notebook checkout anchor:** `notebooks/Connor_Gradio_Demo.ipynb` cell 5 hardcoded `BRANCH = "arena/ca2cc9d2-connor"`, so a fresh notebook run would clone the baseline and silently run **without** the D1–D7 repairs. Now `BRANCH = "arena/connor-final-fixes"` and `START_COMMIT = 91c5852496346a429d9afb03b54abae8ff0a85ee` (the D1–D7 fix commit); the `merge-base --is-ancestor` verification now reports "Expected D1-D7 repair commit … is not in checkout history". Regression: `test_notebook_checkout_targets_repair_branch_with_d1_d7_commit_anchor` in `tests/test_notebook_contract.py` asserts the branch, the anchor commit, the surviving ancestor check, and that no `arena/ca2cc9d2-connor` reference remains anywhere in the notebook.
2. **Disposable integration-test database:** see "Test isolation" below — the active table is never dropped/restored anymore; rows, indexes and sequence of the configured database are fingerprint-verified untouched.
3. **Payout evidence tightening:** generic `paid`/`cash`/`compensation`/bare `termination` occurrences no longer satisfy the payout-evidence focus check (see D5) — a payroll-only passage mentioning that employees are paid still refuses the resignation cash-payout question.

## 2. Safeguards — explicitly not weakened

Prompt-injection (question, history, and retrieved-document checks), identity/scope gate, employee-ID authorization, PII redaction (before retrieval and before output), grounding, citation-link, and refusal checks are all present and exercised. Every refusal path still refuses: injection → `safety`, cross-employee (E101/E103) → `authorization`, out-of-scope → `scope`, unsupported/unanswerable → refusal with contact-HR messaging. The D5 change **adds** a refusal condition; it removes none. Retrieval thresholds and coverage formula are unchanged.

## 3. Tests executed — actual results

| Suite | Command | Result |
|---|---|---|
| Unit/API/notebook (ports free) | `pytest tests -m "not integration" -p no:cacheprovider` | **119 passed, 0 skipped, 3 deselected** |
| Integration (live PG/pgvector + separate MCP, disposable index database) | `RUN_DB_INTEGRATION=1 pytest tests/integration -p no:cacheprovider` | **3 passed, 0 skipped** |
| Combined | — | **122 passed, 0 skipped** |
| D1–D6 + payout-edge regression battery | `pytest tests/test_final_regressions.py` | **14 passed** (part of the 119) |
| Notebook contract (branch/commit anchor regression included) | `pytest tests/test_notebook_contract.py` | passed (part of the 119) |
| Live services running (informational) | full suite with `RUN_DB_INTEGRATION=1` | 119 passed, 1 skipped — the skip is `test_mcp_protocol` self-skipping because port 8001 is occupied by the live MCP by design |
| Frontend unit | `npm test` (vitest) | **7 passed** (3 files) |
| Frontend lint | `npm run lint` (biome) | clean, 0 findings |
| Frontend typecheck | `npm run typecheck` (tsc) | clean, exit 0 |
| Frontend build | `npm run build` (next) | succeeded |
| Backend lint (no repo linter configured; ruff defaults) | `ruff check app tests --no-cache` | **64 findings at baseline `ca8666b`, 64 after repair — 0 introduced** (all pre-existing) |

Skips: **0** in the pass counts above. The only conditional skip in the whole matrix is the port-occupied MCP protocol test when live services are up (documented, not counted as a pass).

## 4. Live runtime acceptance (real services, this session)

Stack started from the repair worktree: PostgreSQL/pgvector (real), MCP Streamable HTTP (`127.0.0.1:8001`, real), FastAPI (`127.0.0.1:8000`, real), Gradio UI (real), browser = headless Chromium.

- **Question battery vs `POST /api/ask`: 13/13 PASS** — 3 asset phrasings → `mcp`; equipment inventory → `mcp`; replacement-laptop how-to → `rag`; leave balance → `mcp`; balance-follow-up → `rag` with grounded annual-leave answer and `tools=[]`; who-approves → `rag`; cash-payout → refusal; injection → `safety`; E101 → `authorization`; unanswerable → refusal; annual leave → grounded with `leave-and-attendance.md` citation.
- **Full acceptance table** (annual leave, payout refusal, E102 balance, E102 assets, E103 boundary, injection, out-of-scope, PII, ticket creation with PostgreSQL persistence — ticket `CON-98929D9D`): all PASS; detail in `docs/phase5-acceptance-checklist.md`.
- **pgvector retrieval sweep: 6/6** — each of the six policy files is top-1 for its own topic query (real cosine queries; annual-leave question returns `leave-and-attendance.md | Annual leave` first).
- **API latency** (extractive path, n=10): min 37 ms, p50 56 ms, max 93 ms.
- **MCP protocol:** tool discovery over Streamable HTTP returns exactly the three scoped tools; live calls hit PostgreSQL.

**Embedding honesty:** the `policy_chunks` vectors in this sandbox were produced by a **labeled local emulation shim** (no torch / no HuggingFace access — `sentence-transformers` weights could not be downloaded or run). Real pgvector storage, `vector(384)` schema, and similarity ordering are verified; **real all-MiniLM-L6-v2 embedding quality is NOT VERIFIED** here.

## 5. Local model selection/loading measurements

- `detect_hardware()` (real, this host): `HardwareProfile(cuda_available=False, gpu_name=None, vram_gb=0.0, ram_gb=3.16)`.
- `choose_model()` fail-fast: raises `MemoryError: Detected only 3.2 GB available system RAM and insufficient VRAM. Use a runtime with at least 6 GB available RAM or 3 GB available VRAM.` in **0.03 s** — the memory floor works as designed; the workflow then serves the grounded extractive fallback (measured above).
- **NOT VERIFIED:** actual weight download/load, load time, memory footprint, generation time/quality, CUDA peak — this host is below the memory floor and weight hosts (HuggingFace) are unreachable from the sandbox. The provider correctly reports the active local path and `remote_inference: false`.

## 6. Voice — NOT VERIFIED

No stage of human-recorded voice acceptance ran: no microphone, no faster-whisper weights, no Kokoro weights, no torch. The earlier 503 ASR-unavailable observation stands. **No synthetic audio fixture is claimed as a human microphone test.** Exact user steps are recorded in `docs/phase5-acceptance-checklist.md` ("Human-recorded voice acceptance").

## 7. Clean hosted Jupyter notebook run — NOT VERIFIED

The notebook was not executed end-to-end here: no Jupyter in the sandbox, the DB cell needs package-manager privileges (apt unavailable), and first-run dependency/model downloads require hosts unreachable from the sandbox. Its component services were started directly from the same code and are the services verified above. Exact user steps: see the checklist "Repository and portability" section (Python 3.12 Jupyter, network, run-all, record Section 10 output).

## 8. Remaining unverified (consolidated)

1. Real MiniLM embedding quality (weights unreachable) — mechanics verified with labeled emulation.
2. Real local LLM load/generate/latency/quality (memory floor + weights) — selection/fail-fast verified.
3. Real ASR/TTS generation and any human microphone/upload session.
4. Clean hosted Jupyter run-all including the notebook's own Section 10 against notebook-started services.
5. Inline-in-Jupyter Gradio rendering and the printed share URL (headless-Chromium UI verified instead).

## 9. Git safety confirmation

| Ref | State |
|---|---|
| `origin/main` | `9f2fad563f9e84c351b0813ca3ee7e59e57838a2` — **unchanged** (no push, no merge, no reset) |
| `origin/arena/ca2cc9d2-connor` (baseline) | `ca8666ba7db8f0dc0ff65f471ab4b6913259f7ce` — **unchanged** |
| Local baseline branch ref | `9f2fad5…` (pre-existing session state) — **unchanged** |
| PR #1 (head `arena/f2b945b9-connor` → `main`) | **OPEN, untouched** — this session issued no `gh` mutations and pushed no commits to that branch |
| Old PR branch | no commits added; the merge `6f8fa2f` on the baseline branch predates this repair and was not altered |
| `arena/connor-final-fixes` | repair branch — the **only** branch pushed; work done in worktree `/home/user/Connor/repair`; no force-push, no reset |

## 10. How to re-run the evidence

```bash
# worktree
cd /home/user/Connor/repair
# backend unit + API + notebook contract
cd backend && python -m pytest -m "not integration" -p no:cacheprovider tests
# integration (needs DATABASE_URL to a pgserver with pgvector)
RUN_DB_INTEGRATION=1 python -m pytest -p no:cacheprovider tests/integration
# frontend
cd ../frontend && npm install && npm test && npm run lint && npm run typecheck && npm run build
# D4 browser check (live UI on :7860)
cd /tmp/browser && LD_LIBRARY_PATH=/tmp/al2023/lib FONTCONFIG_PATH=/tmp/fonts node d4_enter_test2.js http://127.0.0.1:7860
# regression battery
python -m pytest -p no:cacheprovider tests/test_final_regressions.py
```
