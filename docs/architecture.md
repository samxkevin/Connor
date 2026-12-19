# CONNOR architecture notes

## Data flow

Text: browser/Gradio → FastAPI request/response validation → compiled LangGraph → input normalization → injection guard → HR/IT scope and fixed-identity authorization → deterministic intent route → (policy retrieval/answer validator, MCP employee lookup, MCP ticket insert, or refusal) → PII output redaction.

Voice: microphone upload → content type/body cap → OpenAI transcription → same `POST /api/ask` function and graph → final answer and evidence metadata → PII redaction → OpenAI TTS using only the redacted answer → browser/Gradio audio playback. The upload is closed after processing; no named raw recording is written by application code.

## Boundaries

- **API:** one fixed synthetic E102 identity. Client identity headers are not consumed. API prevents explicit E103 requests, but unauthenticated API access remains demo-only.
- **MCP client:** official Python SDK `streamable_http_client`, short network timeout and a three-tool allowlist. There is no arbitrary-SQL route.
- **MCP server:** independent FastMCP process using Streamable HTTP on the private Compose network. Tools accept no identity argument; they derive identity from server environment and fail closed when absent/malformed.
- **PostgreSQL:** parameterized employee/ticket queries and pgvector policy store. Database connections use bounded connect/statement timeouts.
- **RAG:** Markdown sources are split by heading and chunked. Stored SHA-256 + model ID allows idempotent unchanged-source indexing and changed/deleted document updates. HNSW cosine index, retrieval score threshold, source metadata and conservative numeric/lexical output validation.
- **Providers:** Anthropic/OpenAI text adapters and OpenAI STT/TTS are server-side only. No provider is called by ordinary deterministic tests.

## Guardrail and evidence limits

The graph is auditable, but its injection rules and scope detection are deterministic heuristics, not perfect classifiers. Retrieved text is untrusted and patterns matching known prompt injection cause refusal. Obvious contradictions in numeric facts can be refused. Output validation checks retrieved numeric values and lexical overlap; it is not an NLI/semantic entailment guarantee. PII regexes target common examples and can both miss formats and over-redact. These controls reduce risk but do not make the demo safe for real employee records.

## Verification tiers

1. Offline unit/API tests inject deterministic model/retrieval/tool collaborators.
2. A protocol test starts the standalone MCP process and uses an actual MCP SDK client to discover tool schemas over Streamable HTTP.
3. PostgreSQL integration tests run under GitHub Actions with pgvector, start the MCP process, invoke leave/assets/ticket tools, query persistence, and exercise real vector similarity/index updates with deterministic local test vectors.
4. Real sentence-transformer model download/inference and paid external provider calls are not part of CI; no live credential integration is claimed.
