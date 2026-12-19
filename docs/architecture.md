# CONNOR architecture notes

## Request paths

Text: browser or Gradio → FastAPI `/api/ask` → compiled LangGraph graph → deterministic input/injection/scope guards → one of (pgvector RAG, MCP protocol client tool, refusal) → PII-redacted output.

Voice: browser microphone / Colab microphone → FastAPI `/api/voice` → OpenAI transcription → same `/api/ask` / LangGraph implementation → output PII redaction → OpenAI TTS using redacted final answer → browser audio playback. Voice does not get its own model or tool policy.

## Process and data boundaries

The MCP service is a separate process/container, and its tools are exposed over MCP Streamable HTTP on the private Compose network. It owns a fixed demo employee identity from its server environment; model-visible arguments cannot set employee IDs. The app's API does not trust its demo identity header. PostgreSQL is a separate Compose service; the app writes policy embeddings and reads them via vector similarity search. Schema seeding contains only synthetic records.

## Intentional constraints

The demo trades broad language understanding for understandable/controlled routing. An explicit intent classifier is currently a small deterministic phrase/keyword router in the LangGraph node. The model receives only policy evidence for policy questions and cannot call arbitrary SQL. LLM policy composition is optional and fails closed if no configured provider is available. Human authorization, production identity, and operational controls remain deployment work.
