from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://connor:connor_dev@127.0.0.1:5432/connor"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    # None pins the default model to a known Hub commit; custom models may set
    # an explicit revision or an empty value to follow their default branch.
    embedding_model_revision: str | None = None
    embedding_device: str = "auto"
    # Minimum cosine score for a retrieved chunk to count as evidence. The
    # The 0.42 threshold is validated with pinned BGE-small-en-v1.5 weights. Sandboxes
    # running the deterministic token-hash test emulation may calibrate this
    # lower via RETRIEVAL_MIN_SCORE because that geometry scores relevant
    # short queries lower. Downstream grounding and refusal guards are unchanged.
    retrieval_min_score: float = 0.42
    demo_employee_id: str = "E102"
    cors_origins: str = "http://127.0.0.1:7860,http://localhost:7860,http://localhost:3000"
    mcp_url: str = "http://127.0.0.1:8001/mcp"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8001
    demo_access_token: str | None = None
    demo_rate_limit_per_minute: int = 30

    local_llm_model: str = ""
    local_llm_max_new_tokens: int = 700
    whisper_model: str = "base.en"
    tts_model: str = "hexgrad/Kokoro-82M"
    # CONNOR speaks with a consistent male American-English voice. Verified
    # against the real Kokoro voice inventory (kokoro-js@1.2.1 dist/kokoro.js
    # VOICES: am_michael -> {name:"Michael", language:"en-us", gender:"Male"};
    # the voice pack voices/am_michael.bin ships in that same package).
    tts_voice: str = "am_michael"
    voice_max_seconds: int = 120

    @property
    def resolved_embedding_model_revision(self) -> str:
        if self.embedding_model_revision is not None:
            return self.embedding_model_revision.strip()
        if self.embedding_model == DEFAULT_EMBEDDING_MODEL:
            return DEFAULT_EMBEDDING_MODEL_REVISION
        return ""


settings = Settings()
