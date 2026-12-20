from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://connor:connor_dev@127.0.0.1:5432/connor"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "auto"
    demo_employee_id: str = "E102"
    cors_origins: str = "http://127.0.0.1:7860,http://localhost:7860,http://localhost:3000"
    mcp_url: str = "http://127.0.0.1:8001/mcp"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8001
    demo_access_token: str | None = None
    demo_rate_limit_per_minute: int = 30

    local_llm_model: str = ""
    local_llm_max_new_tokens: int = 440
    whisper_model: str = "base.en"
    tts_model: str = "hexgrad/Kokoro-82M"
    tts_voice: str = "af_heart"
    voice_max_seconds: int = 120


settings = Settings()
