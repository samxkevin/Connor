from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "postgresql://connor:connor_dev@localhost:5432/connor"
    model_provider: str = "none"  # none | anthropic | openai
    model_name: str = "claude-3-5-haiku-latest"
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    demo_auth_enabled: bool = True
    demo_employee_id: str = "E102"
    cors_origins: str = "http://localhost:3000"
    mcp_url: str = "http://mcp:8001/mcp"
    stt_provider: str = "openai"
    tts_provider: str = "openai"

settings = Settings()
