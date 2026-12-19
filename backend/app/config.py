from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "postgresql://connor:connor_dev@localhost:5432/connor"
    anthropic_model: str = "claude-haiku-4-5"
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    demo_employee_id: str = "E102"
    cors_origins: str = "http://localhost:3000"
    mcp_url: str = "http://localhost:8000/mcp"
    demo_access_token: str | None = None
    demo_rate_limit_per_minute: int = 30

settings = Settings()
