from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "Enterprise Document Intelligence"
    app_env: str = "development"
    log_level: str = "INFO"

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "enterprise_documents"

    embedding_model: str = "BAAI/bge-small-en-v1.5"

    evaluator_model: str = ""

    llm_provider: str = "ollama"
    llm_model: str = ""

    apple_document_id: str = ""

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

settings = Settings()