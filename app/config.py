from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    qdrant_host: str
    qdrant_api_key: str
    gemini_api_key: str
    gemini_model: str = "gemini-3.5-flash-lite"

    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text:latest"
    embedding_dimensions: int = 768
    embedding_collection: str = "people_nomic_v15_python"
    upload_database: Path = BASE_DIR / "data" / "uploads.sqlite3"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()

DOCUMENT_PATHS = [
    BASE_DIR / "docs" / "musk.txt",
    BASE_DIR / "docs" / "dario.txt",
    BASE_DIR / "docs" / "sam.txt",
]
