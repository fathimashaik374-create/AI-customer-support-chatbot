"""Centralized configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    """Application settings sourced from environment variables with safe defaults."""

    def __init__(self) -> None:
        self.base_dir: Path = BASE_DIR
        self.data_dir: Path = BASE_DIR / "data"
        self.knowledge_base_dir: Path = self.data_dir / "knowledge_base"
        self.intents_path: Path = self.data_dir / "intents.json"

        self.intent_model_dir: Path = Path(
            os.getenv("INTENT_MODEL_DIR", str(BASE_DIR / "models"))
        )
        self.vector_store_dir: Path = Path(
            os.getenv("VECTOR_STORE_DIR", str(BASE_DIR / "embeddings" / "faiss_index"))
        )

        # LLM configuration
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_base_url: str = os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).strip()
        self.llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
        self.llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
        self.llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "512"))

        # Embedding model
        self.embedding_model: str = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip()

        # Database configuration (SQLite default, PostgreSQL supported)
        default_db = f"sqlite:///{(self.data_dir / 'support_chatbot.db').as_posix()}"
        self.database_url: str = os.getenv("DATABASE_URL", default_db).strip()

        # Upload & security constraints
        self.max_upload_size_mb: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "5"))
        self.max_upload_bytes: int = self.max_upload_size_mb * 1024 * 1024
        raw_exts = os.getenv("ALLOWED_EXTENSIONS", ".pdf,.txt,.docx")
        self.allowed_extensions: List[str] = [
            ext.strip().lower() for ext in raw_exts.split(",") if ext.strip()
        ]
        self.rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
        self.admin_api_key: str = os.getenv("ADMIN_API_KEY", "change-me-admin-key").strip()
        self.admin_passcode: str = os.getenv("ADMIN_PASSCODE", "admin123").strip()

        # Networking
        self.backend_host: str = os.getenv("BACKEND_HOST", "127.0.0.1").strip()
        self.backend_port: int = int(os.getenv("BACKEND_PORT", "8000"))
        self.backend_url: str = os.getenv(
            "BACKEND_URL", f"http://{self.backend_host}:{self.backend_port}"
        ).strip()
        raw_origins = os.getenv(
            "CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
        )
        self.cors_origins: List[str] = [
            o.strip() for o in raw_origins.split(",") if o.strip()
        ]

        # Ensure essential directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.knowledge_base_dir.mkdir(parents=True, exist_ok=True)
        self.intent_model_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
