"""
Configuration module using Pydantic Settings.
Loads all configuration from environment variables with sensible defaults.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field
from dotenv import load_dotenv

# Load .env file from project root
_project_root = Path(__file__).resolve().parent.parent.parent
load_dotenv(_project_root / ".env")


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Groq API Configuration
    groq_api_key: str = Field(default="", env="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.1-8b-instant", env="GROQ_MODEL")

    # Embedding Model
    embedding_model: str = Field(default="all-MiniLM-L6-v2", env="EMBEDDING_MODEL")

    # Vector Database
    vector_db_type: str = Field(default="chroma", env="VECTOR_DB_TYPE")
    vector_db_path: str = Field(default="data/vectorstore", env="VECTOR_DB_PATH")

    # Chunking Configuration
    chunk_size: int = Field(default=1000, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, env="CHUNK_OVERLAP")

    # Retrieval Configuration
    retrieval_k: int = Field(default=5, env="RETRIEVAL_K")
    similarity_threshold: float = Field(default=0.3, env="SIMILARITY_THRESHOLD")

    # Server Configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    gradio_port: int = Field(default=7860, env="GRADIO_PORT")

    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

    @property
    def vector_db_abs_path(self) -> Path:
        """Get absolute path for vector database storage."""
        path = Path(self.vector_db_path)
        if not path.is_absolute():
            path = _project_root / path
        path.mkdir(parents=True, exist_ok=True)
        return path


# Singleton settings instance
settings = Settings()
