"""
Configuration Management
========================
Centralized configuration for the RAG application using Pydantic Settings.

This module provides:
- Environment variable loading with validation
- Type-safe configuration access
- Default values for all settings
- Path resolution utilities
"""

import os
from pathlib import Path
from typing import Optional
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root directory (where this config.py is located, go up 3 levels)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    All settings can be overridden via environment variables or .env file.
    Settings are validated at startup to catch configuration errors early.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # -------------------------------------------------------------------------
    # Application Settings
    # -------------------------------------------------------------------------
    app_name: str = Field(default="RAGnosis-AI", description="Application name")
    app_env: str = Field(default="development", description="Environment: development, staging, production")
    debug: bool = Field(default=True, description="Enable debug mode")
    log_level: str = Field(default="INFO", description="Logging level")

    # -------------------------------------------------------------------------
    # Embedding Model Configuration
    # -------------------------------------------------------------------------
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace embedding model name"
    )
    embedding_dimension: int = Field(
        default=384,
        description="Embedding vector dimension"
    )
    embedding_batch_size: int = Field(
        default=32,
        description="Batch size for embedding generation"
    )

    # -------------------------------------------------------------------------
    # LLM Configuration
    # -------------------------------------------------------------------------
    llm_model_name: str = Field(
        default="google/flan-t5-base",
        description="HuggingFace LLM model name"
    )
    llm_max_new_tokens: int = Field(
        default=256,
        description="Maximum tokens to generate"
    )
    llm_temperature: float = Field(
        default=0.3,
        description="Generation temperature (0.0-1.0)"
    )
    llm_do_sample: bool = Field(
        default=False,
        description="Whether to use sampling for generation"
    )

    # -------------------------------------------------------------------------
    # Chunking Configuration
    # -------------------------------------------------------------------------
    chunk_size: int = Field(
        default=500,
        description="Target chunk size in characters"
    )
    chunk_overlap: int = Field(
        default=50,
        description="Overlap between chunks in characters"
    )
    max_chunks_per_doc: int = Field(
        default=100,
        description="Maximum chunks per document"
    )

    # -------------------------------------------------------------------------
    # Retrieval Configuration
    # -------------------------------------------------------------------------
    retrieval_top_k: int = Field(
        default=5,
        description="Number of top results to retrieve"
    )
    similarity_threshold: float = Field(
        default=0.5,
        description="Minimum similarity score threshold"
    )
    max_context_length: int = Field(
        default=1500,
        description="Maximum context length in characters"
    )

    # -------------------------------------------------------------------------
    # Directory Paths
    # -------------------------------------------------------------------------
    data_dir: str = Field(default="data", description="Data directory")
    raw_data_dir: str = Field(default="data/raw", description="Raw documents directory")
    processed_data_dir: str = Field(default="data/processed", description="Processed data directory")
    sample_data_dir: str = Field(default="data/sample", description="Sample data directory")
    vectorstore_dir: str = Field(default="vectorstore", description="Vector store directory")
    faiss_index_name: str = Field(default="medical_index", description="FAISS index name")

    # -------------------------------------------------------------------------
    # API Configuration
    # -------------------------------------------------------------------------
    flask_host: str = Field(default="0.0.0.0", description="Flask host")
    flask_port: int = Field(default=5000, description="Flask port")
    flask_debug: bool = Field(default=True, description="Flask debug mode")

    # -------------------------------------------------------------------------
    # Streamlit Configuration
    # -------------------------------------------------------------------------
    streamlit_host: str = Field(default="0.0.0.0", description="Streamlit host")
    streamlit_port: int = Field(default=8501, description="Streamlit port")

    # -------------------------------------------------------------------------
    # File Upload Configuration
    # -------------------------------------------------------------------------
    max_file_size_mb: int = Field(default=10, description="Max file size in MB")
    allowed_extensions: str = Field(default="pdf,txt", description="Allowed file extensions")

    # -------------------------------------------------------------------------
    # Cache Configuration
    # -------------------------------------------------------------------------
    enable_query_cache: bool = Field(default=True, description="Enable query caching")
    query_cache_size: int = Field(default=100, description="Query cache size")
    query_cache_ttl: int = Field(default=3600, description="Cache TTL in seconds")

    # -------------------------------------------------------------------------
    # Performance Configuration
    # -------------------------------------------------------------------------
    device: str = Field(default="cpu", description="Device for model inference")
    num_workers: int = Field(default=4, description="Number of worker threads")

    # -------------------------------------------------------------------------
    # Validators
    # -------------------------------------------------------------------------
    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate log level is a valid Python logging level."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        v_upper = v.upper()
        if v_upper not in valid_levels:
            raise ValueError(f"log_level must be one of {valid_levels}")
        return v_upper

    @field_validator("llm_temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        """Validate temperature is in valid range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError("llm_temperature must be between 0.0 and 1.0")
        return v

    @field_validator("similarity_threshold")
    @classmethod
    def validate_similarity_threshold(cls, v: float) -> float:
        """Validate similarity threshold is in valid range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")
        return v

    # -------------------------------------------------------------------------
    # Property Aliases (for compatibility)
    # -------------------------------------------------------------------------
    @property
    def api_host(self) -> str:
        """Alias for flask_host."""
        return self.flask_host

    @property
    def api_port(self) -> int:
        """Alias for flask_port."""
        return self.flask_port

    @property
    def index_path(self) -> Path:
        """Alias for get_faiss_index_path."""
        return self.get_faiss_index_path()

    # -------------------------------------------------------------------------
    # Path Resolution Methods
    # -------------------------------------------------------------------------
    def get_data_path(self) -> Path:
        """Get absolute path to data directory."""
        return PROJECT_ROOT / self.data_dir

    def get_raw_data_path(self) -> Path:
        """Get absolute path to raw data directory."""
        return PROJECT_ROOT / self.raw_data_dir

    def get_processed_data_path(self) -> Path:
        """Get absolute path to processed data directory."""
        return PROJECT_ROOT / self.processed_data_dir

    def get_sample_data_path(self) -> Path:
        """Get absolute path to sample data directory."""
        return PROJECT_ROOT / self.sample_data_dir

    def get_vectorstore_path(self) -> Path:
        """Get absolute path to vector store directory."""
        return PROJECT_ROOT / self.vectorstore_dir

    def get_faiss_index_path(self) -> Path:
        """Get absolute path to FAISS index file."""
        return self.get_vectorstore_path() / f"{self.faiss_index_name}.faiss"

    def get_metadata_path(self) -> Path:
        """Get absolute path to metadata file."""
        return self.get_vectorstore_path() / f"{self.faiss_index_name}_metadata.pkl"

    def get_allowed_extensions_list(self) -> list[str]:
        """Get list of allowed file extensions."""
        return [ext.strip().lower() for ext in self.allowed_extensions.split(",")]

    def get_max_file_size_bytes(self) -> int:
        """Get max file size in bytes."""
        return self.max_file_size_mb * 1024 * 1024


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.

    Uses lru_cache to ensure settings are only loaded once.
    Call get_settings.cache_clear() to reload settings.

    Returns:
        Settings: Application settings instance
    """
    return Settings()


# Convenience function for direct access
settings = get_settings()
