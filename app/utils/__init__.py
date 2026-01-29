"""
Utilities Module
================
Shared utility functions and helpers.

This module provides:
- Logger setup and RAG-specific logging
- Input validation functions
"""

from app.utils.logger import setup_logger, logger, rag_logger
from app.utils.validators import (
    validate_query,
    sanitize_query,
    is_valid_query,
    validate_file_path,
    validate_directory_path,
    validate_file_size,
    is_supported_file,
    validate_top_k,
    validate_chunk_size,
    validate_similarity_threshold,
    validate_json_body,
    validate_options,
    validate_query_request,
    validate_ingest_request,
)

__all__ = [
    # Logger
    "setup_logger",
    "logger",
    "rag_logger",
    # Validators
    "validate_query",
    "sanitize_query",
    "is_valid_query",
    "validate_file_path",
    "validate_directory_path",
    "validate_file_size",
    "is_supported_file",
    "validate_top_k",
    "validate_chunk_size",
    "validate_similarity_threshold",
    "validate_json_body",
    "validate_options",
    "validate_query_request",
    "validate_ingest_request",
]
