"""
Input Validators
================
Validation utilities for user inputs in the Medical RAG Chatbot.

Provides:
- Query validation (length, content, sanitization)
- File validation (type, size, path)
- Configuration validation
- Request body validation

All validators raise appropriate exceptions from app.core.exceptions.
"""

import re
from pathlib import Path
from typing import Optional, Any, Union

from app.core.constants import (
    SUPPORTED_EXTENSIONS,
    MAX_QUERY_LENGTH,
    MIN_QUERY_LENGTH,
    MAX_FILE_SIZE_MB,
)
from app.core.exceptions import (
    ValidationError,
    EmptyQueryError,
    QueryTooLongError,
    QueryTooShortError,
    DocumentNotFoundError,
    UnsupportedFileTypeError,
)


# =============================================================================
# Query Validators
# =============================================================================
def validate_query(
    query: Any,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    allow_empty: bool = False,
) -> str:
    """
    Validate and sanitize a query string.

    Args:
        query: Input query (any type, will be converted to string)
        min_length: Minimum length (default from constants)
        max_length: Maximum length (default from constants)
        allow_empty: Whether to allow empty queries

    Returns:
        Sanitized query string

    Raises:
        EmptyQueryError: If query is empty and not allowed
        QueryTooShortError: If query is too short
        QueryTooLongError: If query is too long
        ValidationError: For other validation failures
    """
    min_length = min_length or MIN_QUERY_LENGTH
    max_length = max_length or MAX_QUERY_LENGTH

    # Convert to string
    if query is None:
        if allow_empty:
            return ""
        raise EmptyQueryError()

    query_str = str(query).strip()

    # Check empty
    if not query_str:
        if allow_empty:
            return ""
        raise EmptyQueryError()

    # Check length
    if len(query_str) < min_length:
        raise QueryTooShortError(len(query_str), min_length)

    if len(query_str) > max_length:
        raise QueryTooLongError(len(query_str), max_length)

    # Sanitize
    sanitized = sanitize_query(query_str)

    return sanitized


def sanitize_query(query: str) -> str:
    """
    Sanitize a query string by removing potentially harmful content.

    Args:
        query: Raw query string

    Returns:
        Sanitized query string
    """
    if not query:
        return ""

    # Normalize whitespace
    sanitized = " ".join(query.split())

    # Remove control characters
    sanitized = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", sanitized)

    # Remove potential injection patterns (basic)
    # Note: This is defense in depth, not primary security
    injection_patterns = [
        r"<script[^>]*>.*?</script>",  # Script tags
        r"javascript:",  # JavaScript protocol
        r"on\w+\s*=",  # Event handlers
    ]

    for pattern in injection_patterns:
        sanitized = re.sub(pattern, "", sanitized, flags=re.IGNORECASE)

    return sanitized.strip()


def is_valid_query(query: Any) -> tuple[bool, Optional[str]]:
    """
    Check if a query is valid without raising exceptions.

    Args:
        query: Query to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        validate_query(query)
        return True, None
    except EmptyQueryError:
        return False, "Query cannot be empty"
    except QueryTooShortError as e:
        return False, str(e)
    except QueryTooLongError as e:
        return False, str(e)
    except ValidationError as e:
        return False, str(e)


# =============================================================================
# File Validators
# =============================================================================
def validate_file_path(
    path: Union[str, Path],
    must_exist: bool = True,
    allowed_extensions: Optional[set[str]] = None,
) -> Path:
    """
    Validate a file path.

    Args:
        path: File path to validate
        must_exist: Whether the file must exist
        allowed_extensions: Set of allowed extensions (with dots)

    Returns:
        Validated Path object

    Raises:
        ValidationError: If path is invalid
        DocumentNotFoundError: If file doesn't exist
        UnsupportedFileTypeError: If extension not allowed
    """
    if not path:
        raise ValidationError("File path is required", field="path")

    file_path = Path(path)

    # Check existence
    if must_exist and not file_path.exists():
        raise DocumentNotFoundError(str(path))

    # Check extension
    allowed = allowed_extensions or SUPPORTED_EXTENSIONS
    if file_path.is_file() and file_path.suffix.lower() not in allowed:
        raise UnsupportedFileTypeError(
            file_path.suffix,
            list(allowed),
        )

    return file_path


def validate_directory_path(
    path: Union[str, Path],
    must_exist: bool = True,
    must_be_writable: bool = False,
) -> Path:
    """
    Validate a directory path.

    Args:
        path: Directory path to validate
        must_exist: Whether the directory must exist
        must_be_writable: Whether to check write permission

    Returns:
        Validated Path object

    Raises:
        ValidationError: If path is invalid or not a directory
    """
    if not path:
        raise ValidationError("Directory path is required", field="path")

    dir_path = Path(path)

    if must_exist:
        if not dir_path.exists():
            raise ValidationError(
                f"Directory does not exist: {path}",
                field="path",
            )
        if not dir_path.is_dir():
            raise ValidationError(
                f"Path is not a directory: {path}",
                field="path",
            )

    if must_be_writable and dir_path.exists():
        import os
        if not os.access(dir_path, os.W_OK):
            raise ValidationError(
                f"Directory is not writable: {path}",
                field="path",
            )

    return dir_path


def validate_file_size(
    path: Union[str, Path],
    max_size_mb: Optional[float] = None,
) -> int:
    """
    Validate file size.

    Args:
        path: File path
        max_size_mb: Maximum size in MB (default from constants)

    Returns:
        File size in bytes

    Raises:
        ValidationError: If file is too large
        DocumentNotFoundError: If file doesn't exist
    """
    max_size = max_size_mb or MAX_FILE_SIZE_MB
    max_bytes = max_size * 1024 * 1024

    file_path = Path(path)

    if not file_path.exists():
        raise DocumentNotFoundError(str(path))

    file_size = file_path.stat().st_size

    if file_size > max_bytes:
        raise ValidationError(
            f"File size ({file_size / 1024 / 1024:.1f}MB) exceeds "
            f"maximum allowed ({max_size}MB)",
            field="file_size",
        )

    return file_size


def is_supported_file(path: Union[str, Path]) -> bool:
    """
    Check if a file has a supported extension.

    Args:
        path: File path to check

    Returns:
        True if supported, False otherwise
    """
    file_path = Path(path)
    return file_path.suffix.lower() in SUPPORTED_EXTENSIONS


# =============================================================================
# Configuration Validators
# =============================================================================
def validate_top_k(value: Any, max_value: int = 20) -> int:
    """
    Validate top_k parameter.

    Args:
        value: Value to validate
        max_value: Maximum allowed value

    Returns:
        Validated integer

    Raises:
        ValidationError: If value is invalid
    """
    try:
        top_k = int(value)
    except (TypeError, ValueError):
        raise ValidationError(
            f"top_k must be an integer, got: {type(value).__name__}",
            field="top_k",
        )

    if top_k < 1:
        raise ValidationError(
            "top_k must be at least 1",
            field="top_k",
        )

    if top_k > max_value:
        raise ValidationError(
            f"top_k cannot exceed {max_value}",
            field="top_k",
        )

    return top_k


def validate_chunk_size(
    value: Any,
    min_size: int = 100,
    max_size: int = 2000,
) -> int:
    """
    Validate chunk_size parameter.

    Args:
        value: Value to validate
        min_size: Minimum allowed size
        max_size: Maximum allowed size

    Returns:
        Validated integer

    Raises:
        ValidationError: If value is invalid
    """
    try:
        chunk_size = int(value)
    except (TypeError, ValueError):
        raise ValidationError(
            f"chunk_size must be an integer, got: {type(value).__name__}",
            field="chunk_size",
        )

    if chunk_size < min_size:
        raise ValidationError(
            f"chunk_size must be at least {min_size}",
            field="chunk_size",
        )

    if chunk_size > max_size:
        raise ValidationError(
            f"chunk_size cannot exceed {max_size}",
            field="chunk_size",
        )

    return chunk_size


def validate_similarity_threshold(value: Any) -> float:
    """
    Validate similarity threshold.

    Args:
        value: Value to validate

    Returns:
        Validated float between 0 and 1

    Raises:
        ValidationError: If value is invalid
    """
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        raise ValidationError(
            f"similarity_threshold must be a number, got: {type(value).__name__}",
            field="similarity_threshold",
        )

    if threshold < 0.0 or threshold > 1.0:
        raise ValidationError(
            "similarity_threshold must be between 0.0 and 1.0",
            field="similarity_threshold",
        )

    return threshold


# =============================================================================
# Request Body Validators
# =============================================================================
def validate_json_body(data: Any, required_fields: Optional[list[str]] = None) -> dict:
    """
    Validate JSON request body.

    Args:
        data: Request data
        required_fields: List of required field names

    Returns:
        Validated dictionary

    Raises:
        ValidationError: If validation fails
    """
    if data is None:
        raise ValidationError("Request body is required", field="body")

    if not isinstance(data, dict):
        raise ValidationError(
            f"Request body must be a JSON object, got: {type(data).__name__}",
            field="body",
        )

    # Check required fields
    if required_fields:
        missing = [f for f in required_fields if f not in data]
        if missing:
            raise ValidationError(
                f"Missing required fields: {', '.join(missing)}",
                field="body",
            )

    return data


def validate_options(options: Any) -> dict:
    """
    Validate options dictionary from request.

    Args:
        options: Options from request

    Returns:
        Validated options dictionary

    Raises:
        ValidationError: If options is invalid
    """
    if options is None:
        return {}

    if not isinstance(options, dict):
        raise ValidationError(
            f"Options must be a JSON object, got: {type(options).__name__}",
            field="options",
        )

    validated = {}

    # Validate known options
    if "top_k" in options:
        validated["top_k"] = validate_top_k(options["top_k"])

    if "chunk_size" in options:
        validated["chunk_size"] = validate_chunk_size(options["chunk_size"])

    if "chunk_overlap" in options:
        overlap = options["chunk_overlap"]
        try:
            validated["chunk_overlap"] = int(overlap)
        except (TypeError, ValueError):
            raise ValidationError(
                "chunk_overlap must be an integer",
                field="chunk_overlap",
            )

    if "similarity_threshold" in options:
        validated["similarity_threshold"] = validate_similarity_threshold(
            options["similarity_threshold"]
        )

    # Pass through boolean options
    for bool_option in ["include_sources", "include_disclaimer", "rebuild_index"]:
        if bool_option in options:
            validated[bool_option] = bool(options[bool_option])

    return validated


# =============================================================================
# Convenience Functions
# =============================================================================
def validate_query_request(data: dict) -> tuple[str, dict]:
    """
    Validate a query API request.

    Args:
        data: Request JSON data

    Returns:
        Tuple of (validated_query, validated_options)

    Raises:
        ValidationError: If validation fails
    """
    body = validate_json_body(data, required_fields=["query"])

    query = validate_query(body.get("query"))
    options = validate_options(body.get("options"))

    return query, options


def validate_ingest_request(data: dict) -> tuple[Path, dict]:
    """
    Validate an ingest API request.

    Args:
        data: Request JSON data

    Returns:
        Tuple of (validated_path, validated_options)

    Raises:
        ValidationError: If validation fails
    """
    body = validate_json_body(data, required_fields=["path"])

    path = validate_file_path(body.get("path"), must_exist=True)
    options = validate_options(body.get("options"))

    return path, options
