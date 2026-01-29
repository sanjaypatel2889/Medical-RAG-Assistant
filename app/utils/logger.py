"""
Logger Configuration
====================
Centralized logging setup for the RAGnosis-AI application.

This module provides:
- Colored console output using loguru
- Optional file logging
- Structured logging support
- Log level configuration
- Request/response logging helpers
"""

import sys
from pathlib import Path
from typing import Optional
from functools import lru_cache

from loguru import logger

from app.core.constants import LOG_FORMAT, LOG_FILE_FORMAT


# Remove default logger
logger.remove()


def setup_logger(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    rotation: str = "10 MB",
    retention: str = "7 days",
    enable_console: bool = True,
) -> None:
    """
    Configure the application logger.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file for file logging
        rotation: Log rotation size (e.g., "10 MB", "1 day")
        retention: How long to keep old log files
        enable_console: Whether to enable console output
    """
    # Clear existing handlers
    logger.remove()

    # Console handler with colors
    if enable_console:
        logger.add(
            sys.stderr,
            format=LOG_FORMAT,
            level=level.upper(),
            colorize=True,
            backtrace=True,
            diagnose=True,
        )

    # File handler (if specified)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        logger.add(
            str(log_path),
            format=LOG_FILE_FORMAT,
            level=level.upper(),
            rotation=rotation,
            retention=retention,
            compression="gz",
            backtrace=True,
            diagnose=True,
        )

    logger.info(f"Logger initialized | Level: {level} | File: {log_file or 'None'}")


@lru_cache()
def get_logger(name: str = "ragnosis"):
    """
    Get a logger instance with the specified name.

    Args:
        name: Name for the logger (appears in log messages)

    Returns:
        Logger instance bound with the specified name
    """
    return logger.bind(name=name)


# =============================================================================
# Logging Decorators and Helpers
# =============================================================================
def log_execution_time(func):
    """
    Decorator to log function execution time.

    Usage:
        @log_execution_time
        def my_function():
            ...
    """
    import time
    from functools import wraps

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed_time = (time.perf_counter() - start_time) * 1000  # Convert to ms

        logger.debug(
            f"{func.__name__} executed in {elapsed_time:.2f}ms"
        )
        return result

    return wrapper


def log_function_call(func):
    """
    Decorator to log function calls with arguments.

    Usage:
        @log_function_call
        def my_function(arg1, arg2):
            ...
    """
    from functools import wraps

    @wraps(func)
    def wrapper(*args, **kwargs):
        # Don't log sensitive data
        safe_kwargs = {
            k: v if k not in ['password', 'token', 'secret'] else '***'
            for k, v in kwargs.items()
        }

        logger.debug(f"Calling {func.__name__} | kwargs: {safe_kwargs}")
        result = func(*args, **kwargs)
        logger.debug(f"{func.__name__} completed")
        return result

    return wrapper


# =============================================================================
# Specialized Loggers
# =============================================================================
class RAGLogger:
    """
    Specialized logger for RAG pipeline operations.

    Provides structured logging for:
    - Document ingestion
    - Embedding generation
    - Retrieval operations
    - LLM generation
    """

    def __init__(self, component: str = "RAG"):
        """Initialize RAG logger with component name."""
        self._logger = logger.bind(component=component)
        # Metrics tracking
        self.metrics = {
            "queries_processed": 0,
            "total_retrieval_time_ms": 0.0,
            "total_generation_time_ms": 0.0,
            "avg_retrieval_time_ms": 0.0,
            "avg_generation_time_ms": 0.0,
        }

    def log_ingestion(
        self,
        filename: str,
        num_chunks: int,
        processing_time_ms: float
    ) -> None:
        """Log document ingestion event."""
        self._logger.info(
            f"Document ingested | File: {filename} | "
            f"Chunks: {num_chunks} | Time: {processing_time_ms:.2f}ms"
        )

    def log_embedding(
        self,
        num_texts: int,
        processing_time_ms: float
    ) -> None:
        """Log embedding generation event."""
        self._logger.info(
            f"Embeddings generated | Texts: {num_texts} | "
            f"Time: {processing_time_ms:.2f}ms"
        )

    def log_retrieval(
        self,
        query_length: int,
        num_results: int,
        top_score: float,
        retrieval_time_ms: float
    ) -> None:
        """Log retrieval event."""
        self._logger.info(
            f"Retrieval completed | Query: {query_length} chars | "
            f"Results: {num_results} | Top score: {top_score:.3f} | "
            f"Time: {retrieval_time_ms:.2f}ms"
        )

        # Update metrics
        self.metrics["total_retrieval_time_ms"] += retrieval_time_ms
        if self.metrics["queries_processed"] > 0:
            self.metrics["avg_retrieval_time_ms"] = (
                self.metrics["total_retrieval_time_ms"] / self.metrics["queries_processed"]
            )

    def log_generation(
        self,
        context_length: int,
        response_length: int,
        generation_time_ms: float
    ) -> None:
        """Log LLM generation event."""
        self._logger.info(
            f"Generation completed | Context: {context_length} chars | "
            f"Response: {response_length} chars | "
            f"Time: {generation_time_ms:.2f}ms"
        )

        # Update metrics
        self.metrics["total_generation_time_ms"] += generation_time_ms
        if self.metrics["queries_processed"] > 0:
            self.metrics["avg_generation_time_ms"] = (
                self.metrics["total_generation_time_ms"] / self.metrics["queries_processed"]
            )

    def log_query(
        self,
        query: str,
        total_time_ms: float,
        success: bool = True
    ) -> None:
        """Log complete query event."""
        status = "SUCCESS" if success else "FAILED"
        # Truncate long queries for logging
        truncated_query = query[:100] + "..." if len(query) > 100 else query

        self._logger.info(
            f"Query {status} | Query: '{truncated_query}' | "
            f"Total time: {total_time_ms:.2f}ms"
        )

        # Update metrics
        self.metrics["queries_processed"] += 1

    def log_error(self, error: Exception, context: str = "") -> None:
        """Log error with context."""
        self._logger.error(
            f"Error in {context} | Type: {type(error).__name__} | "
            f"Message: {str(error)}"
        )


class APILogger:
    """
    Specialized logger for API operations.

    Provides structured logging for:
    - Request/response cycles
    - Endpoint access
    - Error responses
    """

    def __init__(self):
        """Initialize API logger."""
        self._logger = logger.bind(component="API")

    def log_request(
        self,
        method: str,
        endpoint: str,
        client_ip: Optional[str] = None
    ) -> None:
        """Log incoming API request."""
        self._logger.info(
            f"Request | {method} {endpoint} | Client: {client_ip or 'unknown'}"
        )

    def log_response(
        self,
        method: str,
        endpoint: str,
        status_code: int,
        response_time_ms: float
    ) -> None:
        """Log API response."""
        log_level = "info" if status_code < 400 else "warning" if status_code < 500 else "error"

        getattr(self._logger, log_level)(
            f"Response | {method} {endpoint} | "
            f"Status: {status_code} | Time: {response_time_ms:.2f}ms"
        )

    def log_error_response(
        self,
        endpoint: str,
        status_code: int,
        error_message: str
    ) -> None:
        """Log error response."""
        self._logger.error(
            f"Error Response | {endpoint} | "
            f"Status: {status_code} | Error: {error_message}"
        )


# =============================================================================
# Module-level Initialization
# =============================================================================
# Create default loggers
rag_logger = RAGLogger()
api_logger = APILogger()

# Initialize with default settings
# This will be overridden when the app starts with proper config
setup_logger(level="INFO")
