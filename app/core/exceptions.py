"""
Custom Exceptions
=================
Application-specific exception classes for the RAG system.

This module provides a hierarchy of exceptions for:
- Document processing errors
- Embedding generation errors
- Vector store operations
- LLM generation errors
- Validation errors

All exceptions inherit from RAGnosisBaseException for easy catching.
"""

from typing import Optional, Any


class RAGnosisBaseException(Exception):
    """
    Base exception for all RAGnosis-AI exceptions.

    Provides common functionality for all custom exceptions.
    """

    def __init__(
        self,
        message: str,
        details: Optional[dict[str, Any]] = None,
        original_exception: Optional[Exception] = None
    ):
        """
        Initialize the exception.

        Args:
            message: Human-readable error message
            details: Additional context about the error
            original_exception: The original exception that caused this error
        """
        self.message = message
        self.details = details or {}
        self.original_exception = original_exception
        super().__init__(self.message)

    def __str__(self) -> str:
        """Return string representation of the exception."""
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message

    def to_dict(self) -> dict[str, Any]:
        """Convert exception to dictionary for API responses."""
        return {
            "error": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


# =============================================================================
# Document Processing Exceptions
# =============================================================================
class DocumentLoadError(RAGnosisBaseException):
    """Raised when a document fails to load."""

    def __init__(
        self,
        message: str,
        filepath: Optional[str] = None,
        file_type: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.pop("details", {})
        details.update({
            "filepath": filepath,
            "file_type": file_type,
        })
        super().__init__(message, details=details, **kwargs)


class UnsupportedFileTypeError(DocumentLoadError):
    """Raised when trying to load an unsupported file type."""

    def __init__(self, file_type: str, supported_types: list[str]):
        message = f"Unsupported file type: '{file_type}'. Supported types: {supported_types}"
        super().__init__(
            message,
            file_type=file_type,
            details={"supported_types": supported_types}
        )


class FileNotFoundError(DocumentLoadError):
    """Raised when a file cannot be found."""

    def __init__(self, filepath: str):
        message = f"File not found: {filepath}"
        super().__init__(message, filepath=filepath)


class FileTooLargeError(DocumentLoadError):
    """Raised when a file exceeds the maximum allowed size."""

    def __init__(self, filepath: str, file_size: int, max_size: int):
        message = (
            f"File '{filepath}' is too large ({file_size / 1024 / 1024:.2f}MB). "
            f"Maximum allowed size: {max_size / 1024 / 1024:.2f}MB"
        )
        super().__init__(
            message,
            filepath=filepath,
            details={"file_size": file_size, "max_size": max_size}
        )


class PDFExtractionError(DocumentLoadError):
    """Raised when PDF text extraction fails."""

    def __init__(self, filepath: str, reason: str):
        message = f"Failed to extract text from PDF: {filepath}. Reason: {reason}"
        super().__init__(message, filepath=filepath, file_type="pdf")


# =============================================================================
# Preprocessing Exceptions
# =============================================================================
class PreprocessingError(RAGnosisBaseException):
    """Raised when text preprocessing fails."""

    def __init__(self, message: str, stage: Optional[str] = None, **kwargs):
        details = kwargs.pop("details", {})
        details["stage"] = stage
        super().__init__(message, details=details, **kwargs)


class ChunkingError(PreprocessingError):
    """Raised when document chunking fails."""

    def __init__(
        self,
        message: str,
        chunk_size: Optional[int] = None,
        overlap: Optional[int] = None,
        **kwargs
    ):
        details = kwargs.pop("details", {})
        details.update({
            "chunk_size": chunk_size,
            "overlap": overlap,
        })
        super().__init__(message, stage="chunking", details=details, **kwargs)


# =============================================================================
# Embedding Exceptions
# =============================================================================
class EmbeddingError(RAGnosisBaseException):
    """Raised when embedding generation fails."""

    def __init__(
        self,
        message: str,
        model_name: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.pop("details", {})
        details["model_name"] = model_name
        super().__init__(message, details=details, **kwargs)


class EmbeddingModelLoadError(EmbeddingError):
    """Raised when the embedding model fails to load."""

    def __init__(self, model_name: str, reason: str):
        message = f"Failed to load embedding model '{model_name}': {reason}"
        super().__init__(message, model_name=model_name)


class EmbeddingGenerationError(EmbeddingError):
    """Raised when embedding generation fails for specific text."""

    def __init__(self, model_name: str, text_length: int, reason: str):
        message = f"Failed to generate embeddings: {reason}"
        super().__init__(
            message,
            model_name=model_name,
            details={"text_length": text_length, "reason": reason}
        )


# =============================================================================
# Vector Store Exceptions
# =============================================================================
class VectorStoreError(RAGnosisBaseException):
    """Base exception for vector store operations."""

    def __init__(
        self,
        message: str,
        index_path: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.pop("details", {})
        details["index_path"] = index_path
        super().__init__(message, details=details, **kwargs)


class IndexNotFoundError(VectorStoreError):
    """Raised when the FAISS index file is not found."""

    def __init__(self, index_path: str):
        message = (
            f"Vector index not found at '{index_path}'. "
            "Please ingest documents first to create the index."
        )
        super().__init__(message, index_path=index_path)
        self.error_code = "INDEX_NOT_FOUND"


class IndexCreationError(VectorStoreError):
    """Raised when FAISS index creation fails."""

    def __init__(self, reason: str, dimension: Optional[int] = None):
        message = f"Failed to create FAISS index: {reason}"
        super().__init__(message, details={"dimension": dimension, "reason": reason})


class IndexSaveError(VectorStoreError):
    """Raised when saving the FAISS index fails."""

    def __init__(self, index_path: str, reason: str):
        message = f"Failed to save index to '{index_path}': {reason}"
        super().__init__(message, index_path=index_path)


class IndexLoadError(VectorStoreError):
    """Raised when loading the FAISS index fails."""

    def __init__(self, index_path: str, reason: str):
        message = f"Failed to load index from '{index_path}': {reason}"
        super().__init__(message, index_path=index_path)


class SimilaritySearchError(VectorStoreError):
    """Raised when similarity search fails."""

    def __init__(self, reason: str, query_length: Optional[int] = None):
        message = f"Similarity search failed: {reason}"
        super().__init__(message, details={"query_length": query_length, "reason": reason})


# =============================================================================
# LLM/Generation Exceptions
# =============================================================================
class GenerationError(RAGnosisBaseException):
    """Base exception for LLM generation errors."""

    def __init__(
        self,
        message: str,
        model_name: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.pop("details", {})
        details["model_name"] = model_name
        super().__init__(message, details=details, **kwargs)


class LLMLoadError(GenerationError):
    """Raised when the LLM fails to load."""

    def __init__(self, model_name: str, reason: str):
        message = f"Failed to load LLM '{model_name}': {reason}"
        super().__init__(message, model_name=model_name, details={"reason": reason})


class LLMGenerationError(GenerationError):
    """Raised when LLM text generation fails."""

    def __init__(self, model_name: str, reason: str, prompt_length: Optional[int] = None):
        message = f"LLM generation failed: {reason}"
        super().__init__(
            message,
            model_name=model_name,
            details={"reason": reason, "prompt_length": prompt_length}
        )


class ContextTooLongError(GenerationError):
    """Raised when the context exceeds the model's maximum length."""

    def __init__(self, context_length: int, max_length: int):
        message = (
            f"Context length ({context_length}) exceeds maximum allowed ({max_length}). "
            "Try reducing the number of retrieved documents."
        )
        super().__init__(
            message,
            details={"context_length": context_length, "max_length": max_length}
        )


# =============================================================================
# Validation Exceptions
# =============================================================================
class ValidationError(RAGnosisBaseException):
    """Raised when input validation fails."""

    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        value: Optional[Any] = None,
        **kwargs
    ):
        details = kwargs.pop("details", {})
        details.update({"field": field, "value": str(value) if value else None})
        super().__init__(message, details=details, **kwargs)
        self.error_code = "VALIDATION_ERROR"


class EmptyQueryError(ValidationError):
    """Raised when the query is empty."""

    def __init__(self):
        super().__init__(
            "Query cannot be empty. Please provide a question.",
            field="query"
        )
        self.error_code = "EMPTY_QUERY"


class QueryTooLongError(ValidationError):
    """Raised when the query exceeds maximum length."""

    def __init__(self, query_length: int, max_length: int):
        message = f"Query too long ({query_length} chars). Maximum: {max_length} chars."
        super().__init__(
            message,
            field="query",
            details={"query_length": query_length, "max_length": max_length}
        )
        self.error_code = "QUERY_TOO_LONG"


class QueryTooShortError(ValidationError):
    """Raised when the query is too short."""

    def __init__(self, query_length: int, min_length: int):
        message = f"Query too short ({query_length} chars). Minimum: {min_length} chars."
        super().__init__(
            message,
            field="query",
            details={"query_length": query_length, "min_length": min_length}
        )
        self.error_code = "QUERY_TOO_SHORT"


class DocumentNotFoundError(ValidationError):
    """Raised when a document path does not exist."""

    def __init__(self, path: str):
        message = f"Document not found: {path}"
        super().__init__(message, field="path", details={"path": path})
        self.error_code = "DOCUMENT_NOT_FOUND"


class InvalidParameterError(ValidationError):
    """Raised when a parameter has an invalid value."""

    def __init__(self, parameter: str, value: Any, expected: str):
        message = f"Invalid value for '{parameter}': {value}. Expected: {expected}"
        super().__init__(message, field=parameter, value=value)


# =============================================================================
# API Exceptions
# =============================================================================
class APIError(RAGnosisBaseException):
    """Base exception for API-related errors."""

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        **kwargs
    ):
        details = kwargs.pop("details", {})
        details["status_code"] = status_code
        self.status_code = status_code
        super().__init__(message, details=details, **kwargs)


class BadRequestError(APIError):
    """Raised for 400 Bad Request errors."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, status_code=400, **kwargs)


class NotFoundError(APIError):
    """Raised for 404 Not Found errors."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, status_code=404, **kwargs)


class InternalServerError(APIError):
    """Raised for 500 Internal Server errors."""

    def __init__(self, message: str = "An internal error occurred", **kwargs):
        super().__init__(message, status_code=500, **kwargs)


# =============================================================================
# Aliases for Compatibility
# =============================================================================
# Alias for backward compatibility
RAGBaseException = RAGnosisBaseException
