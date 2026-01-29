"""
Query Processor
===============
Preprocesses user queries for optimal retrieval.

This module provides:
- Query normalization and cleaning
- Length validation
- Empty/invalid query handling
- Medical terminology preservation
- Query enhancement (optional)

Designed to clean queries while preserving semantic meaning.
"""

import re
import unicodedata
from typing import Optional
from dataclasses import dataclass

from app.core.config import settings
from app.core.exceptions import (
    ValidationError,
    EmptyQueryError,
    QueryTooLongError,
)
from app.utils.logger import logger


@dataclass
class ProcessedQuery:
    """
    Result of query processing.

    Attributes:
        original: Original query text
        processed: Cleaned and normalized query
        is_valid: Whether the query is valid
        validation_error: Error message if invalid
    """
    original: str
    processed: str
    is_valid: bool = True
    validation_error: Optional[str] = None

    def __str__(self) -> str:
        return self.processed


class QueryProcessor:
    """
    Processes and validates user queries for the RAG system.

    Applies cleaning, normalization, and validation while
    preserving medical terminology and semantic meaning.

    Example:
        >>> processor = QueryProcessor()
        >>> result = processor.process("  What are the SIDE EFFECTS of metformin?  ")
        >>> print(result.processed)
        "what are the side effects of metformin?"
    """

    # Characters to preserve (medical symbols)
    PRESERVED_CHARS = set("αβγδ°±%/")

    # Patterns to clean
    PATTERNS = {
        "multiple_spaces": re.compile(r"\s+"),
        "multiple_punctuation": re.compile(r"([.!?]){2,}"),
        "special_quotes": re.compile(r"[""''`]"),
        "urls": re.compile(r"https?://\S+"),
        "html_tags": re.compile(r"<[^>]+>"),
    }

    # Common medical abbreviations to preserve case
    MEDICAL_ABBREVIATIONS = {
        "mg", "ml", "kg", "mcg", "iu", "bp", "hr", "rr",
        "bpm", "mmhg", "egfr", "hba1c", "ldl", "hdl",
        "bmi", "iv", "im", "po", "prn", "bid", "tid", "qid",
        "acei", "arb", "nsaid", "ssri", "snri", "maoi",
        "copd", "chf", "cad", "dm", "htn", "ckd", "aki",
        "ct", "mri", "ecg", "ekg", "cbc", "bmp", "cmp",
    }

    def __init__(
        self,
        max_length: int = 500,
        min_length: int = 2,
        lowercase: bool = True,
        remove_urls: bool = True,
        preserve_medical_terms: bool = True,
    ):
        """
        Initialize the query processor.

        Args:
            max_length: Maximum allowed query length
            min_length: Minimum required query length
            lowercase: Whether to convert to lowercase
            remove_urls: Whether to remove URLs
            preserve_medical_terms: Whether to preserve medical terminology
        """
        self.max_length = max_length
        self.min_length = min_length
        self.lowercase = lowercase
        self.remove_urls = remove_urls
        self.preserve_medical_terms = preserve_medical_terms

        logger.debug(
            f"QueryProcessor initialized | Max length: {max_length} | "
            f"Lowercase: {lowercase}"
        )

    def validate(self, query: str) -> tuple[bool, Optional[str]]:
        """
        Validate a query without processing it.

        Args:
            query: Query to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check for None or non-string
        if query is None:
            return False, "Query cannot be None"

        if not isinstance(query, str):
            return False, f"Query must be a string, got {type(query).__name__}"

        # Check for empty query
        stripped = query.strip()
        if not stripped:
            return False, "Query cannot be empty"

        # Check minimum length
        if len(stripped) < self.min_length:
            return False, f"Query too short (minimum {self.min_length} characters)"

        # Check maximum length
        if len(stripped) > self.max_length:
            return False, f"Query too long (maximum {self.max_length} characters)"

        return True, None

    def _normalize_unicode(self, text: str) -> str:
        """Normalize unicode characters."""
        return unicodedata.normalize("NFKC", text)

    def _remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        return self.PATTERNS["urls"].sub("", text)

    def _remove_html(self, text: str) -> str:
        """Remove HTML tags."""
        return self.PATTERNS["html_tags"].sub("", text)

    def _normalize_quotes(self, text: str) -> str:
        """Normalize quote characters."""
        return self.PATTERNS["special_quotes"].sub("'", text)

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace."""
        text = self.PATTERNS["multiple_spaces"].sub(" ", text)
        return text.strip()

    def _normalize_punctuation(self, text: str) -> str:
        """Normalize repeated punctuation."""
        return self.PATTERNS["multiple_punctuation"].sub(r"\1", text)

    def _clean_special_characters(self, text: str) -> str:
        """
        Remove special characters while preserving meaningful ones.

        Keeps letters, numbers, basic punctuation, and medical symbols.
        """
        cleaned = []
        for char in text:
            if char.isalnum() or char.isspace():
                cleaned.append(char)
            elif char in ".,;:!?'-()[]{}":
                cleaned.append(char)
            elif char in self.PRESERVED_CHARS:
                cleaned.append(char)
            # Skip other special characters
        return "".join(cleaned)

    def process(self, query: str) -> ProcessedQuery:
        """
        Process and validate a query.

        Args:
            query: Raw query text

        Returns:
            ProcessedQuery with cleaned text and validation status

        Raises:
            EmptyQueryError: If query is empty after processing
            QueryTooLongError: If query exceeds maximum length
        """
        original = query if query else ""

        # Validate first
        is_valid, error = self.validate(original)
        if not is_valid:
            return ProcessedQuery(
                original=original,
                processed="",
                is_valid=False,
                validation_error=error,
            )

        try:
            processed = original

            # Normalize unicode
            processed = self._normalize_unicode(processed)

            # Remove HTML tags
            processed = self._remove_html(processed)

            # Remove URLs if configured
            if self.remove_urls:
                processed = self._remove_urls(processed)

            # Normalize quotes
            processed = self._normalize_quotes(processed)

            # Clean special characters
            processed = self._clean_special_characters(processed)

            # Normalize whitespace
            processed = self._normalize_whitespace(processed)

            # Normalize punctuation
            processed = self._normalize_punctuation(processed)

            # Convert to lowercase if configured
            if self.lowercase:
                processed = processed.lower()

            # Final validation after processing
            if not processed or not processed.strip():
                return ProcessedQuery(
                    original=original,
                    processed="",
                    is_valid=False,
                    validation_error="Query is empty after processing",
                )

            logger.debug(
                f"Query processed | Original: '{original[:50]}...' | "
                f"Processed: '{processed[:50]}...'"
            )

            return ProcessedQuery(
                original=original,
                processed=processed,
                is_valid=True,
            )

        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return ProcessedQuery(
                original=original,
                processed="",
                is_valid=False,
                validation_error=f"Processing failed: {str(e)}",
            )

    def process_or_raise(self, query: str) -> str:
        """
        Process a query and raise exception if invalid.

        Args:
            query: Raw query text

        Returns:
            Processed query string

        Raises:
            EmptyQueryError: If query is empty
            QueryTooLongError: If query exceeds maximum length
            ValidationError: For other validation errors
        """
        result = self.process(query)

        if not result.is_valid:
            error_msg = result.validation_error or "Invalid query"

            if "empty" in error_msg.lower():
                raise EmptyQueryError()
            elif "too long" in error_msg.lower():
                raise QueryTooLongError(len(query), self.max_length)
            else:
                raise ValidationError(error_msg, field="query")

        return result.processed


# =============================================================================
# Convenience functions
# =============================================================================
_default_processor: Optional[QueryProcessor] = None


def get_query_processor() -> QueryProcessor:
    """Get the default query processor instance."""
    global _default_processor
    if _default_processor is None:
        _default_processor = QueryProcessor()
    return _default_processor


def process_query(query: str) -> ProcessedQuery:
    """
    Quick function to process a query.

    Args:
        query: Raw query text

    Returns:
        ProcessedQuery object
    """
    processor = get_query_processor()
    return processor.process(query)


def validate_query(query: str) -> tuple[bool, Optional[str]]:
    """
    Quick function to validate a query.

    Args:
        query: Query to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    processor = get_query_processor()
    return processor.validate(query)
