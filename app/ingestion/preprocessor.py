"""
Text Preprocessor
=================
Cleans and normalizes extracted text from medical documents.

This module provides:
- Whitespace normalization
- Removal of page markers and artifacts
- Encoding fixes
- Optional case normalization
- Medical terminology preservation
- Configurable cleaning pipeline

Key principle: Preserve medical information integrity while removing noise.
"""

import re
import unicodedata
from typing import Optional, Callable
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.exceptions import PreprocessingError
from app.utils.logger import logger, log_execution_time


@dataclass
class PreprocessorConfig:
    """
    Configuration for text preprocessing.

    Attributes:
        normalize_whitespace: Collapse multiple spaces/newlines
        remove_page_markers: Remove [Page X] markers
        remove_headers_footers: Attempt to remove repeating headers/footers
        fix_encoding: Fix common encoding issues
        normalize_unicode: Normalize unicode characters
        lowercase: Convert text to lowercase (not recommended for medical)
        min_line_length: Minimum characters for a line to be kept
        remove_urls: Remove URLs from text
        remove_emails: Remove email addresses
        preserve_medical_terms: Keep medical terminology intact
    """
    normalize_whitespace: bool = True
    remove_page_markers: bool = True
    remove_headers_footers: bool = True
    fix_encoding: bool = True
    normalize_unicode: bool = True
    lowercase: bool = False  # Not recommended for medical text
    min_line_length: int = 3
    remove_urls: bool = True
    remove_emails: bool = True
    preserve_medical_terms: bool = True


class TextPreprocessor:
    """
    Preprocesses text extracted from medical documents.

    The preprocessor applies a series of cleaning operations while
    preserving medical terminology and important content.

    Example:
        >>> preprocessor = TextPreprocessor()
        >>> clean_text = preprocessor.preprocess(raw_text)
        >>> print(f"Cleaned {len(raw_text)} -> {len(clean_text)} chars")
    """

    # Patterns for cleaning
    PATTERNS = {
        # Page markers (e.g., [Page 1], Page 1 of 10)
        "page_markers": [
            r"\[Page\s*\d+\]",
            r"Page\s+\d+\s+of\s+\d+",
            r"Page\s+\d+",
            r"-\s*\d+\s*-",  # - 1 - style page numbers
        ],
        # Headers/Footers (common patterns)
        "headers_footers": [
            r"^.{0,50}(?:CONFIDENTIAL|DRAFT|INTERNAL USE ONLY).{0,50}$",
            r"^\s*©.*$",  # Copyright lines
            r"^\s*All rights reserved.*$",
        ],
        # URLs
        "urls": r"https?://[^\s<>\"{}|\\^`\[\]]+",
        # Email addresses
        "emails": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        # Multiple spaces
        "multiple_spaces": r"[ \t]+",
        # Multiple newlines (more than 2)
        "multiple_newlines": r"\n{3,}",
        # Lines with only special characters
        "special_char_lines": r"^[\s\-_=*#~`]+$",
        # Bullet points normalization
        "bullets": r"^[\s]*[•●○■□▪▫►▻◦‣⁃]\s*",
    }

    # Common encoding replacements
    ENCODING_FIXES = {
        "\x00": "",  # Null bytes
        "\ufffd": "",  # Replacement character
        "â€"": "–",  # En dash
        "â€"": "—",  # Em dash
        "â€™": "'",  # Right single quote
        "â€œ": '"',  # Left double quote
        "â€\x9d": '"',  # Right double quote
        "Â": "",  # Common encoding artifact
        "\xa0": " ",  # Non-breaking space
        "\u2018": "'",  # Left single quote
        "\u2019": "'",  # Right single quote
        "\u201c": '"',  # Left double quote
        "\u201d": '"',  # Right double quote
        "\u2013": "-",  # En dash
        "\u2014": "-",  # Em dash
        "\u2026": "...",  # Ellipsis
    }

    def __init__(self, config: Optional[PreprocessorConfig] = None):
        """
        Initialize the preprocessor.

        Args:
            config: Preprocessing configuration (uses defaults if not provided)
        """
        self.config = config or PreprocessorConfig()

        # Compile regex patterns for efficiency
        self._compiled_patterns = {}
        for name, pattern in self.PATTERNS.items():
            if isinstance(pattern, list):
                self._compiled_patterns[name] = [
                    re.compile(p, re.MULTILINE | re.IGNORECASE)
                    for p in pattern
                ]
            else:
                self._compiled_patterns[name] = re.compile(
                    pattern, re.MULTILINE | re.IGNORECASE
                )

        logger.debug(f"TextPreprocessor initialized with config: {self.config}")

    @log_execution_time
    def preprocess(self, text: str) -> str:
        """
        Apply full preprocessing pipeline to text.

        Args:
            text: Raw text to preprocess

        Returns:
            Cleaned and normalized text

        Raises:
            PreprocessingError: If preprocessing fails
        """
        if not text:
            return ""

        try:
            original_length = len(text)

            # Apply preprocessing steps in order
            if self.config.fix_encoding:
                text = self._fix_encoding(text)

            if self.config.normalize_unicode:
                text = self._normalize_unicode(text)

            if self.config.remove_page_markers:
                text = self._remove_page_markers(text)

            if self.config.remove_urls:
                text = self._remove_urls(text)

            if self.config.remove_emails:
                text = self._remove_emails(text)

            if self.config.remove_headers_footers:
                text = self._remove_headers_footers(text)

            # Always clean special character lines
            text = self._remove_special_char_lines(text)

            # Normalize bullets
            text = self._normalize_bullets(text)

            if self.config.normalize_whitespace:
                text = self._normalize_whitespace(text)

            # Remove short lines (likely artifacts)
            text = self._remove_short_lines(text)

            if self.config.lowercase:
                text = text.lower()

            # Final trim
            text = text.strip()

            logger.debug(
                f"Preprocessing complete | Original: {original_length} | "
                f"Final: {len(text)} | Reduction: {100 - (len(text) / max(original_length, 1) * 100):.1f}%"
            )

            return text

        except Exception as e:
            raise PreprocessingError(
                f"Failed to preprocess text: {e}",
                stage="preprocess",
                original_exception=e,
            )

    def _fix_encoding(self, text: str) -> str:
        """Fix common encoding issues."""
        for wrong, correct in self.ENCODING_FIXES.items():
            text = text.replace(wrong, correct)
        return text

    def _normalize_unicode(self, text: str) -> str:
        """Normalize unicode characters to their canonical form."""
        # NFKC normalization: compatibility decomposition + canonical composition
        return unicodedata.normalize("NFKC", text)

    def _remove_page_markers(self, text: str) -> str:
        """Remove page number markers."""
        for pattern in self._compiled_patterns["page_markers"]:
            text = pattern.sub("", text)
        return text

    def _remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        return self._compiled_patterns["urls"].sub("[URL]", text)

    def _remove_emails(self, text: str) -> str:
        """Remove email addresses from text."""
        return self._compiled_patterns["emails"].sub("[EMAIL]", text)

    def _remove_headers_footers(self, text: str) -> str:
        """Remove common header/footer patterns."""
        for pattern in self._compiled_patterns["headers_footers"]:
            text = pattern.sub("", text)
        return text

    def _remove_special_char_lines(self, text: str) -> str:
        """Remove lines containing only special characters."""
        return self._compiled_patterns["special_char_lines"].sub("", text)

    def _normalize_bullets(self, text: str) -> str:
        """Normalize bullet point characters to standard format."""
        return self._compiled_patterns["bullets"].sub("• ", text)

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace: collapse multiple spaces and newlines."""
        # Collapse multiple spaces (but keep single newlines)
        text = self._compiled_patterns["multiple_spaces"].sub(" ", text)
        # Collapse more than 2 newlines to 2
        text = self._compiled_patterns["multiple_newlines"].sub("\n\n", text)
        return text

    def _remove_short_lines(self, text: str) -> str:
        """Remove lines that are too short (likely artifacts)."""
        if self.config.min_line_length <= 0:
            return text

        lines = text.split("\n")
        filtered_lines = []

        for line in lines:
            stripped = line.strip()
            # Keep line if it's empty (paragraph break) or long enough
            if not stripped or len(stripped) >= self.config.min_line_length:
                filtered_lines.append(line)

        return "\n".join(filtered_lines)

    def clean_for_embedding(self, text: str) -> str:
        """
        Light cleaning optimized for embedding generation.

        This applies minimal cleaning to preserve semantic content.

        Args:
            text: Text to clean

        Returns:
            Lightly cleaned text
        """
        if not text:
            return ""

        # Just normalize whitespace and unicode
        text = self._normalize_unicode(text)
        text = self._normalize_whitespace(text)
        text = text.strip()

        return text


class MedicalTextPreprocessor(TextPreprocessor):
    """
    Specialized preprocessor for medical documents.

    Extends TextPreprocessor with medical-specific handling:
    - Preserves drug names and dosages
    - Preserves medical abbreviations
    - Preserves numerical values (lab results, vitals)
    - Preserves section headers
    """

    # Medical section headers to preserve
    MEDICAL_SECTIONS = [
        "INDICATIONS",
        "CONTRAINDICATIONS",
        "WARNINGS",
        "PRECAUTIONS",
        "ADVERSE REACTIONS",
        "DRUG INTERACTIONS",
        "DOSAGE AND ADMINISTRATION",
        "OVERDOSAGE",
        "CLINICAL PHARMACOLOGY",
        "DESCRIPTION",
        "HOW SUPPLIED",
        "PATIENT INFORMATION",
        "DIAGNOSIS",
        "TREATMENT",
        "PROGNOSIS",
        "SUMMARY",
        "CONCLUSION",
        "REFERENCES",
    ]

    def __init__(self, config: Optional[PreprocessorConfig] = None):
        """Initialize with medical-specific defaults."""
        if config is None:
            config = PreprocessorConfig(
                lowercase=False,  # Never lowercase medical text
                preserve_medical_terms=True,
                min_line_length=2,  # Keep shorter lines (dosages, etc.)
            )
        super().__init__(config)

    @log_execution_time
    def preprocess(self, text: str) -> str:
        """
        Preprocess medical text with domain-specific handling.

        Args:
            text: Raw medical text

        Returns:
            Cleaned medical text with preserved terminology
        """
        if not text:
            return ""

        # Apply base preprocessing
        text = super().preprocess(text)

        # Medical-specific post-processing
        text = self._normalize_medical_sections(text)
        text = self._preserve_dosage_format(text)

        return text

    def _normalize_medical_sections(self, text: str) -> str:
        """Ensure medical section headers are properly formatted."""
        for section in self.MEDICAL_SECTIONS:
            # Find section headers and ensure they have proper spacing
            pattern = rf"(?i)(\n|\A)({section})\s*[:.]?\s*"
            text = re.sub(pattern, rf"\n\n{section}\n", text)
        return text

    def _preserve_dosage_format(self, text: str) -> str:
        """
        Preserve dosage information formatting.

        Ensures patterns like "500 mg" stay together.
        """
        # Common dosage units
        units = ["mg", "mcg", "g", "kg", "ml", "mL", "L", "IU", "units"]
        for unit in units:
            # Add non-breaking space between number and unit
            pattern = rf"(\d+)\s+({unit})\b"
            text = re.sub(pattern, rf"\1 \2", text, flags=re.IGNORECASE)
        return text


def preprocess_text(
    text: str,
    medical: bool = True,
    config: Optional[PreprocessorConfig] = None,
) -> str:
    """
    Convenience function to preprocess text.

    Args:
        text: Raw text to preprocess
        medical: Use medical-specific preprocessing
        config: Optional preprocessing configuration

    Returns:
        Preprocessed text
    """
    if medical:
        preprocessor = MedicalTextPreprocessor(config)
    else:
        preprocessor = TextPreprocessor(config)

    return preprocessor.preprocess(text)
