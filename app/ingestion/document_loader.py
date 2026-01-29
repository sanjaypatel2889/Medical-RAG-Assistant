"""
Document Loader
===============
Loads medical documents from various formats.

This module provides:
- PDF file loading using PyPDF2
- Text file loading with encoding detection
- File validation (type, size)
- Metadata extraction
- Error handling for corrupt files

Supported formats: .pdf, .txt
"""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from datetime import datetime

from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError

from app.core.config import settings
from app.core.constants import SUPPORTED_EXTENSIONS
from app.core.exceptions import (
    DocumentLoadError,
    UnsupportedFileTypeError,
    FileNotFoundError,
    FileTooLargeError,
    PDFExtractionError,
)
from app.utils.logger import logger, log_execution_time


@dataclass
class DocumentMetadata:
    """
    Metadata for a loaded document.

    Attributes:
        filename: Original filename
        filepath: Full path to the file
        file_type: File extension (e.g., '.pdf', '.txt')
        file_size: File size in bytes
        num_pages: Number of pages (for PDFs)
        created_at: Timestamp when loaded
        title: Document title (if available)
        author: Document author (if available)
    """
    filename: str
    filepath: str
    file_type: str
    file_size: int
    num_pages: int = 1
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    title: Optional[str] = None
    author: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert metadata to dictionary."""
        return {
            "filename": self.filename,
            "filepath": self.filepath,
            "file_type": self.file_type,
            "file_size": self.file_size,
            "num_pages": self.num_pages,
            "created_at": self.created_at,
            "title": self.title,
            "author": self.author,
        }


@dataclass
class LoadedDocument:
    """
    A loaded document with its content and metadata.

    Attributes:
        content: Extracted text content
        metadata: Document metadata
    """
    content: str
    metadata: DocumentMetadata

    def __len__(self) -> int:
        """Return the length of the content."""
        return len(self.content)

    def is_empty(self) -> bool:
        """Check if the document has no content."""
        return len(self.content.strip()) == 0


class DocumentLoader:
    """
    Loads documents from various file formats.

    Supports PDF and text files with validation and error handling.

    Example:
        >>> loader = DocumentLoader()
        >>> doc = loader.load("medical_report.pdf")
        >>> print(doc.content[:100])
        >>> print(doc.metadata.num_pages)
    """

    def __init__(
        self,
        max_file_size: Optional[int] = None,
        allowed_extensions: Optional[list[str]] = None,
    ):
        """
        Initialize the document loader.

        Args:
            max_file_size: Maximum allowed file size in bytes (default from config)
            allowed_extensions: List of allowed file extensions (default from config)
        """
        self.max_file_size = max_file_size or settings.get_max_file_size_bytes()
        self.allowed_extensions = allowed_extensions or settings.get_allowed_extensions_list()

        logger.debug(
            f"DocumentLoader initialized | Max size: {self.max_file_size / 1024 / 1024:.1f}MB | "
            f"Extensions: {self.allowed_extensions}"
        )

    def load(self, filepath: str | Path) -> LoadedDocument:
        """
        Load a document from the given filepath.

        Args:
            filepath: Path to the document file

        Returns:
            LoadedDocument with content and metadata

        Raises:
            FileNotFoundError: If file doesn't exist
            UnsupportedFileTypeError: If file type is not supported
            FileTooLargeError: If file exceeds size limit
            PDFExtractionError: If PDF text extraction fails
            DocumentLoadError: For other loading errors
        """
        filepath = Path(filepath)

        # Validate file exists
        if not filepath.exists():
            raise FileNotFoundError(str(filepath))

        # Validate file type
        file_extension = filepath.suffix.lower()
        if file_extension not in [f".{ext}" for ext in self.allowed_extensions]:
            raise UnsupportedFileTypeError(
                file_extension,
                [f".{ext}" for ext in self.allowed_extensions]
            )

        # Validate file size
        file_size = filepath.stat().st_size
        if file_size > self.max_file_size:
            raise FileTooLargeError(str(filepath), file_size, self.max_file_size)

        # Load based on file type
        if file_extension == ".pdf":
            return self._load_pdf(filepath)
        elif file_extension == ".txt":
            return self._load_text(filepath)
        else:
            raise UnsupportedFileTypeError(
                file_extension,
                [f".{ext}" for ext in self.allowed_extensions]
            )

    @log_execution_time
    def _load_pdf(self, filepath: Path) -> LoadedDocument:
        """
        Load a PDF file.

        Args:
            filepath: Path to the PDF file

        Returns:
            LoadedDocument with extracted text and metadata
        """
        logger.info(f"Loading PDF: {filepath.name}")

        try:
            reader = PdfReader(str(filepath))
            num_pages = len(reader.pages)

            # Extract text from all pages
            text_parts = []
            for page_num, page in enumerate(reader.pages, start=1):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        # Add page marker for reference
                        text_parts.append(f"[Page {page_num}]\n{page_text}")
                except Exception as e:
                    logger.warning(f"Failed to extract text from page {page_num}: {e}")
                    continue

            content = "\n\n".join(text_parts)

            if not content.strip():
                raise PDFExtractionError(
                    str(filepath),
                    "No text could be extracted. The PDF may be image-based or encrypted."
                )

            # Extract PDF metadata if available
            pdf_metadata = reader.metadata
            title = None
            author = None
            if pdf_metadata:
                title = pdf_metadata.get("/Title")
                author = pdf_metadata.get("/Author")

            metadata = DocumentMetadata(
                filename=filepath.name,
                filepath=str(filepath.absolute()),
                file_type=".pdf",
                file_size=filepath.stat().st_size,
                num_pages=num_pages,
                title=title,
                author=author,
            )

            logger.info(
                f"PDF loaded successfully | File: {filepath.name} | "
                f"Pages: {num_pages} | Chars: {len(content)}"
            )

            return LoadedDocument(content=content, metadata=metadata)

        except PdfReadError as e:
            raise PDFExtractionError(str(filepath), f"PDF is corrupted or encrypted: {e}")
        except PDFExtractionError:
            raise
        except Exception as e:
            raise DocumentLoadError(
                f"Failed to load PDF: {e}",
                filepath=str(filepath),
                file_type=".pdf",
                original_exception=e,
            )

    @log_execution_time
    def _load_text(self, filepath: Path) -> LoadedDocument:
        """
        Load a text file.

        Args:
            filepath: Path to the text file

        Returns:
            LoadedDocument with content and metadata
        """
        logger.info(f"Loading text file: {filepath.name}")

        # Try different encodings
        encodings_to_try = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
        content = None
        used_encoding = None

        for encoding in encodings_to_try:
            try:
                with open(filepath, "r", encoding=encoding) as f:
                    content = f.read()
                used_encoding = encoding
                break
            except UnicodeDecodeError:
                continue
            except Exception as e:
                raise DocumentLoadError(
                    f"Failed to read text file: {e}",
                    filepath=str(filepath),
                    file_type=".txt",
                    original_exception=e,
                )

        if content is None:
            raise DocumentLoadError(
                "Failed to decode text file with any supported encoding",
                filepath=str(filepath),
                file_type=".txt",
            )

        # Count "pages" based on content length (approximate)
        # Assume ~3000 chars per page for text files
        estimated_pages = max(1, len(content) // 3000)

        metadata = DocumentMetadata(
            filename=filepath.name,
            filepath=str(filepath.absolute()),
            file_type=".txt",
            file_size=filepath.stat().st_size,
            num_pages=estimated_pages,
        )

        logger.info(
            f"Text file loaded | File: {filepath.name} | "
            f"Encoding: {used_encoding} | Chars: {len(content)}"
        )

        return LoadedDocument(content=content, metadata=metadata)

    def load_directory(
        self,
        directory: str | Path,
        recursive: bool = False,
    ) -> list[LoadedDocument]:
        """
        Load all supported documents from a directory.

        Args:
            directory: Path to the directory
            recursive: Whether to search subdirectories

        Returns:
            List of LoadedDocument objects

        Raises:
            FileNotFoundError: If directory doesn't exist
        """
        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(str(directory))

        if not directory.is_dir():
            raise DocumentLoadError(
                f"Path is not a directory: {directory}",
                filepath=str(directory),
            )

        documents = []
        errors = []

        # Get all files
        if recursive:
            pattern = "**/*"
        else:
            pattern = "*"

        for filepath in directory.glob(pattern):
            if not filepath.is_file():
                continue

            # Check if extension is supported
            if filepath.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            try:
                doc = self.load(filepath)
                documents.append(doc)
            except Exception as e:
                logger.error(f"Failed to load {filepath.name}: {e}")
                errors.append({"file": str(filepath), "error": str(e)})

        logger.info(
            f"Directory loaded | Path: {directory} | "
            f"Loaded: {len(documents)} | Errors: {len(errors)}"
        )

        if errors:
            logger.warning(f"Failed files: {[e['file'] for e in errors]}")

        return documents

    def validate_file(self, filepath: str | Path) -> tuple[bool, Optional[str]]:
        """
        Validate a file without loading it.

        Args:
            filepath: Path to the file

        Returns:
            Tuple of (is_valid, error_message)
        """
        filepath = Path(filepath)

        # Check existence
        if not filepath.exists():
            return False, f"File not found: {filepath}"

        # Check extension
        file_extension = filepath.suffix.lower()
        if file_extension not in [f".{ext}" for ext in self.allowed_extensions]:
            return False, f"Unsupported file type: {file_extension}"

        # Check size
        file_size = filepath.stat().st_size
        if file_size > self.max_file_size:
            return False, f"File too large: {file_size / 1024 / 1024:.1f}MB"

        # Check if empty
        if file_size == 0:
            return False, "File is empty"

        return True, None


# Convenience function for quick loading
def load_document(filepath: str | Path) -> LoadedDocument:
    """
    Quick function to load a single document.

    Args:
        filepath: Path to the document

    Returns:
        LoadedDocument with content and metadata
    """
    loader = DocumentLoader()
    return loader.load(filepath)


def load_documents_from_directory(
    directory: str | Path,
    recursive: bool = False,
) -> list[LoadedDocument]:
    """
    Quick function to load all documents from a directory.

    Args:
        directory: Path to the directory
        recursive: Whether to search subdirectories

    Returns:
        List of LoadedDocument objects
    """
    loader = DocumentLoader()
    return loader.load_directory(directory, recursive=recursive)
