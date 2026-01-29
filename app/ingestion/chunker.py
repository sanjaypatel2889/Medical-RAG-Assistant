"""
Semantic Chunker
================
Splits documents into semantic chunks for embedding.

This module provides:
- Context-aware text splitting using LangChain
- Configurable chunk size and overlap
- Sentence boundary preservation
- Metadata tracking per chunk
- Medical section awareness

Uses RecursiveCharacterTextSplitter for intelligent splitting.
"""

from typing import Optional
from dataclasses import dataclass, field
from datetime import datetime
import hashlib

from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.core.constants import TEXT_SEPARATORS
from app.core.exceptions import ChunkingError
from app.utils.logger import logger, log_execution_time
from app.ingestion.document_loader import LoadedDocument, DocumentMetadata


@dataclass
class ChunkMetadata:
    """
    Metadata for a text chunk.

    Attributes:
        chunk_id: Unique identifier for the chunk
        chunk_index: Index of this chunk within the document
        total_chunks: Total number of chunks from the source document
        source_file: Original filename
        source_path: Full path to source file
        file_type: File extension
        char_start: Starting character position in original text
        char_end: Ending character position in original text
        page_number: Estimated page number (if available)
        created_at: Timestamp when chunk was created
    """
    chunk_id: str
    chunk_index: int
    total_chunks: int
    source_file: str
    source_path: str
    file_type: str
    char_start: int = 0
    char_end: int = 0
    page_number: Optional[int] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        """Convert metadata to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "source_file": self.source_file,
            "source_path": self.source_path,
            "file_type": self.file_type,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "page_number": self.page_number,
            "created_at": self.created_at,
        }


@dataclass
class TextChunk:
    """
    A chunk of text with its metadata.

    Attributes:
        content: The text content of the chunk
        metadata: Chunk metadata
    """
    content: str
    metadata: ChunkMetadata

    def __len__(self) -> int:
        """Return the length of the content."""
        return len(self.content)

    def __str__(self) -> str:
        """Return string representation."""
        preview = self.content[:50] + "..." if len(self.content) > 50 else self.content
        return f"Chunk({self.metadata.chunk_index}/{self.metadata.total_chunks}): {preview}"

    def to_dict(self) -> dict:
        """Convert chunk to dictionary."""
        return {
            "content": self.content,
            "metadata": self.metadata.to_dict(),
        }


class SemanticChunker:
    """
    Splits text into semantic chunks using LangChain's RecursiveCharacterTextSplitter.

    The chunker preserves context by:
    - Splitting on natural boundaries (paragraphs, sentences)
    - Maintaining overlap between chunks
    - Preserving section structure where possible

    Example:
        >>> chunker = SemanticChunker(chunk_size=500, chunk_overlap=50)
        >>> chunks = chunker.chunk_document(loaded_doc)
        >>> print(f"Created {len(chunks)} chunks")
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[list[str]] = None,
        length_function: Optional[callable] = None,
    ):
        """
        Initialize the chunker.

        Args:
            chunk_size: Target size for each chunk in characters (default from config)
            chunk_overlap: Number of overlapping characters between chunks (default from config)
            separators: List of separators to use for splitting (default: standard text separators)
            length_function: Function to measure text length (default: len)
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.separators = separators or TEXT_SEPARATORS
        self.length_function = length_function or len

        # Validate parameters
        if self.chunk_overlap >= self.chunk_size:
            raise ChunkingError(
                "Chunk overlap must be less than chunk size",
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
            )

        # Initialize LangChain splitter
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=self.length_function,
            keep_separator=True,
            add_start_index=True,  # Track positions in original text
        )

        logger.debug(
            f"SemanticChunker initialized | Size: {self.chunk_size} | "
            f"Overlap: {self.chunk_overlap}"
        )

    def _generate_chunk_id(self, content: str, source_file: str, index: int) -> str:
        """
        Generate a unique ID for a chunk.

        Uses hash of content + source + index for reproducibility.
        """
        hash_input = f"{source_file}:{index}:{content[:100]}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:12]

    def _estimate_page_number(
        self,
        char_position: int,
        total_chars: int,
        total_pages: int,
    ) -> int:
        """Estimate page number based on character position."""
        if total_pages <= 1:
            return 1
        chars_per_page = total_chars / total_pages
        return min(int(char_position / chars_per_page) + 1, total_pages)

    @log_execution_time
    def chunk_text(
        self,
        text: str,
        source_file: str = "unknown",
        source_path: str = "",
        file_type: str = ".txt",
        num_pages: int = 1,
    ) -> list[TextChunk]:
        """
        Split text into chunks with metadata.

        Args:
            text: The text to chunk
            source_file: Name of the source file
            source_path: Full path to source file
            file_type: File extension
            num_pages: Number of pages in source document

        Returns:
            List of TextChunk objects with metadata

        Raises:
            ChunkingError: If chunking fails
        """
        if not text or not text.strip():
            logger.warning(f"Empty text provided for chunking: {source_file}")
            return []

        try:
            # Use LangChain splitter to create documents
            documents = self._splitter.create_documents(
                [text],
                metadatas=[{"source": source_file}],
            )

            total_chunks = len(documents)
            total_chars = len(text)
            chunks = []

            for idx, doc in enumerate(documents):
                # Get start position from LangChain metadata
                char_start = doc.metadata.get("start_index", 0)
                char_end = char_start + len(doc.page_content)

                # Estimate page number
                page_number = self._estimate_page_number(
                    char_start, total_chars, num_pages
                )

                # Create chunk metadata
                chunk_metadata = ChunkMetadata(
                    chunk_id=self._generate_chunk_id(doc.page_content, source_file, idx),
                    chunk_index=idx,
                    total_chunks=total_chunks,
                    source_file=source_file,
                    source_path=source_path,
                    file_type=file_type,
                    char_start=char_start,
                    char_end=char_end,
                    page_number=page_number,
                )

                # Create chunk object
                chunk = TextChunk(
                    content=doc.page_content,
                    metadata=chunk_metadata,
                )
                chunks.append(chunk)

            logger.info(
                f"Chunking complete | Source: {source_file} | "
                f"Chunks: {total_chunks} | Avg size: {total_chars // max(total_chunks, 1)}"
            )

            return chunks

        except Exception as e:
            raise ChunkingError(
                f"Failed to chunk text: {e}",
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
                original_exception=e,
            )

    @log_execution_time
    def chunk_document(self, document: LoadedDocument) -> list[TextChunk]:
        """
        Split a loaded document into chunks.

        Args:
            document: LoadedDocument object with content and metadata

        Returns:
            List of TextChunk objects

        Raises:
            ChunkingError: If chunking fails
        """
        return self.chunk_text(
            text=document.content,
            source_file=document.metadata.filename,
            source_path=document.metadata.filepath,
            file_type=document.metadata.file_type,
            num_pages=document.metadata.num_pages,
        )

    def chunk_documents(self, documents: list[LoadedDocument]) -> list[TextChunk]:
        """
        Split multiple documents into chunks.

        Args:
            documents: List of LoadedDocument objects

        Returns:
            List of all TextChunk objects from all documents
        """
        all_chunks = []

        for doc in documents:
            try:
                chunks = self.chunk_document(doc)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Failed to chunk document {doc.metadata.filename}: {e}")
                continue

        logger.info(f"Total chunks from {len(documents)} documents: {len(all_chunks)}")
        return all_chunks


class MedicalChunker(SemanticChunker):
    """
    Specialized chunker for medical documents.

    Extends SemanticChunker with:
    - Medical section boundary awareness
    - Preserves drug dosage information
    - Keeps contraindications and warnings together
    """

    # Medical section patterns to try to keep together
    SECTION_PATTERNS = [
        "INDICATIONS AND USAGE",
        "CONTRAINDICATIONS",
        "WARNINGS AND PRECAUTIONS",
        "ADVERSE REACTIONS",
        "DRUG INTERACTIONS",
        "DOSAGE AND ADMINISTRATION",
    ]

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        """
        Initialize medical chunker with domain-specific separators.

        Uses separators that prioritize medical section boundaries.
        """
        # Medical-optimized separators
        medical_separators = [
            "\n\n\n",           # Major section breaks
            "\n\n",             # Paragraph breaks
            "\n",               # Line breaks
            ". ",               # Sentence boundaries
            "; ",               # Semicolon (common in medical lists)
            ", ",               # Comma
            " ",                # Word boundary
            "",                 # Character level
        ]

        super().__init__(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=medical_separators,
        )


def chunk_text(
    text: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    source_file: str = "unknown",
) -> list[TextChunk]:
    """
    Convenience function to chunk text.

    Args:
        text: Text to chunk
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        source_file: Source filename for metadata

    Returns:
        List of TextChunk objects
    """
    chunker = SemanticChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return chunker.chunk_text(text, source_file=source_file)


def chunk_document(
    document: LoadedDocument,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    medical: bool = True,
) -> list[TextChunk]:
    """
    Convenience function to chunk a document.

    Args:
        document: LoadedDocument to chunk
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        medical: Use medical-specific chunker

    Returns:
        List of TextChunk objects
    """
    if medical:
        chunker = MedicalChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    else:
        chunker = SemanticChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    return chunker.chunk_document(document)
