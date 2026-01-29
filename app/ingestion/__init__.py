"""
Ingestion Module
================
Document loading, preprocessing, and chunking for medical documents.

This module provides the complete ingestion pipeline:
- DocumentLoader: Load PDF and text files
- TextPreprocessor: Clean and normalize text
- SemanticChunker: Split text into semantic chunks
"""

from app.ingestion.document_loader import (
    DocumentLoader,
    LoadedDocument,
    DocumentMetadata,
    load_document,
    load_documents_from_directory,
)
from app.ingestion.preprocessor import (
    TextPreprocessor,
    MedicalTextPreprocessor,
    PreprocessorConfig,
    preprocess_text,
)
from app.ingestion.chunker import (
    SemanticChunker,
    MedicalChunker,
    TextChunk,
    ChunkMetadata,
    chunk_text,
    chunk_document,
)

__all__ = [
    # Document Loader
    "DocumentLoader",
    "LoadedDocument",
    "DocumentMetadata",
    "load_document",
    "load_documents_from_directory",
    # Preprocessor
    "TextPreprocessor",
    "MedicalTextPreprocessor",
    "PreprocessorConfig",
    "preprocess_text",
    # Chunker
    "SemanticChunker",
    "MedicalChunker",
    "TextChunk",
    "ChunkMetadata",
    "chunk_text",
    "chunk_document",
]
