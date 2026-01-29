#!/usr/bin/env python
"""
Document Ingestion Script
=========================
CLI script to ingest medical documents.

This script:
1. Loads documents from a specified directory
2. Preprocesses the text (cleaning, normalization)
3. Chunks documents semantically
4. Saves processed chunks to output directory

Usage:
    python scripts/ingest_documents.py --input data/raw --output data/processed
    python scripts/ingest_documents.py --input data/sample --verbose
    python scripts/ingest_documents.py --help

Note: This script does NOT generate embeddings or build the vector index.
      Use scripts/build_index.py for that step.
"""

import sys
import json
import argparse
import time
from pathlib import Path
from typing import Optional
from datetime import datetime

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.core.exceptions import DocumentLoadError, PreprocessingError, ChunkingError
from app.utils.logger import setup_logger, logger
from app.ingestion.document_loader import DocumentLoader, LoadedDocument
from app.ingestion.preprocessor import MedicalTextPreprocessor
from app.ingestion.chunker import MedicalChunker, TextChunk


class IngestionPipeline:
    """
    Pipeline for ingesting medical documents.

    Combines loading, preprocessing, and chunking into a single workflow.
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        verbose: bool = False,
    ):
        """
        Initialize the ingestion pipeline.

        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            verbose: Enable verbose logging
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.verbose = verbose

        # Initialize components
        self.loader = DocumentLoader()
        self.preprocessor = MedicalTextPreprocessor()
        self.chunker = MedicalChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        # Statistics
        self.stats = {
            "files_processed": 0,
            "files_failed": 0,
            "total_chunks": 0,
            "total_chars_raw": 0,
            "total_chars_processed": 0,
            "processing_time_ms": 0,
        }

    def process_file(self, filepath: Path) -> Optional[list[TextChunk]]:
        """
        Process a single file through the ingestion pipeline.

        Args:
            filepath: Path to the file

        Returns:
            List of TextChunk objects or None if processing failed
        """
        start_time = time.perf_counter()

        try:
            # Step 1: Load document
            if self.verbose:
                logger.info(f"Loading: {filepath.name}")

            document = self.loader.load(filepath)
            raw_length = len(document.content)
            self.stats["total_chars_raw"] += raw_length

            # Step 2: Preprocess text
            if self.verbose:
                logger.info(f"Preprocessing: {filepath.name}")

            processed_text = self.preprocessor.preprocess(document.content)
            processed_length = len(processed_text)
            self.stats["total_chars_processed"] += processed_length

            # Create a new document with processed text
            processed_document = LoadedDocument(
                content=processed_text,
                metadata=document.metadata,
            )

            # Step 3: Chunk document
            if self.verbose:
                logger.info(f"Chunking: {filepath.name}")

            chunks = self.chunker.chunk_document(processed_document)
            self.stats["total_chunks"] += len(chunks)

            # Update statistics
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            self.stats["processing_time_ms"] += elapsed_ms
            self.stats["files_processed"] += 1

            logger.info(
                f"Processed: {filepath.name} | "
                f"Raw: {raw_length} chars | "
                f"Clean: {processed_length} chars | "
                f"Chunks: {len(chunks)} | "
                f"Time: {elapsed_ms:.0f}ms"
            )

            return chunks

        except (DocumentLoadError, PreprocessingError, ChunkingError) as e:
            logger.error(f"Failed to process {filepath.name}: {e}")
            self.stats["files_failed"] += 1
            return None

        except Exception as e:
            logger.error(f"Unexpected error processing {filepath.name}: {e}")
            self.stats["files_failed"] += 1
            return None

    def process_directory(
        self,
        input_dir: Path,
        recursive: bool = False,
    ) -> list[TextChunk]:
        """
        Process all documents in a directory.

        Args:
            input_dir: Path to input directory
            recursive: Whether to search subdirectories

        Returns:
            List of all TextChunk objects
        """
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")

        if not input_dir.is_dir():
            raise ValueError(f"Path is not a directory: {input_dir}")

        all_chunks = []

        # Find all supported files
        patterns = ["*.pdf", "*.txt"]
        files = []

        for pattern in patterns:
            if recursive:
                files.extend(input_dir.rglob(pattern))
            else:
                files.extend(input_dir.glob(pattern))

        # Sort for consistent ordering
        files = sorted(set(files))

        if not files:
            logger.warning(f"No supported files found in {input_dir}")
            return []

        logger.info(f"Found {len(files)} files to process in {input_dir}")

        # Process each file
        for filepath in files:
            chunks = self.process_file(filepath)
            if chunks:
                all_chunks.extend(chunks)

        return all_chunks

    def get_stats(self) -> dict:
        """Get processing statistics."""
        stats = self.stats.copy()

        # Calculate averages
        if stats["files_processed"] > 0:
            stats["avg_chunks_per_file"] = stats["total_chunks"] / stats["files_processed"]
            stats["avg_time_per_file_ms"] = stats["processing_time_ms"] / stats["files_processed"]
        else:
            stats["avg_chunks_per_file"] = 0
            stats["avg_time_per_file_ms"] = 0

        # Calculate reduction ratio
        if stats["total_chars_raw"] > 0:
            stats["reduction_ratio"] = 1 - (stats["total_chars_processed"] / stats["total_chars_raw"])
        else:
            stats["reduction_ratio"] = 0

        return stats


def save_chunks(
    chunks: list[TextChunk],
    output_dir: Path,
    output_format: str = "json",
) -> Path:
    """
    Save processed chunks to output directory.

    Args:
        chunks: List of TextChunk objects
        output_dir: Output directory path
        output_format: Output format ('json' or 'jsonl')

    Returns:
        Path to the output file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if output_format == "jsonl":
        # Save as JSON Lines (one JSON object per line)
        output_file = output_dir / f"chunks_{timestamp}.jsonl"
        with open(output_file, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    else:
        # Save as single JSON file
        output_file = output_dir / f"chunks_{timestamp}.json"
        data = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "total_chunks": len(chunks),
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
            },
            "chunks": [chunk.to_dict() for chunk in chunks],
        }
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved {len(chunks)} chunks to {output_file}")
    return output_file


def main():
    """Main entry point for the ingestion script."""
    parser = argparse.ArgumentParser(
        description="Ingest medical documents for RAG pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/ingest_documents.py --input data/sample
  python scripts/ingest_documents.py --input data/raw --output data/processed
  python scripts/ingest_documents.py --input docs/ --recursive --verbose
        """,
    )

    parser.add_argument(
        "--input", "-i",
        type=str,
        default="data/sample",
        help="Input directory containing documents (default: data/sample)",
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/processed",
        help="Output directory for processed chunks (default: data/processed)",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help=f"Chunk size in characters (default: {settings.chunk_size})",
    )

    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help=f"Chunk overlap in characters (default: {settings.chunk_overlap})",
    )

    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="Search subdirectories recursively",
    )

    parser.add_argument(
        "--format", "-f",
        choices=["json", "jsonl"],
        default="json",
        help="Output format (default: json)",
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Log level (default: INFO)",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = "DEBUG" if args.verbose else args.log_level
    setup_logger(level=log_level)

    # Convert paths
    input_dir = PROJECT_ROOT / args.input
    output_dir = PROJECT_ROOT / args.output

    logger.info("=" * 60)
    logger.info("RAGnosis-AI Document Ingestion")
    logger.info("=" * 60)
    logger.info(f"Input directory:  {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Chunk size:       {args.chunk_size or settings.chunk_size}")
    logger.info(f"Chunk overlap:    {args.chunk_overlap or settings.chunk_overlap}")
    logger.info(f"Recursive:        {args.recursive}")
    logger.info(f"Output format:    {args.format}")
    logger.info("=" * 60)

    # Initialize pipeline
    pipeline = IngestionPipeline(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        verbose=args.verbose,
    )

    # Process documents
    try:
        start_time = time.perf_counter()

        chunks = pipeline.process_directory(
            input_dir=input_dir,
            recursive=args.recursive,
        )

        total_time = time.perf_counter() - start_time

        if not chunks:
            logger.warning("No chunks generated. Check input directory and file formats.")
            sys.exit(1)

        # Save chunks
        output_file = save_chunks(
            chunks=chunks,
            output_dir=output_dir,
            output_format=args.format,
        )

        # Print statistics
        stats = pipeline.get_stats()

        logger.info("")
        logger.info("=" * 60)
        logger.info("INGESTION COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Files processed:     {stats['files_processed']}")
        logger.info(f"Files failed:        {stats['files_failed']}")
        logger.info(f"Total chunks:        {stats['total_chunks']}")
        logger.info(f"Avg chunks/file:     {stats['avg_chunks_per_file']:.1f}")
        logger.info(f"Raw characters:      {stats['total_chars_raw']:,}")
        logger.info(f"Processed chars:     {stats['total_chars_processed']:,}")
        logger.info(f"Reduction ratio:     {stats['reduction_ratio']*100:.1f}%")
        logger.info(f"Total time:          {total_time:.2f}s")
        logger.info(f"Output file:         {output_file}")
        logger.info("=" * 60)

        # Return success
        sys.exit(0)

    except FileNotFoundError as e:
        logger.error(f"Directory not found: {e}")
        sys.exit(1)

    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
