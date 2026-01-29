#!/usr/bin/env python
"""
Build Index Script
==================
CLI script to build the FAISS vector index from processed chunks.

This script:
1. Loads processed chunks from data/processed (JSON/JSONL format)
2. Generates embeddings using the configured model
3. Builds a FAISS index
4. Saves the index and metadata to vectorstore/

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --input data/processed/chunks_20250129.json
    python scripts/build_index.py --rebuild --verbose
    python scripts/build_index.py --help

Prerequisites:
    Run scripts/ingest_documents.py first to create processed chunks.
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
from app.core.exceptions import (
    EmbeddingError,
    VectorStoreError,
    IndexNotFoundError,
)
from app.utils.logger import setup_logger, logger
from app.embeddings.embedding_model import EmbeddingModel, get_embedding_model
from app.embeddings.vector_store import FAISSVectorStore


class IndexBuilder:
    """
    Builds FAISS index from processed document chunks.

    Handles loading chunks, generating embeddings, and creating the index.
    """

    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        batch_size: Optional[int] = None,
        verbose: bool = False,
    ):
        """
        Initialize the index builder.

        Args:
            embedding_model: EmbeddingModel instance (uses default if not provided)
            batch_size: Batch size for embedding generation
            verbose: Enable verbose logging
        """
        self.embedding_model = embedding_model or get_embedding_model()
        self.batch_size = batch_size or settings.embedding_batch_size
        self.verbose = verbose

        # Statistics
        self.stats = {
            "chunks_processed": 0,
            "embeddings_generated": 0,
            "embedding_time_ms": 0,
            "index_build_time_ms": 0,
            "total_time_ms": 0,
        }

    def load_chunks_from_json(self, filepath: Path) -> list[dict]:
        """
        Load chunks from a JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            List of chunk dictionaries
        """
        logger.info(f"Loading chunks from: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Handle both formats: list of chunks or dict with "chunks" key
        if isinstance(data, list):
            chunks = data
        elif isinstance(data, dict) and "chunks" in data:
            chunks = data["chunks"]
        else:
            raise ValueError(f"Invalid chunk file format: {filepath}")

        logger.info(f"Loaded {len(chunks)} chunks")
        return chunks

    def load_chunks_from_jsonl(self, filepath: Path) -> list[dict]:
        """
        Load chunks from a JSONL file (one JSON object per line).

        Args:
            filepath: Path to JSONL file

        Returns:
            List of chunk dictionaries
        """
        logger.info(f"Loading chunks from: {filepath}")

        chunks = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))

        logger.info(f"Loaded {len(chunks)} chunks")
        return chunks

    def load_chunks(self, input_path: Path) -> list[dict]:
        """
        Load chunks from a file (auto-detect format).

        Args:
            input_path: Path to chunk file or directory

        Returns:
            List of chunk dictionaries
        """
        if input_path.is_dir():
            # Find the most recent chunk file
            json_files = list(input_path.glob("chunks_*.json"))
            jsonl_files = list(input_path.glob("chunks_*.jsonl"))

            all_files = json_files + jsonl_files
            if not all_files:
                raise FileNotFoundError(f"No chunk files found in {input_path}")

            # Use most recent file
            input_path = max(all_files, key=lambda f: f.stat().st_mtime)
            logger.info(f"Using most recent chunk file: {input_path.name}")

        # Load based on extension
        if input_path.suffix == ".jsonl":
            return self.load_chunks_from_jsonl(input_path)
        else:
            return self.load_chunks_from_json(input_path)

    def build_index(
        self,
        chunks: list[dict],
        output_path: Optional[Path] = None,
    ) -> FAISSVectorStore:
        """
        Build FAISS index from chunks.

        Args:
            chunks: List of chunk dictionaries
            output_path: Path to save the index

        Returns:
            FAISSVectorStore with the built index
        """
        if not chunks:
            raise ValueError("No chunks provided")

        total_start = time.perf_counter()

        # Extract texts and metadata
        texts = []
        metadatas = []

        for chunk in chunks:
            # Handle both nested and flat formats
            if "content" in chunk:
                texts.append(chunk["content"])
                metadatas.append(chunk.get("metadata", {}))
            elif "text" in chunk:
                texts.append(chunk["text"])
                metadatas.append(chunk.get("metadata", {}))
            else:
                logger.warning(f"Chunk missing content field: {chunk.keys()}")
                continue

        if not texts:
            raise ValueError("No valid text content found in chunks")

        self.stats["chunks_processed"] = len(texts)

        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embed_start = time.perf_counter()

        embeddings = self.embedding_model.embed_texts(
            texts,
            batch_size=self.batch_size,
            show_progress=self.verbose,
        )

        embed_time = (time.perf_counter() - embed_start) * 1000
        self.stats["embedding_time_ms"] = embed_time
        self.stats["embeddings_generated"] = len(embeddings)

        texts_per_sec = len(texts) / (embed_time / 1000) if embed_time > 0 else 0
        logger.info(
            f"Embeddings generated | Count: {len(embeddings)} | "
            f"Time: {embed_time:.0f}ms | Rate: {texts_per_sec:.1f}/sec"
        )

        # Create vector store
        logger.info("Building FAISS index...")
        index_start = time.perf_counter()

        vector_store = FAISSVectorStore(
            dimension=self.embedding_model.dimension,
            normalize=True,
        )

        vector_store.add_vectors(
            embeddings=embeddings,
            texts=texts,
            metadatas=metadatas,
        )

        index_time = (time.perf_counter() - index_start) * 1000
        self.stats["index_build_time_ms"] = index_time

        logger.info(
            f"FAISS index built | Vectors: {vector_store.total_vectors} | "
            f"Time: {index_time:.0f}ms"
        )

        # Save index
        if output_path:
            save_path = vector_store.save(output_path)
            logger.info(f"Index saved to: {save_path}")

        total_time = (time.perf_counter() - total_start) * 1000
        self.stats["total_time_ms"] = total_time

        return vector_store

    def get_stats(self) -> dict:
        """Get build statistics."""
        stats = self.stats.copy()

        # Calculate rates
        if stats["embedding_time_ms"] > 0:
            stats["embedding_rate_per_sec"] = (
                stats["embeddings_generated"] / (stats["embedding_time_ms"] / 1000)
            )
        else:
            stats["embedding_rate_per_sec"] = 0

        return stats


def find_latest_chunk_file(directory: Path) -> Optional[Path]:
    """
    Find the most recent chunk file in a directory.

    Args:
        directory: Directory to search

    Returns:
        Path to most recent chunk file or None
    """
    if not directory.exists():
        return None

    json_files = list(directory.glob("chunks_*.json"))
    jsonl_files = list(directory.glob("chunks_*.jsonl"))

    all_files = json_files + jsonl_files
    if not all_files:
        return None

    return max(all_files, key=lambda f: f.stat().st_mtime)


def main():
    """Main entry point for the index build script."""
    parser = argparse.ArgumentParser(
        description="Build FAISS vector index from processed chunks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/build_index.py
  python scripts/build_index.py --input data/processed/chunks_20250129.json
  python scripts/build_index.py --output vectorstore/custom_index
  python scripts/build_index.py --rebuild --verbose
        """,
    )

    parser.add_argument(
        "--input", "-i",
        type=str,
        default="data/processed",
        help="Input file or directory with processed chunks (default: data/processed)",
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default="vectorstore",
        help="Output directory for FAISS index (default: vectorstore)",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Batch size for embedding generation (default: {settings.embedding_batch_size})",
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild even if index exists",
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging and progress bars",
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
    input_path = PROJECT_ROOT / args.input
    output_path = PROJECT_ROOT / args.output

    # Check if index exists
    index_file = output_path / f"{settings.faiss_index_name}.faiss"
    if index_file.exists() and not args.rebuild:
        logger.warning(
            f"Index already exists at {index_file}. "
            "Use --rebuild to force rebuild."
        )
        # Show existing index stats
        try:
            store = FAISSVectorStore()
            store.load(output_path)
            stats = store.get_stats()
            logger.info(f"Existing index: {stats.total_vectors} vectors")
        except Exception:
            pass
        sys.exit(0)

    logger.info("=" * 60)
    logger.info("RAGnosis-AI Index Builder")
    logger.info("=" * 60)
    logger.info(f"Input path:    {input_path}")
    logger.info(f"Output path:   {output_path}")
    logger.info(f"Batch size:    {args.batch_size or settings.embedding_batch_size}")
    logger.info(f"Model:         {settings.embedding_model_name}")
    logger.info("=" * 60)

    # Find chunk file
    if input_path.is_file():
        chunk_file = input_path
    else:
        chunk_file = find_latest_chunk_file(input_path)
        if chunk_file is None:
            logger.error(
                f"No chunk files found in {input_path}. "
                "Run scripts/ingest_documents.py first."
            )
            sys.exit(1)

    logger.info(f"Using chunk file: {chunk_file}")

    # Initialize builder
    builder = IndexBuilder(
        batch_size=args.batch_size,
        verbose=args.verbose,
    )

    try:
        # Load chunks
        chunks = builder.load_chunks(chunk_file)

        if not chunks:
            logger.error("No chunks loaded. Check input file format.")
            sys.exit(1)

        # Build index
        vector_store = builder.build_index(
            chunks=chunks,
            output_path=output_path,
        )

        # Get statistics
        stats = builder.get_stats()
        index_stats = vector_store.get_stats()

        # Print summary
        logger.info("")
        logger.info("=" * 60)
        logger.info("INDEX BUILD COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Chunks processed:      {stats['chunks_processed']}")
        logger.info(f"Embeddings generated:  {stats['embeddings_generated']}")
        logger.info(f"Embedding time:        {stats['embedding_time_ms']:.0f}ms")
        logger.info(f"Embedding rate:        {stats['embedding_rate_per_sec']:.1f} chunks/sec")
        logger.info(f"Index build time:      {stats['index_build_time_ms']:.0f}ms")
        logger.info(f"Total time:            {stats['total_time_ms']:.0f}ms")
        logger.info("-" * 60)
        logger.info(f"Total vectors:         {index_stats.total_vectors}")
        logger.info(f"Dimension:             {index_stats.dimension}")
        logger.info(f"Index type:            {index_stats.index_type}")
        logger.info(f"Memory usage:          {index_stats.memory_usage_mb:.2f} MB")
        logger.info(f"Index location:        {output_path}")
        logger.info("=" * 60)

        sys.exit(0)

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)

    except (EmbeddingError, VectorStoreError) as e:
        logger.error(f"Build failed: {e}")
        sys.exit(1)

    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
