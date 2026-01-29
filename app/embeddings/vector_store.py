"""
FAISS Vector Store
==================
Manages FAISS index for vector storage and retrieval.

This module provides:
- FAISS index creation (IndexFlatIP for cosine similarity)
- Vector addition with metadata
- Similarity search
- Index persistence (save/load)
- Index statistics and management

Uses IndexFlatIP (Inner Product) with normalized vectors for cosine similarity.
"""

import pickle
import time
from pathlib import Path
from typing import Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np

import faiss

from app.core.config import settings
from app.core.exceptions import (
    VectorStoreError,
    IndexNotFoundError,
    IndexCreationError,
    IndexSaveError,
    IndexLoadError,
    SimilaritySearchError,
)
from app.utils.logger import logger, log_execution_time, rag_logger


@dataclass
class SearchResult:
    """
    Result from a similarity search.

    Attributes:
        content: The text content of the chunk
        score: Similarity score (higher is better for cosine similarity)
        metadata: Associated metadata dictionary
        index: Index position in the vector store
    """
    content: str
    score: float
    metadata: dict[str, Any]
    index: int

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
            "index": self.index,
        }


@dataclass
class VectorStoreStats:
    """
    Statistics for the vector store.

    Attributes:
        total_vectors: Number of vectors in the index
        dimension: Vector dimension
        index_type: Type of FAISS index
        is_trained: Whether the index is trained
        memory_usage_mb: Estimated memory usage in MB
        created_at: When the index was created
        last_updated: When the index was last updated
    """
    total_vectors: int
    dimension: int
    index_type: str
    is_trained: bool
    memory_usage_mb: float
    created_at: Optional[str] = None
    last_updated: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "total_vectors": self.total_vectors,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "is_trained": self.is_trained,
            "memory_usage_mb": self.memory_usage_mb,
            "created_at": self.created_at,
            "last_updated": self.last_updated,
        }


class FAISSVectorStore:
    """
    FAISS-based vector store for similarity search.

    Uses IndexFlatIP (Inner Product) with L2-normalized vectors,
    which is equivalent to cosine similarity.

    Example:
        >>> store = FAISSVectorStore(dimension=384)
        >>> store.add_vectors(embeddings, texts, metadatas)
        >>> results = store.search(query_embedding, k=5)
        >>> store.save("vectorstore/index")
    """

    def __init__(
        self,
        dimension: Optional[int] = None,
        index_path: Optional[Path] = None,
        normalize: bool = True,
    ):
        """
        Initialize the vector store.

        Args:
            dimension: Embedding dimension (default from config)
            index_path: Path to load existing index from
            normalize: Whether to L2-normalize vectors before adding
        """
        self.dimension = dimension or settings.embedding_dimension
        self.normalize = normalize

        # Initialize storage
        self._index: Optional[faiss.IndexFlatIP] = None
        self._texts: list[str] = []
        self._metadatas: list[dict] = []
        self._created_at: Optional[str] = None
        self._last_updated: Optional[str] = None

        # Load existing index if path provided
        if index_path:
            self.load(index_path)
        else:
            self._create_index()

        logger.debug(
            f"FAISSVectorStore initialized | Dimension: {self.dimension} | "
            f"Normalize: {self.normalize}"
        )

    def _create_index(self) -> None:
        """Create a new FAISS index."""
        try:
            # Use IndexFlatIP for inner product (cosine similarity with normalized vectors)
            self._index = faiss.IndexFlatIP(self.dimension)
            self._texts = []
            self._metadatas = []
            self._created_at = datetime.now().isoformat()
            self._last_updated = self._created_at

            logger.info(f"Created new FAISS index | Dimension: {self.dimension}")

        except Exception as e:
            raise IndexCreationError(
                f"Failed to create FAISS index: {e}",
                dimension=self.dimension
            )

    def _normalize_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """L2-normalize vectors for cosine similarity."""
        if not self.normalize:
            return vectors

        # Ensure float32
        vectors = vectors.astype(np.float32)

        # L2 normalize
        faiss.normalize_L2(vectors)

        return vectors

    @property
    def is_empty(self) -> bool:
        """Check if the index is empty."""
        return self._index is None or self._index.ntotal == 0

    @property
    def total_vectors(self) -> int:
        """Get total number of vectors in the index."""
        if self._index is None:
            return 0
        return self._index.ntotal

    @log_execution_time
    def add_vectors(
        self,
        embeddings: np.ndarray,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> int:
        """
        Add vectors with associated texts and metadata to the index.

        Args:
            embeddings: Numpy array of shape (n, dimension)
            texts: List of text content for each vector
            metadatas: Optional list of metadata dicts for each vector

        Returns:
            Number of vectors added

        Raises:
            VectorStoreError: If adding vectors fails
        """
        if self._index is None:
            self._create_index()

        # Validate inputs
        if len(embeddings) == 0:
            logger.warning("No embeddings provided to add")
            return 0

        if len(embeddings) != len(texts):
            raise VectorStoreError(
                f"Mismatch: {len(embeddings)} embeddings vs {len(texts)} texts"
            )

        if embeddings.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Dimension mismatch: expected {self.dimension}, got {embeddings.shape[1]}"
            )

        # Default empty metadata if not provided
        if metadatas is None:
            metadatas = [{} for _ in range(len(texts))]

        if len(metadatas) != len(texts):
            raise VectorStoreError(
                f"Mismatch: {len(metadatas)} metadatas vs {len(texts)} texts"
            )

        try:
            # Normalize vectors
            normalized = self._normalize_vectors(embeddings.copy())

            # Add to FAISS index
            self._index.add(normalized)

            # Store texts and metadata
            self._texts.extend(texts)
            self._metadatas.extend(metadatas)

            # Update timestamp
            self._last_updated = datetime.now().isoformat()

            logger.info(
                f"Added {len(embeddings)} vectors | "
                f"Total: {self.total_vectors}"
            )

            return len(embeddings)

        except Exception as e:
            raise VectorStoreError(f"Failed to add vectors: {e}")

    def add_vector(
        self,
        embedding: np.ndarray,
        text: str,
        metadata: Optional[dict] = None,
    ) -> int:
        """
        Add a single vector to the index.

        Args:
            embedding: Numpy array of shape (dimension,)
            text: Text content
            metadata: Optional metadata dict

        Returns:
            Index position of the added vector
        """
        embedding_2d = embedding.reshape(1, -1)
        self.add_vectors(
            embeddings=embedding_2d,
            texts=[text],
            metadatas=[metadata or {}],
        )
        return self.total_vectors - 1

    @log_execution_time
    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        """
        Search for similar vectors.

        Args:
            query_embedding: Query vector of shape (dimension,)
            k: Number of results to return
            threshold: Minimum similarity score threshold (optional)

        Returns:
            List of SearchResult objects, sorted by score (descending)

        Raises:
            SimilaritySearchError: If search fails
            IndexNotFoundError: If index is empty
        """
        if self.is_empty:
            raise IndexNotFoundError(str(settings.get_faiss_index_path()))

        if query_embedding.shape[0] != self.dimension:
            raise SimilaritySearchError(
                f"Dimension mismatch: expected {self.dimension}, got {query_embedding.shape[0]}",
                query_length=query_embedding.shape[0]
            )

        try:
            start_time = time.perf_counter()

            # Prepare query vector
            query = query_embedding.reshape(1, -1).astype(np.float32)
            if self.normalize:
                faiss.normalize_L2(query)

            # Limit k to available vectors
            k = min(k, self.total_vectors)

            # Search
            scores, indices = self._index.search(query, k)

            # Build results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:  # FAISS returns -1 for no result
                    continue

                # Apply threshold filter
                if threshold is not None and score < threshold:
                    continue

                result = SearchResult(
                    content=self._texts[idx],
                    score=float(score),
                    metadata=self._metadatas[idx],
                    index=int(idx),
                )
                results.append(result)

            elapsed_ms = (time.perf_counter() - start_time) * 1000

            if results:
                rag_logger.log_retrieval(
                    query_length=len(str(query_embedding)),
                    num_results=len(results),
                    top_score=results[0].score,
                    retrieval_time_ms=elapsed_ms,
                )

            logger.debug(
                f"Search completed | Results: {len(results)} | "
                f"Top score: {results[0].score if results else 0:.3f} | "
                f"Time: {elapsed_ms:.1f}ms"
            )

            return results

        except IndexNotFoundError:
            raise
        except Exception as e:
            raise SimilaritySearchError(f"Search failed: {e}")

    @log_execution_time
    def save(self, path: Optional[Path] = None) -> Path:
        """
        Save the index and metadata to disk.

        Args:
            path: Directory path to save to (default from config)

        Returns:
            Path where index was saved

        Raises:
            IndexSaveError: If saving fails
        """
        if self._index is None:
            raise IndexSaveError("", "No index to save")

        path = Path(path) if path else settings.get_vectorstore_path()
        path.mkdir(parents=True, exist_ok=True)

        index_file = path / f"{settings.faiss_index_name}.faiss"
        metadata_file = path / f"{settings.faiss_index_name}_metadata.pkl"

        try:
            # Save FAISS index
            faiss.write_index(self._index, str(index_file))

            # Save metadata (texts + metadatas + timestamps)
            metadata = {
                "texts": self._texts,
                "metadatas": self._metadatas,
                "dimension": self.dimension,
                "normalize": self.normalize,
                "created_at": self._created_at,
                "last_updated": self._last_updated,
                "total_vectors": self.total_vectors,
            }

            with open(metadata_file, "wb") as f:
                pickle.dump(metadata, f)

            logger.info(
                f"Index saved | Path: {path} | "
                f"Vectors: {self.total_vectors}"
            )

            return path

        except Exception as e:
            raise IndexSaveError(str(index_file), str(e))

    @log_execution_time
    def load(self, path: Optional[Path] = None) -> None:
        """
        Load an index and metadata from disk.

        Args:
            path: Directory path to load from (default from config)

        Raises:
            IndexLoadError: If loading fails
            IndexNotFoundError: If index files don't exist
        """
        path = Path(path) if path else settings.get_vectorstore_path()

        index_file = path / f"{settings.faiss_index_name}.faiss"
        metadata_file = path / f"{settings.faiss_index_name}_metadata.pkl"

        if not index_file.exists():
            raise IndexNotFoundError(str(index_file))

        try:
            # Load FAISS index
            self._index = faiss.read_index(str(index_file))

            # Load metadata
            if metadata_file.exists():
                with open(metadata_file, "rb") as f:
                    metadata = pickle.load(f)

                self._texts = metadata.get("texts", [])
                self._metadatas = metadata.get("metadatas", [])
                self.dimension = metadata.get("dimension", self.dimension)
                self.normalize = metadata.get("normalize", self.normalize)
                self._created_at = metadata.get("created_at")
                self._last_updated = metadata.get("last_updated")
            else:
                logger.warning("Metadata file not found, using empty metadata")
                self._texts = [""] * self._index.ntotal
                self._metadatas = [{}] * self._index.ntotal

            logger.info(
                f"Index loaded | Path: {path} | "
                f"Vectors: {self.total_vectors}"
            )

        except IndexNotFoundError:
            raise
        except Exception as e:
            raise IndexLoadError(str(index_file), str(e))

    def get_stats(self) -> VectorStoreStats:
        """
        Get statistics about the vector store.

        Returns:
            VectorStoreStats object
        """
        if self._index is None:
            return VectorStoreStats(
                total_vectors=0,
                dimension=self.dimension,
                index_type="None",
                is_trained=False,
                memory_usage_mb=0,
            )

        # Estimate memory usage (4 bytes per float32 * dimension * vectors)
        memory_bytes = self.total_vectors * self.dimension * 4
        memory_mb = memory_bytes / (1024 * 1024)

        return VectorStoreStats(
            total_vectors=self.total_vectors,
            dimension=self.dimension,
            index_type="IndexFlatIP",
            is_trained=self._index.is_trained,
            memory_usage_mb=round(memory_mb, 2),
            created_at=self._created_at,
            last_updated=self._last_updated,
        )

    def get_vector(self, index: int) -> tuple[np.ndarray, str, dict]:
        """
        Get a vector and its associated data by index.

        Args:
            index: Index of the vector

        Returns:
            Tuple of (embedding, text, metadata)

        Raises:
            IndexError: If index is out of bounds
        """
        if index < 0 or index >= self.total_vectors:
            raise IndexError(f"Index {index} out of bounds (0-{self.total_vectors-1})")

        # Reconstruct vector from FAISS
        embedding = self._index.reconstruct(index)

        return embedding, self._texts[index], self._metadatas[index]

    def delete_all(self) -> None:
        """Delete all vectors and reset the index."""
        self._create_index()
        logger.info("Vector store cleared")

    def exists(self, path: Optional[Path] = None) -> bool:
        """
        Check if an index exists at the given path.

        Args:
            path: Directory path to check

        Returns:
            True if index exists
        """
        path = Path(path) if path else settings.get_vectorstore_path()
        index_file = path / f"{settings.faiss_index_name}.faiss"
        return index_file.exists()


# =============================================================================
# Convenience functions
# =============================================================================
def get_vector_store(
    dimension: Optional[int] = None,
    load_existing: bool = True,
) -> FAISSVectorStore:
    """
    Get a vector store instance, optionally loading existing index.

    Args:
        dimension: Embedding dimension
        load_existing: Whether to load existing index if available

    Returns:
        FAISSVectorStore instance
    """
    store = FAISSVectorStore(dimension=dimension)

    if load_existing and store.exists():
        try:
            store.load()
        except Exception as e:
            logger.warning(f"Failed to load existing index: {e}")

    return store


def create_vector_store(
    embeddings: np.ndarray,
    texts: list[str],
    metadatas: Optional[list[dict]] = None,
    save_path: Optional[Path] = None,
) -> FAISSVectorStore:
    """
    Create a new vector store with the given data.

    Args:
        embeddings: Embedding vectors
        texts: Text content for each vector
        metadatas: Optional metadata for each vector
        save_path: Optional path to save the index

    Returns:
        FAISSVectorStore with the data added
    """
    dimension = embeddings.shape[1] if len(embeddings) > 0 else settings.embedding_dimension

    store = FAISSVectorStore(dimension=dimension)
    store.add_vectors(embeddings, texts, metadatas)

    if save_path:
        store.save(save_path)

    return store
