"""
Embedding Model
===============
Generates embeddings using HuggingFace SentenceTransformers.

This module provides:
- Lazy model loading (singleton pattern)
- CPU-optimized execution
- Batch embedding generation
- Embedding dimension validation
- Model caching for performance

Default model: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)
"""

import time
from typing import Optional, Union
from functools import lru_cache
import numpy as np

from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.core.exceptions import (
    EmbeddingError,
    EmbeddingModelLoadError,
    EmbeddingGenerationError,
)
from app.utils.logger import logger, log_execution_time, rag_logger


class EmbeddingModel:
    """
    Generates text embeddings using SentenceTransformers.

    Uses lazy loading and caching for optimal performance.
    Supports CPU execution without GPU dependencies.

    Example:
        >>> model = EmbeddingModel()
        >>> embeddings = model.embed_texts(["Hello world", "Medical text"])
        >>> print(embeddings.shape)  # (2, 384)
    """

    _instance: Optional["EmbeddingModel"] = None
    _model: Optional[SentenceTransformer] = None

    def __new__(cls, *args, **kwargs):
        """Singleton pattern - reuse the same instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
    ):
        """
        Initialize the embedding model.

        Args:
            model_name: HuggingFace model name (default from config)
            device: Device to use ('cpu' or 'cuda', default from config)
            normalize_embeddings: Whether to L2-normalize embeddings (for cosine similarity)
        """
        # Only initialize once (singleton)
        if hasattr(self, "_initialized") and self._initialized:
            return

        self.model_name = model_name or settings.embedding_model_name
        self.device = device or settings.device
        self.normalize_embeddings = normalize_embeddings
        self.expected_dimension = settings.embedding_dimension

        self._initialized = True
        self._model_loaded = False

        logger.debug(
            f"EmbeddingModel initialized | Model: {self.model_name} | "
            f"Device: {self.device} | Normalize: {self.normalize_embeddings}"
        )

    def _load_model(self) -> SentenceTransformer:
        """
        Load the SentenceTransformer model lazily.

        Returns:
            Loaded SentenceTransformer model

        Raises:
            EmbeddingModelLoadError: If model loading fails
        """
        if EmbeddingModel._model is not None:
            return EmbeddingModel._model

        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            start_time = time.perf_counter()

            # Load model with CPU device
            model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )

            # Validate embedding dimension
            test_embedding = model.encode("test", convert_to_numpy=True)
            actual_dimension = len(test_embedding)

            if actual_dimension != self.expected_dimension:
                logger.warning(
                    f"Embedding dimension mismatch! Expected: {self.expected_dimension}, "
                    f"Actual: {actual_dimension}. Updating expected dimension."
                )
                self.expected_dimension = actual_dimension

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.info(
                f"Model loaded successfully | Dimension: {actual_dimension} | "
                f"Time: {elapsed_ms:.0f}ms"
            )

            EmbeddingModel._model = model
            self._model_loaded = True

            return model

        except Exception as e:
            raise EmbeddingModelLoadError(
                self.model_name,
                f"Failed to load model: {str(e)}"
            )

    @property
    def model(self) -> SentenceTransformer:
        """Get the loaded model (lazy loading)."""
        return self._load_model()

    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        if not self._model_loaded:
            # Load model to get actual dimension
            self._load_model()
        return self.expected_dimension

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model_loaded

    @log_execution_time
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Numpy array of shape (dimension,)

        Raises:
            EmbeddingGenerationError: If embedding generation fails
        """
        if not text or not text.strip():
            raise EmbeddingGenerationError(
                self.model_name,
                text_length=0,
                reason="Empty text provided"
            )

        try:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
            )

            return embedding.astype(np.float32)

        except Exception as e:
            raise EmbeddingGenerationError(
                self.model_name,
                text_length=len(text),
                reason=str(e)
            )

    @log_execution_time
    def embed_texts(
        self,
        texts: list[str],
        batch_size: Optional[int] = None,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing (default from config)
            show_progress: Show progress bar

        Returns:
            Numpy array of shape (num_texts, dimension)

        Raises:
            EmbeddingGenerationError: If embedding generation fails
        """
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, self.dimension)

        # Filter empty texts
        valid_texts = []
        valid_indices = []
        for i, text in enumerate(texts):
            if text and text.strip():
                valid_texts.append(text)
                valid_indices.append(i)

        if not valid_texts:
            raise EmbeddingGenerationError(
                self.model_name,
                text_length=0,
                reason="All texts are empty"
            )

        batch_size = batch_size or settings.embedding_batch_size

        try:
            start_time = time.perf_counter()

            embeddings = self.model.encode(
                valid_texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=show_progress,
            )

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            texts_per_sec = len(valid_texts) / (elapsed_ms / 1000) if elapsed_ms > 0 else 0

            rag_logger.log_embedding(
                num_texts=len(valid_texts),
                processing_time_ms=elapsed_ms,
            )

            logger.debug(
                f"Generated {len(valid_texts)} embeddings | "
                f"Time: {elapsed_ms:.0f}ms | "
                f"Rate: {texts_per_sec:.1f} texts/sec"
            )

            # If some texts were filtered, create full array with zeros for empty texts
            if len(valid_texts) < len(texts):
                full_embeddings = np.zeros((len(texts), self.dimension), dtype=np.float32)
                for i, idx in enumerate(valid_indices):
                    full_embeddings[idx] = embeddings[i]
                return full_embeddings

            return embeddings.astype(np.float32)

        except Exception as e:
            raise EmbeddingGenerationError(
                self.model_name,
                text_length=sum(len(t) for t in valid_texts),
                reason=str(e)
            )

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a search query.

        This is an alias for embed_text, provided for semantic clarity.

        Args:
            query: Query text to embed

        Returns:
            Numpy array of shape (dimension,)
        """
        return self.embed_text(query)

    def similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Cosine similarity score (0-1 for normalized embeddings)
        """
        # If embeddings are normalized, dot product = cosine similarity
        if self.normalize_embeddings:
            return float(np.dot(embedding1, embedding2))

        # Otherwise, compute cosine similarity
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(embedding1, embedding2) / (norm1 * norm2))

    def validate_embedding(self, embedding: np.ndarray) -> bool:
        """
        Validate an embedding array.

        Args:
            embedding: Embedding to validate

        Returns:
            True if valid, False otherwise
        """
        if embedding is None:
            return False

        if not isinstance(embedding, np.ndarray):
            return False

        if embedding.ndim == 1:
            return embedding.shape[0] == self.dimension
        elif embedding.ndim == 2:
            return embedding.shape[1] == self.dimension

        return False

    def clear_cache(self) -> None:
        """Clear the model from memory (useful for testing)."""
        EmbeddingModel._model = None
        self._model_loaded = False
        logger.info("Embedding model cache cleared")


# =============================================================================
# Singleton accessor
# =============================================================================
@lru_cache(maxsize=1)
def get_embedding_model(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> EmbeddingModel:
    """
    Get the singleton embedding model instance.

    Args:
        model_name: HuggingFace model name (default from config)
        device: Device to use (default from config)

    Returns:
        EmbeddingModel instance
    """
    return EmbeddingModel(model_name=model_name, device=device)


# =============================================================================
# Convenience functions
# =============================================================================
def embed_text(text: str) -> np.ndarray:
    """
    Quick function to embed a single text.

    Args:
        text: Text to embed

    Returns:
        Embedding array
    """
    model = get_embedding_model()
    return model.embed_text(text)


def embed_texts(
    texts: list[str],
    batch_size: Optional[int] = None,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Quick function to embed multiple texts.

    Args:
        texts: List of texts to embed
        batch_size: Batch size for processing
        show_progress: Show progress bar

    Returns:
        Array of embeddings
    """
    model = get_embedding_model()
    return model.embed_texts(texts, batch_size=batch_size, show_progress=show_progress)


def get_embedding_dimension() -> int:
    """
    Get the embedding dimension for the configured model.

    Returns:
        Embedding dimension
    """
    model = get_embedding_model()
    return model.dimension
