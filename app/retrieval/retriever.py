"""
RAG Retriever
=============
Retrieves relevant context from the vector store for RAG.

This module provides:
- Query embedding and similarity search
- Relevance threshold filtering
- Context assembly from top-k results
- Source citation extraction
- Retrieval latency measurement

Core component of the RAG pipeline.
"""

import time
from typing import Optional
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import settings
from app.core.constants import INSUFFICIENT_CONTEXT_RESPONSE
from app.core.exceptions import (
    IndexNotFoundError,
    SimilaritySearchError,
    ValidationError,
)
from app.utils.logger import logger, rag_logger
from app.embeddings.embedding_model import EmbeddingModel, get_embedding_model
from app.embeddings.vector_store import FAISSVectorStore, SearchResult
from app.retrieval.query_processor import QueryProcessor, ProcessedQuery


@dataclass
class RetrievedContext:
    """
    Retrieved context for RAG generation.

    Attributes:
        query: Original query
        processed_query: Processed query used for retrieval
        context_text: Assembled context text for LLM
        chunks: List of retrieved chunks with scores
        sources: List of source citations
        retrieval_time_ms: Time taken for retrieval
        has_relevant_context: Whether relevant context was found
    """
    query: str
    processed_query: str
    context_text: str
    chunks: list[SearchResult]
    sources: list[dict]
    retrieval_time_ms: float
    has_relevant_context: bool = True

    def __len__(self) -> int:
        """Return number of chunks."""
        return len(self.chunks)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "query": self.query,
            "processed_query": self.processed_query,
            "context_text": self.context_text,
            "num_chunks": len(self.chunks),
            "sources": self.sources,
            "retrieval_time_ms": self.retrieval_time_ms,
            "has_relevant_context": self.has_relevant_context,
        }


class RAGRetriever:
    """
    Retrieves relevant context from the vector store.

    Combines query processing, embedding, and similarity search
    to find the most relevant chunks for a given query.

    Example:
        >>> retriever = RAGRetriever()
        >>> context = retriever.retrieve("What are the side effects of metformin?")
        >>> print(context.context_text)
        >>> print(f"Found {len(context.chunks)} relevant chunks")
    """

    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        vector_store: Optional[FAISSVectorStore] = None,
        query_processor: Optional[QueryProcessor] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        max_context_length: Optional[int] = None,
    ):
        """
        Initialize the retriever.

        Args:
            embedding_model: Model for query embedding (uses default if None)
            vector_store: Vector store for search (loads from disk if None)
            query_processor: Query processor (uses default if None)
            top_k: Number of results to retrieve (default from config)
            similarity_threshold: Minimum similarity score (default from config)
            max_context_length: Maximum context length in chars (default from config)
        """
        self.embedding_model = embedding_model or get_embedding_model()
        self.query_processor = query_processor or QueryProcessor()

        self.top_k = top_k or settings.retrieval_top_k
        self.similarity_threshold = similarity_threshold or settings.similarity_threshold
        self.max_context_length = max_context_length or settings.max_context_length

        # Load vector store
        if vector_store:
            self.vector_store = vector_store
        else:
            self.vector_store = self._load_vector_store()

        logger.debug(
            f"RAGRetriever initialized | Top-K: {self.top_k} | "
            f"Threshold: {self.similarity_threshold}"
        )

    def _load_vector_store(self) -> FAISSVectorStore:
        """
        Load vector store from disk.

        Returns:
            Loaded FAISSVectorStore

        Raises:
            IndexNotFoundError: If index doesn't exist
        """
        store = FAISSVectorStore(dimension=self.embedding_model.dimension)

        index_path = settings.get_vectorstore_path()
        if not store.exists(index_path):
            raise IndexNotFoundError(str(index_path))

        store.load(index_path)
        logger.info(f"Vector store loaded | Vectors: {store.total_vectors}")

        return store

    def _process_query(self, query: str) -> ProcessedQuery:
        """
        Process and validate the query.

        Args:
            query: Raw query string

        Returns:
            ProcessedQuery object
        """
        return self.query_processor.process(query)

    def _embed_query(self, query: str) -> "np.ndarray":
        """
        Generate embedding for the query.

        Args:
            query: Query text

        Returns:
            Query embedding vector
        """
        return self.embedding_model.embed_query(query)

    def _filter_by_threshold(
        self,
        results: list[SearchResult],
    ) -> list[SearchResult]:
        """
        Filter results by similarity threshold.

        Args:
            results: Search results to filter

        Returns:
            Filtered results
        """
        filtered = [r for r in results if r.score >= self.similarity_threshold]

        if len(filtered) < len(results):
            logger.debug(
                f"Filtered {len(results) - len(filtered)} results "
                f"below threshold {self.similarity_threshold}"
            )

        return filtered

    def _assemble_context(
        self,
        chunks: list[SearchResult],
    ) -> tuple[str, list[dict]]:
        """
        Assemble context text from retrieved chunks.

        Args:
            chunks: Retrieved chunks with scores

        Returns:
            Tuple of (context_text, sources_list)
        """
        if not chunks:
            return "", []

        context_parts = []
        sources = []
        total_length = 0

        for i, chunk in enumerate(chunks):
            # Extract source information
            metadata = chunk.metadata or {}
            source_file = metadata.get("source_file", "Unknown")
            page_num = metadata.get("page_number", "N/A")

            # Create source citation
            source_info = {
                "index": i + 1,
                "source": source_file,
                "page": page_num,
                "score": round(chunk.score, 3),
                "chunk_id": metadata.get("chunk_id", ""),
            }
            sources.append(source_info)

            # Format chunk with source reference
            chunk_text = f"[Source {i + 1}: {source_file}, Page {page_num}]\n{chunk.content}"

            # Check context length limit
            if total_length + len(chunk_text) > self.max_context_length:
                logger.debug(
                    f"Context length limit reached at chunk {i + 1}"
                )
                break

            context_parts.append(chunk_text)
            total_length += len(chunk_text) + 2  # +2 for separator

        context_text = "\n\n".join(context_parts)

        return context_text, sources

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> RetrievedContext:
        """
        Retrieve relevant context for a query.

        Args:
            query: User query
            top_k: Override default top_k
            threshold: Override default similarity threshold

        Returns:
            RetrievedContext with assembled context and metadata

        Raises:
            ValidationError: If query is invalid
            IndexNotFoundError: If vector store not loaded
            SimilaritySearchError: If search fails
        """
        start_time = time.perf_counter()

        top_k = top_k or self.top_k
        threshold = threshold or self.similarity_threshold

        # Process query
        processed = self._process_query(query)
        if not processed.is_valid:
            raise ValidationError(
                processed.validation_error or "Invalid query",
                field="query"
            )

        try:
            # Embed query
            query_embedding = self._embed_query(processed.processed)

            # Search vector store
            results = self.vector_store.search(
                query_embedding=query_embedding,
                k=top_k,
                threshold=threshold,
            )

            # Filter by threshold (additional filtering)
            filtered_results = self._filter_by_threshold(results)

            # Assemble context
            context_text, sources = self._assemble_context(filtered_results)

            # Calculate retrieval time
            retrieval_time_ms = (time.perf_counter() - start_time) * 1000

            # Determine if we have relevant context
            has_relevant_context = len(filtered_results) > 0 and len(context_text) > 0

            # Log retrieval
            if filtered_results:
                rag_logger.log_retrieval(
                    query_length=len(query),
                    num_results=len(filtered_results),
                    top_score=filtered_results[0].score if filtered_results else 0,
                    retrieval_time_ms=retrieval_time_ms,
                )

            logger.info(
                f"Retrieval complete | Query: '{query[:50]}...' | "
                f"Results: {len(filtered_results)} | "
                f"Time: {retrieval_time_ms:.1f}ms"
            )

            return RetrievedContext(
                query=query,
                processed_query=processed.processed,
                context_text=context_text,
                chunks=filtered_results,
                sources=sources,
                retrieval_time_ms=retrieval_time_ms,
                has_relevant_context=has_relevant_context,
            )

        except IndexNotFoundError:
            raise
        except SimilaritySearchError:
            raise
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            raise SimilaritySearchError(str(e), query_length=len(query))

    def retrieve_with_scores(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[tuple[str, float, dict]]:
        """
        Retrieve chunks with their scores and metadata.

        Simplified interface returning (content, score, metadata) tuples.

        Args:
            query: User query
            top_k: Number of results

        Returns:
            List of (content, score, metadata) tuples
        """
        context = self.retrieve(query, top_k=top_k)

        return [
            (chunk.content, chunk.score, chunk.metadata)
            for chunk in context.chunks
        ]

    def check_index_status(self) -> dict:
        """
        Check the status of the vector store.

        Returns:
            Dictionary with index status information
        """
        if self.vector_store is None or self.vector_store.is_empty:
            return {
                "status": "not_loaded",
                "total_vectors": 0,
                "is_ready": False,
            }

        stats = self.vector_store.get_stats()
        return {
            "status": "ready",
            "total_vectors": stats.total_vectors,
            "dimension": stats.dimension,
            "memory_mb": stats.memory_usage_mb,
            "is_ready": True,
        }

    def reload_index(self) -> None:
        """Reload the vector store from disk."""
        self.vector_store = self._load_vector_store()
        logger.info("Vector store reloaded")


# =============================================================================
# Convenience functions
# =============================================================================
_default_retriever: Optional[RAGRetriever] = None


def get_retriever() -> RAGRetriever:
    """
    Get the default retriever instance.

    Returns:
        RAGRetriever instance

    Note: Creates a new retriever if none exists, which loads the vector store.
    """
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = RAGRetriever()
    return _default_retriever


def retrieve_context(
    query: str,
    top_k: Optional[int] = None,
    threshold: Optional[float] = None,
) -> RetrievedContext:
    """
    Quick function to retrieve context for a query.

    Args:
        query: User query
        top_k: Number of results
        threshold: Similarity threshold

    Returns:
        RetrievedContext object
    """
    retriever = get_retriever()
    return retriever.retrieve(query, top_k=top_k, threshold=threshold)
