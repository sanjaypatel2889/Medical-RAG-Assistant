"""
Embeddings Module
=================
Embedding generation and vector store management.

This module provides:
- EmbeddingModel: HuggingFace SentenceTransformer embeddings
- FAISSVectorStore: FAISS-based vector storage and search
"""

from app.embeddings.embedding_model import (
    EmbeddingModel,
    get_embedding_model,
    embed_text,
    embed_texts,
    get_embedding_dimension,
)
from app.embeddings.vector_store import (
    FAISSVectorStore,
    SearchResult,
    VectorStoreStats,
    get_vector_store,
    create_vector_store,
)

__all__ = [
    # Embedding Model
    "EmbeddingModel",
    "get_embedding_model",
    "embed_text",
    "embed_texts",
    "get_embedding_dimension",
    # Vector Store
    "FAISSVectorStore",
    "SearchResult",
    "VectorStoreStats",
    "get_vector_store",
    "create_vector_store",
]
