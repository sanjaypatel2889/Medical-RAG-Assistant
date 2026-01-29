"""
Retrieval Module
================
RAG retrieval and context assembly.

This module provides:
- QueryProcessor: Query normalization and validation
- RAGRetriever: Context retrieval from vector store
"""

from app.retrieval.query_processor import (
    QueryProcessor,
    ProcessedQuery,
    get_query_processor,
    process_query,
    validate_query,
)
from app.retrieval.retriever import (
    RAGRetriever,
    RetrievedContext,
    get_retriever,
    retrieve_context,
)

__all__ = [
    # Query Processor
    "QueryProcessor",
    "ProcessedQuery",
    "get_query_processor",
    "process_query",
    "validate_query",
    # Retriever
    "RAGRetriever",
    "RetrievedContext",
    "get_retriever",
    "retrieve_context",
]
