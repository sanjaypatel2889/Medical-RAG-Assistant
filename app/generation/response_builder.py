"""
Response Builder
================
Formats final RAG responses with metadata and citations.

This module provides:
- Response formatting with citations
- Confidence score calculation
- Medical disclaimer attachment
- Structured response object
- Latency tracking

Combines retrieval and generation results into final output.
"""

import time
from typing import Optional
from dataclasses import dataclass, field
from datetime import datetime

from app.core.constants import MEDICAL_DISCLAIMER_SHORT, INSUFFICIENT_CONTEXT_RESPONSE
from app.utils.logger import logger, rag_logger
from app.retrieval.retriever import RetrievedContext
from app.generation.llm import GenerationResult

# Web search disclaimer - more cautious for web-sourced content
WEB_SEARCH_DISCLAIMER = (
    "This information was retrieved from web sources and may not be verified. "
    "Always consult a qualified healthcare professional for medical advice. "
    "The sources are provided for reference only."
)


@dataclass
class Source:
    """
    A source citation for the response.

    Attributes:
        index: Source index (1-based)
        document: Source document name
        page: Page number (if available)
        relevance_score: Similarity score
        chunk_id: Unique chunk identifier
        is_web_source: Whether this is from web search
        url: URL for web sources
    """
    index: int
    document: str
    page: Optional[int] = None
    relevance_score: float = 0.0
    chunk_id: Optional[str] = None
    is_web_source: bool = False
    url: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        result = {
            "index": self.index,
            "document": self.document,
            "page": self.page,
            "relevance_score": round(self.relevance_score, 3),
            "chunk_id": self.chunk_id,
            "is_web_source": self.is_web_source,
        }
        if self.url:
            result["url"] = self.url
        return result

    def __str__(self) -> str:
        if self.is_web_source and self.url:
            return f"[{self.index}] {self.document} - {self.url}"
        if self.page:
            return f"[{self.index}] {self.document}, Page {self.page}"
        return f"[{self.index}] {self.document}"


@dataclass
class RAGResponse:
    """
    Complete RAG response with answer, sources, and metadata.

    Attributes:
        query: Original user query
        answer: Generated answer text
        sources: List of source citations
        confidence: Confidence score (0-1)
        disclaimer: Medical disclaimer text
        retrieval_time_ms: Time for retrieval
        generation_time_ms: Time for LLM generation
        total_time_ms: Total processing time
        has_answer: Whether a valid answer was generated
        is_web_sourced: Whether the response is from web search
        created_at: Timestamp of response
    """
    query: str
    answer: str
    sources: list[Source]
    confidence: float
    disclaimer: str
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    has_answer: bool = True
    is_web_sourced: bool = False
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        """Convert to dictionary for API response."""
        return {
            "query": self.query,
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "confidence": round(self.confidence, 3),
            "disclaimer": self.disclaimer,
            "has_answer": self.has_answer,
            "is_web_sourced": self.is_web_sourced,
            "latency": {
                "retrieval_ms": round(self.retrieval_time_ms, 1),
                "generation_ms": round(self.generation_time_ms, 1),
                "total_ms": round(self.total_time_ms, 1),
            },
            "created_at": self.created_at,
        }

    def to_display_dict(self) -> dict:
        """Convert to dictionary for UI display (simplified)."""
        return {
            "answer": self.answer,
            "sources": [str(s) for s in self.sources],
            "confidence": f"{self.confidence * 100:.0f}%",
            "latency": f"{self.total_time_ms:.0f}ms",
        }


class ResponseBuilder:
    """
    Builds formatted responses from RAG results.

    Combines retrieval context and LLM output into
    a structured response with citations and metadata.

    Example:
        >>> builder = ResponseBuilder()
        >>> response = builder.build(context, generation_result)
        >>> print(response.answer)
        >>> print(response.sources)
    """

    def __init__(
        self,
        include_disclaimer: bool = True,
        disclaimer: Optional[str] = None,
        min_confidence_threshold: float = 0.3,
    ):
        """
        Initialize the response builder.

        Args:
            include_disclaimer: Whether to include medical disclaimer
            disclaimer: Custom disclaimer text (uses default if None)
            min_confidence_threshold: Minimum confidence for valid answer
        """
        self.include_disclaimer = include_disclaimer
        self.disclaimer = disclaimer or MEDICAL_DISCLAIMER_SHORT
        self.min_confidence_threshold = min_confidence_threshold

        logger.debug("ResponseBuilder initialized")

    def _calculate_confidence(
        self,
        context: RetrievedContext,
        generation_result: Optional[GenerationResult] = None,
    ) -> float:
        """
        Calculate confidence score based on retrieval quality.

        Confidence is based on:
        - Number of retrieved chunks
        - Similarity scores of top chunks
        - Whether context was found

        Args:
            context: Retrieved context
            generation_result: LLM generation result

        Returns:
            Confidence score (0.0-1.0)
        """
        if not context.has_relevant_context:
            return 0.0

        if not context.chunks:
            return 0.0

        # Base confidence on top-k similarity scores
        scores = [chunk.score for chunk in context.chunks]

        if not scores:
            return 0.0

        # Average of top scores (weighted toward top result)
        weights = [1.0 / (i + 1) for i in range(len(scores))]
        weighted_sum = sum(s * w for s, w in zip(scores, weights))
        total_weight = sum(weights)

        confidence = weighted_sum / total_weight

        # Boost if multiple relevant chunks found
        if len(scores) >= 3:
            confidence = min(confidence * 1.1, 1.0)

        return round(confidence, 3)

    def _extract_sources(self, context: RetrievedContext) -> list[Source]:
        """
        Extract source citations from retrieved context.

        Args:
            context: Retrieved context

        Returns:
            List of Source objects
        """
        sources = []

        for i, chunk in enumerate(context.chunks):
            metadata = chunk.metadata or {}

            source = Source(
                index=i + 1,
                document=metadata.get("source_file", "Unknown"),
                page=metadata.get("page_number"),
                relevance_score=chunk.score,
                chunk_id=metadata.get("chunk_id"),
            )
            sources.append(source)

        return sources

    def _format_answer(
        self,
        answer: str,
        has_context: bool,
    ) -> tuple[str, bool]:
        """
        Format the answer text.

        Args:
            answer: Raw answer from LLM
            has_context: Whether context was available

        Returns:
            Tuple of (formatted_answer, has_valid_answer)
        """
        if not has_context:
            return INSUFFICIENT_CONTEXT_RESPONSE, False

        if not answer or not answer.strip():
            return INSUFFICIENT_CONTEXT_RESPONSE, False

        # Clean up the answer
        answer = answer.strip()

        # Check for "I don't have" type responses
        no_info_phrases = [
            "i don't have sufficient information",
            "i cannot answer",
            "the context doesn't contain",
            "no relevant information",
            "not mentioned in the context",
        ]

        answer_lower = answer.lower()
        has_valid_answer = not any(phrase in answer_lower for phrase in no_info_phrases)

        return answer, has_valid_answer

    def build(
        self,
        context: RetrievedContext,
        generation_result: GenerationResult,
        total_start_time: Optional[float] = None,
    ) -> RAGResponse:
        """
        Build a complete RAG response.

        Args:
            context: Retrieved context from retriever
            generation_result: Result from LLM generation
            total_start_time: Start time for total latency calculation

        Returns:
            RAGResponse object
        """
        # Calculate total time
        total_time_ms = (
            context.retrieval_time_ms + generation_result.generation_time_ms
        )

        if total_start_time:
            total_time_ms = (time.perf_counter() - total_start_time) * 1000

        # Format answer
        answer, has_valid_answer = self._format_answer(
            generation_result.text,
            context.has_relevant_context,
        )

        # Extract sources
        sources = self._extract_sources(context)

        # Calculate confidence
        confidence = self._calculate_confidence(context, generation_result)

        # Adjust has_answer based on confidence
        has_answer = has_valid_answer and confidence >= self.min_confidence_threshold

        # Build response
        response = RAGResponse(
            query=context.query,
            answer=answer,
            sources=sources,
            confidence=confidence,
            disclaimer=self.disclaimer if self.include_disclaimer else "",
            retrieval_time_ms=context.retrieval_time_ms,
            generation_time_ms=generation_result.generation_time_ms,
            total_time_ms=total_time_ms,
            has_answer=has_answer,
        )

        # Log the query
        rag_logger.log_query(
            query=context.query,
            total_time_ms=total_time_ms,
            success=has_answer,
        )

        logger.info(
            f"Response built | Query: '{context.query[:50]}...' | "
            f"Confidence: {confidence:.2f} | "
            f"Sources: {len(sources)} | "
            f"Time: {total_time_ms:.0f}ms"
        )

        return response

    def build_no_context_response(
        self,
        query: str,
        retrieval_time_ms: float = 0,
    ) -> RAGResponse:
        """
        Build a response when no context is available.

        Args:
            query: Original query
            retrieval_time_ms: Time spent on retrieval

        Returns:
            RAGResponse indicating no context
        """
        return RAGResponse(
            query=query,
            answer=INSUFFICIENT_CONTEXT_RESPONSE,
            sources=[],
            confidence=0.0,
            disclaimer=self.disclaimer if self.include_disclaimer else "",
            retrieval_time_ms=retrieval_time_ms,
            generation_time_ms=0,
            total_time_ms=retrieval_time_ms,
            has_answer=False,
        )

    def build_error_response(
        self,
        query: str,
        error_message: str,
    ) -> RAGResponse:
        """
        Build an error response.

        Args:
            query: Original query
            error_message: Error message to include

        Returns:
            RAGResponse with error information
        """
        return RAGResponse(
            query=query,
            answer=f"I'm sorry, an error occurred while processing your question: {error_message}",
            sources=[],
            confidence=0.0,
            disclaimer=self.disclaimer if self.include_disclaimer else "",
            retrieval_time_ms=0,
            generation_time_ms=0,
            total_time_ms=0,
            has_answer=False,
        )

    def build_web_response(
        self,
        query: str,
        answer: str,
        web_context,  # WebSearchContext from web_search module
        generation_result: GenerationResult,
        total_start_time: Optional[float] = None,
    ) -> RAGResponse:
        """
        Build a response from web search results.

        Args:
            query: Original query
            answer: Generated answer from LLM
            web_context: WebSearchContext with web search results
            generation_result: LLM generation result
            total_start_time: Start time for total latency calculation

        Returns:
            RAGResponse with web-sourced content
        """
        # Calculate total time
        total_time_ms = web_context.search_time_ms + generation_result.generation_time_ms

        if total_start_time:
            total_time_ms = (time.perf_counter() - total_start_time) * 1000

        # Extract sources from web results
        sources = []
        for i, result in enumerate(web_context.results):
            source = Source(
                index=i + 1,
                document=result.title,
                page=None,
                relevance_score=0.0,  # Web search doesn't provide scores
                chunk_id=None,
                is_web_source=True,
                url=result.url,
            )
            sources.append(source)

        # Format answer with web source indicator
        formatted_answer = answer.strip() if answer else "Could not generate a response from web results."

        # Calculate confidence (lower for web sources)
        confidence = 0.5 if web_context.results else 0.0

        # Check for valid answer
        has_answer = bool(answer and answer.strip() and len(web_context.results) > 0)

        response = RAGResponse(
            query=query,
            answer=formatted_answer,
            sources=sources,
            confidence=confidence,
            disclaimer=WEB_SEARCH_DISCLAIMER,
            retrieval_time_ms=web_context.search_time_ms,
            generation_time_ms=generation_result.generation_time_ms,
            total_time_ms=total_time_ms,
            has_answer=has_answer,
            is_web_sourced=True,
        )

        logger.info(
            f"Web response built | Query: '{query[:50]}...' | "
            f"Sources: {len(sources)} | "
            f"Time: {total_time_ms:.0f}ms"
        )

        return response


# =============================================================================
# Convenience functions
# =============================================================================
_default_builder: Optional[ResponseBuilder] = None


def get_response_builder() -> ResponseBuilder:
    """Get the default response builder instance."""
    global _default_builder
    if _default_builder is None:
        _default_builder = ResponseBuilder()
    return _default_builder


def build_response(
    context: RetrievedContext,
    generation_result: GenerationResult,
) -> RAGResponse:
    """
    Quick function to build a response.

    Args:
        context: Retrieved context
        generation_result: LLM generation result

    Returns:
        RAGResponse object
    """
    builder = get_response_builder()
    return builder.build(context, generation_result)
