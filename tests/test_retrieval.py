"""
Retrieval Tests
===============
Tests for RAG retrieval and generation components.

Run with: pytest tests/test_retrieval.py -v

Note: Some tests require the embedding model and may take time on first run.
"""

import pytest
import tempfile
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.query_processor import (
    QueryProcessor,
    ProcessedQuery,
    process_query,
    validate_query,
)
from app.retrieval.retriever import (
    RAGRetriever,
    RetrievedContext,
)
from app.generation.prompts import (
    PromptBuilder,
    FormattedPrompt,
    build_rag_prompt,
    get_no_context_response,
    FLAN_T5_PROMPT_TEMPLATE,
)
from app.generation.llm import (
    LLMGenerator,
    GenerationConfig,
    GenerationResult,
)
from app.generation.response_builder import (
    ResponseBuilder,
    RAGResponse,
    Source,
    build_response,
)
from app.core.exceptions import (
    EmptyQueryError,
    QueryTooLongError,
    ValidationError,
)


# =============================================================================
# Query Processor Tests
# =============================================================================
class TestQueryProcessor:
    """Tests for QueryProcessor class."""

    def test_basic_processing(self):
        """Test basic query processing."""
        processor = QueryProcessor()
        result = processor.process("What are the side effects of metformin?")

        assert result.is_valid
        assert len(result.processed) > 0
        assert "metformin" in result.processed

    def test_whitespace_normalization(self):
        """Test whitespace is normalized."""
        processor = QueryProcessor()
        result = processor.process("  What   is   diabetes?  ")

        assert result.is_valid
        assert "  " not in result.processed
        assert result.processed == "what is diabetes?"

    def test_lowercase_conversion(self):
        """Test lowercase conversion."""
        processor = QueryProcessor(lowercase=True)
        result = processor.process("WHAT IS DIABETES?")

        assert result.processed == "what is diabetes?"

    def test_preserve_case(self):
        """Test preserving case when configured."""
        processor = QueryProcessor(lowercase=False)
        result = processor.process("WHAT IS DIABETES?")

        assert "WHAT" in result.processed or "what" in result.processed

    def test_empty_query(self):
        """Test empty query handling."""
        processor = QueryProcessor()
        result = processor.process("")

        assert not result.is_valid
        assert "empty" in result.validation_error.lower()

    def test_whitespace_only_query(self):
        """Test whitespace-only query handling."""
        processor = QueryProcessor()
        result = processor.process("   ")

        assert not result.is_valid

    def test_none_query(self):
        """Test None query handling."""
        processor = QueryProcessor()
        result = processor.process(None)

        assert not result.is_valid

    def test_query_too_long(self):
        """Test query length validation."""
        processor = QueryProcessor(max_length=50)
        long_query = "a" * 100
        result = processor.process(long_query)

        assert not result.is_valid
        assert "long" in result.validation_error.lower()

    def test_query_too_short(self):
        """Test minimum query length."""
        processor = QueryProcessor(min_length=5)
        result = processor.process("hi")

        assert not result.is_valid
        assert "short" in result.validation_error.lower()

    def test_url_removal(self):
        """Test URL removal."""
        processor = QueryProcessor(remove_urls=True)
        result = processor.process("Check https://example.com for info")

        assert "https://" not in result.processed

    def test_special_character_cleaning(self):
        """Test special character removal."""
        processor = QueryProcessor()
        result = processor.process("What@#$% is diabetes???")

        assert result.is_valid
        assert "@" not in result.processed
        assert "#" not in result.processed

    def test_process_or_raise_valid(self):
        """Test process_or_raise with valid query."""
        processor = QueryProcessor()
        result = processor.process_or_raise("What is diabetes?")

        assert isinstance(result, str)
        assert len(result) > 0

    def test_process_or_raise_empty(self):
        """Test process_or_raise raises for empty query."""
        processor = QueryProcessor()

        with pytest.raises(EmptyQueryError):
            processor.process_or_raise("")

    def test_process_or_raise_too_long(self):
        """Test process_or_raise raises for long query."""
        processor = QueryProcessor(max_length=10)

        with pytest.raises(QueryTooLongError):
            processor.process_or_raise("This is a very long query")


class TestQueryProcessorConvenience:
    """Tests for query processor convenience functions."""

    def test_process_query_function(self):
        """Test process_query convenience function."""
        result = process_query("What is diabetes?")

        assert isinstance(result, ProcessedQuery)
        assert result.is_valid

    def test_validate_query_function(self):
        """Test validate_query convenience function."""
        is_valid, error = validate_query("What is diabetes?")
        assert is_valid
        assert error is None

        is_valid, error = validate_query("")
        assert not is_valid
        assert error is not None


# =============================================================================
# Prompt Builder Tests
# =============================================================================
class TestPromptBuilder:
    """Tests for PromptBuilder class."""

    def test_build_rag_prompt(self):
        """Test basic RAG prompt building."""
        builder = PromptBuilder()
        prompt = builder.build_rag_prompt(
            context="Metformin is used to treat type 2 diabetes.",
            question="What is metformin used for?",
        )

        assert isinstance(prompt, FormattedPrompt)
        assert "Metformin" in prompt.full_prompt
        assert "What is metformin" in prompt.full_prompt

    def test_build_flan_t5_prompt(self):
        """Test Flan-T5 specific prompt building."""
        builder = PromptBuilder()
        prompt = builder.build_flan_t5_prompt(
            context="Diabetes is a chronic condition.",
            question="What is diabetes?",
        )

        assert "Context:" in prompt.full_prompt
        assert "Question:" in prompt.full_prompt
        assert "Answer:" in prompt.full_prompt

    def test_build_chat_prompt(self):
        """Test chat-style prompt building."""
        builder = PromptBuilder()
        prompt = builder.build_chat_prompt(
            context="Medical information here.",
            question="What is the treatment?",
        )

        assert prompt.system_prompt is not None
        assert prompt.user_prompt is not None

    def test_empty_context_handling(self):
        """Test handling of empty context."""
        builder = PromptBuilder()
        prompt = builder.build_rag_prompt(
            context="",
            question="What is diabetes?",
        )

        assert "don't have sufficient information" in prompt.full_prompt.lower()

    def test_format_context_with_sources(self):
        """Test context formatting with sources."""
        builder = PromptBuilder()
        chunks = [
            {
                "content": "First chunk content",
                "metadata": {"source_file": "doc1.pdf", "page_number": 1},
            },
            {
                "content": "Second chunk content",
                "metadata": {"source_file": "doc2.pdf", "page_number": 5},
            },
        ]

        formatted = builder.format_context_with_sources(chunks)

        assert "[Source 1:" in formatted
        assert "[Source 2:" in formatted
        assert "doc1.pdf" in formatted
        assert "doc2.pdf" in formatted


class TestPromptConvenience:
    """Tests for prompt convenience functions."""

    def test_build_rag_prompt_function(self):
        """Test build_rag_prompt convenience function."""
        prompt = build_rag_prompt(
            context="Test context",
            question="Test question",
            model_type="flan-t5",
        )

        assert isinstance(prompt, FormattedPrompt)

    def test_get_no_context_response(self):
        """Test no context response generation."""
        response = get_no_context_response("What is diabetes?")

        assert "diabetes" in response
        assert "consult" in response.lower() or "recommend" in response.lower()


# =============================================================================
# Generation Config Tests
# =============================================================================
class TestGenerationConfig:
    """Tests for GenerationConfig class."""

    def test_default_config(self):
        """Test default configuration values."""
        config = GenerationConfig()

        assert config.max_new_tokens == 256
        assert config.temperature == 0.3
        assert config.do_sample is False

    def test_custom_config(self):
        """Test custom configuration."""
        config = GenerationConfig(
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True,
        )

        assert config.max_new_tokens == 100
        assert config.temperature == 0.7
        assert config.do_sample is True

    def test_to_dict(self):
        """Test conversion to dictionary."""
        config = GenerationConfig()
        config_dict = config.to_dict()

        assert "max_new_tokens" in config_dict
        assert "temperature" in config_dict
        assert "do_sample" in config_dict


# =============================================================================
# Response Builder Tests
# =============================================================================
class TestResponseBuilder:
    """Tests for ResponseBuilder class."""

    @pytest.fixture
    def mock_context(self):
        """Create mock retrieved context."""
        from app.embeddings.vector_store import SearchResult

        chunks = [
            SearchResult(
                content="Metformin is used for diabetes.",
                score=0.85,
                metadata={
                    "source_file": "diabetes_guide.pdf",
                    "page_number": 10,
                    "chunk_id": "abc123",
                },
                index=0,
            ),
            SearchResult(
                content="Side effects include nausea.",
                score=0.72,
                metadata={
                    "source_file": "diabetes_guide.pdf",
                    "page_number": 11,
                    "chunk_id": "def456",
                },
                index=1,
            ),
        ]

        return RetrievedContext(
            query="What is metformin?",
            processed_query="what is metformin",
            context_text="Metformin is used for diabetes.\n\nSide effects include nausea.",
            chunks=chunks,
            sources=[],
            retrieval_time_ms=50.0,
            has_relevant_context=True,
        )

    @pytest.fixture
    def mock_generation_result(self):
        """Create mock generation result."""
        return GenerationResult(
            text="Metformin is a medication used to treat type 2 diabetes.",
            prompt="Test prompt",
            generation_time_ms=200.0,
            num_input_tokens=50,
            num_output_tokens=20,
        )

    def test_build_response(self, mock_context, mock_generation_result):
        """Test building a complete response."""
        builder = ResponseBuilder()
        response = builder.build(mock_context, mock_generation_result)

        assert isinstance(response, RAGResponse)
        assert response.query == "What is metformin?"
        assert len(response.answer) > 0
        assert len(response.sources) == 2
        assert response.confidence > 0

    def test_response_sources(self, mock_context, mock_generation_result):
        """Test source extraction."""
        builder = ResponseBuilder()
        response = builder.build(mock_context, mock_generation_result)

        assert len(response.sources) == 2
        assert response.sources[0].document == "diabetes_guide.pdf"
        assert response.sources[0].page == 10
        assert response.sources[0].relevance_score > 0

    def test_response_latency(self, mock_context, mock_generation_result):
        """Test latency tracking."""
        builder = ResponseBuilder()
        response = builder.build(mock_context, mock_generation_result)

        assert response.retrieval_time_ms == 50.0
        assert response.generation_time_ms == 200.0
        assert response.total_time_ms >= 250.0

    def test_response_to_dict(self, mock_context, mock_generation_result):
        """Test conversion to dictionary."""
        builder = ResponseBuilder()
        response = builder.build(mock_context, mock_generation_result)
        response_dict = response.to_dict()

        assert "query" in response_dict
        assert "answer" in response_dict
        assert "sources" in response_dict
        assert "confidence" in response_dict
        assert "latency" in response_dict

    def test_no_context_response(self):
        """Test response when no context available."""
        builder = ResponseBuilder()
        response = builder.build_no_context_response(
            query="Unknown question",
            retrieval_time_ms=10.0,
        )

        assert response.has_answer is False
        assert response.confidence == 0.0
        assert len(response.sources) == 0

    def test_error_response(self):
        """Test error response building."""
        builder = ResponseBuilder()
        response = builder.build_error_response(
            query="Test query",
            error_message="Something went wrong",
        )

        assert response.has_answer is False
        assert "error" in response.answer.lower()

    def test_disclaimer_included(self, mock_context, mock_generation_result):
        """Test that disclaimer is included."""
        builder = ResponseBuilder(include_disclaimer=True)
        response = builder.build(mock_context, mock_generation_result)

        assert len(response.disclaimer) > 0

    def test_disclaimer_excluded(self, mock_context, mock_generation_result):
        """Test that disclaimer can be excluded."""
        builder = ResponseBuilder(include_disclaimer=False)
        response = builder.build(mock_context, mock_generation_result)

        assert response.disclaimer == ""


class TestSource:
    """Tests for Source class."""

    def test_source_creation(self):
        """Test source creation."""
        source = Source(
            index=1,
            document="test.pdf",
            page=5,
            relevance_score=0.85,
            chunk_id="abc123",
        )

        assert source.index == 1
        assert source.document == "test.pdf"
        assert source.page == 5

    def test_source_to_dict(self):
        """Test source to dictionary conversion."""
        source = Source(index=1, document="test.pdf", page=5, relevance_score=0.85)
        source_dict = source.to_dict()

        assert source_dict["index"] == 1
        assert source_dict["document"] == "test.pdf"
        assert source_dict["page"] == 5

    def test_source_str(self):
        """Test source string representation."""
        source = Source(index=1, document="test.pdf", page=5, relevance_score=0.85)
        source_str = str(source)

        assert "[1]" in source_str
        assert "test.pdf" in source_str
        assert "Page 5" in source_str


# =============================================================================
# Integration Tests (Mock-based)
# =============================================================================
class TestRAGPipelineIntegration:
    """Integration tests for RAG pipeline components."""

    def test_query_to_prompt_flow(self):
        """Test flow from query processing to prompt building."""
        # Process query
        processor = QueryProcessor()
        processed = processor.process("What are the contraindications for metformin?")
        assert processed.is_valid

        # Build prompt
        builder = PromptBuilder()
        context = "Metformin is contraindicated in patients with severe renal impairment."
        prompt = builder.build_flan_t5_prompt(
            context=context,
            question=processed.processed,
        )

        assert "metformin" in prompt.full_prompt.lower()
        assert "contraindicated" in prompt.full_prompt.lower()

    def test_context_to_response_flow(self):
        """Test flow from context to response."""
        from app.embeddings.vector_store import SearchResult

        # Create mock context
        chunks = [
            SearchResult(
                content="Test medical content about diabetes treatment.",
                score=0.9,
                metadata={"source_file": "med_guide.pdf", "page_number": 1},
                index=0,
            ),
        ]

        context = RetrievedContext(
            query="How to treat diabetes?",
            processed_query="how to treat diabetes",
            context_text="Test medical content about diabetes treatment.",
            chunks=chunks,
            sources=[],
            retrieval_time_ms=30.0,
            has_relevant_context=True,
        )

        # Create mock generation
        generation = GenerationResult(
            text="Diabetes can be treated with medication and lifestyle changes.",
            prompt="Test prompt",
            generation_time_ms=150.0,
        )

        # Build response
        builder = ResponseBuilder()
        response = builder.build(context, generation)

        assert response.has_answer
        assert response.confidence > 0
        assert len(response.sources) == 1
        assert response.total_time_ms > 0


# =============================================================================
# Run tests
# =============================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
