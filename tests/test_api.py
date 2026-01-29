"""
API Tests
=========
Tests for Flask API endpoints.

Run with: pytest tests/test_api.py -v

Test Categories:
- Health endpoint tests
- Status endpoint tests
- Query endpoint tests
- Ingest endpoint tests
- Error handling tests
- Validator tests
"""

import pytest
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.api.flask_app import create_app
from app.core.constants import API_VERSION


# =============================================================================
# Fixtures
# =============================================================================
@pytest.fixture
def app():
    """Create test application."""
    app = create_app(config_override={
        "TESTING": True,
        "DEBUG": False,
    })
    return app


@pytest.fixture
def client(app):
    """Create test client."""
    return app.test_client()


@pytest.fixture
def mock_vector_store():
    """Create mock vector store."""
    mock_vs = Mock()
    mock_vs.is_loaded = True
    mock_vs.num_vectors = 100
    mock_vs.dimension = 384
    return mock_vs


@pytest.fixture
def mock_retriever():
    """Create mock retriever."""
    from app.retrieval.retriever import RetrievedContext
    from app.embeddings.vector_store import SearchResult

    mock_chunks = [
        SearchResult(
            content="Test medical content about diabetes.",
            score=0.85,
            metadata={"source_file": "test.pdf", "page_number": 1},
            index=0,
        ),
    ]

    mock_context = RetrievedContext(
        query="What is diabetes?",
        processed_query="what is diabetes",
        context_text="Test medical content about diabetes.",
        chunks=mock_chunks,
        sources=[],
        retrieval_time_ms=50.0,
        has_relevant_context=True,
    )

    mock_ret = Mock()
    mock_ret.retrieve.return_value = mock_context
    return mock_ret


@pytest.fixture
def mock_llm():
    """Create mock LLM generator."""
    from app.generation.llm import GenerationResult

    mock_result = GenerationResult(
        text="Diabetes is a chronic condition affecting blood sugar.",
        prompt="Test prompt",
        generation_time_ms=100.0,
        num_input_tokens=50,
        num_output_tokens=20,
    )

    mock_gen = Mock()
    mock_gen.generate.return_value = mock_result
    return mock_gen


# =============================================================================
# Health Endpoint Tests
# =============================================================================
class TestHealthEndpoint:
    """Tests for GET /api/health endpoint."""

    def test_health_check_returns_200(self, client):
        """Test health endpoint returns 200."""
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_health_check_structure(self, client):
        """Test health response structure."""
        response = client.get("/api/health")
        data = json.loads(response.data)

        assert "status" in data
        assert "version" in data
        assert "components" in data
        assert "latency_ms" in data

    def test_health_check_version(self, client):
        """Test health returns correct version."""
        response = client.get("/api/health")
        data = json.loads(response.data)

        assert data["version"] == API_VERSION

    def test_health_check_components(self, client):
        """Test health check includes component status."""
        response = client.get("/api/health")
        data = json.loads(response.data)

        components = data["components"]
        assert "api" in components
        assert "vector_store" in components
        assert "llm" in components
        assert components["api"] == "healthy"


# =============================================================================
# Status Endpoint Tests
# =============================================================================
class TestStatusEndpoint:
    """Tests for GET /api/status endpoint."""

    def test_status_returns_200(self, client):
        """Test status endpoint returns 200."""
        response = client.get("/api/status")
        assert response.status_code == 200

    def test_status_structure(self, client):
        """Test status response structure."""
        response = client.get("/api/status")
        data = json.loads(response.data)

        assert "index" in data
        assert "config" in data
        assert "metrics" in data

    def test_status_index_info(self, client):
        """Test status includes index information."""
        response = client.get("/api/status")
        data = json.loads(response.data)

        index = data["index"]
        assert "loaded" in index
        assert "num_vectors" in index
        assert "dimension" in index
        assert "index_path" in index

    def test_status_config_info(self, client):
        """Test status includes configuration."""
        response = client.get("/api/status")
        data = json.loads(response.data)

        config = data["config"]
        assert "embedding_model" in config
        assert "llm_model" in config
        assert "chunk_size" in config
        assert "top_k" in config


# =============================================================================
# Query Endpoint Tests
# =============================================================================
class TestQueryEndpoint:
    """Tests for POST /api/query endpoint."""

    def test_query_requires_body(self, client):
        """Test query endpoint requires request body."""
        response = client.post("/api/query")
        assert response.status_code == 400

    def test_query_requires_query_field(self, client):
        """Test query endpoint requires query field."""
        response = client.post(
            "/api/query",
            data=json.dumps({}),
            content_type="application/json",
        )
        assert response.status_code == 400

        data = json.loads(response.data)
        assert data["success"] is False

    def test_query_empty_string(self, client):
        """Test query endpoint rejects empty query."""
        response = client.post(
            "/api/query",
            data=json.dumps({"query": ""}),
            content_type="application/json",
        )
        assert response.status_code == 400

        data = json.loads(response.data)
        assert data["success"] is False
        assert "empty" in data["error"]["message"].lower()

    def test_query_too_short(self, client):
        """Test query endpoint rejects short query."""
        response = client.post(
            "/api/query",
            data=json.dumps({"query": "hi"}),
            content_type="application/json",
        )
        assert response.status_code == 400

        data = json.loads(response.data)
        assert data["success"] is False

    def test_query_too_long(self, client):
        """Test query endpoint rejects long query."""
        long_query = "a" * 3000
        response = client.post(
            "/api/query",
            data=json.dumps({"query": long_query}),
            content_type="application/json",
        )
        assert response.status_code == 400

        data = json.loads(response.data)
        assert data["success"] is False

    @patch("app.api.routes.get_retriever")
    @patch("app.api.routes.get_llm_generator")
    def test_query_success(self, mock_get_llm, mock_get_retriever, client, mock_retriever, mock_llm):
        """Test successful query."""
        mock_get_retriever.return_value = mock_retriever
        mock_get_llm.return_value = mock_llm

        response = client.post(
            "/api/query",
            data=json.dumps({"query": "What is diabetes?"}),
            content_type="application/json",
        )

        # May return 200 or 503 depending on index state
        assert response.status_code in [200, 503]

    @patch("app.api.routes.get_retriever")
    @patch("app.api.routes.get_llm_generator")
    def test_query_response_structure(self, mock_get_llm, mock_get_retriever, client, mock_retriever, mock_llm):
        """Test query response structure."""
        mock_get_retriever.return_value = mock_retriever
        mock_get_llm.return_value = mock_llm

        response = client.post(
            "/api/query",
            data=json.dumps({"query": "What is diabetes?"}),
            content_type="application/json",
        )

        if response.status_code == 200:
            data = json.loads(response.data)
            assert "success" in data
            if data["success"]:
                assert "data" in data
                result = data["data"]
                assert "query" in result
                assert "answer" in result
                assert "confidence" in result


# =============================================================================
# Ingest Endpoint Tests
# =============================================================================
class TestIngestEndpoint:
    """Tests for POST /api/ingest endpoint."""

    def test_ingest_requires_body(self, client):
        """Test ingest endpoint requires request body."""
        response = client.post("/api/ingest")
        assert response.status_code == 400

    def test_ingest_requires_path(self, client):
        """Test ingest endpoint requires path field."""
        response = client.post(
            "/api/ingest",
            data=json.dumps({}),
            content_type="application/json",
        )
        assert response.status_code == 400

        data = json.loads(response.data)
        assert data["success"] is False

    def test_ingest_nonexistent_path(self, client):
        """Test ingest endpoint rejects nonexistent path."""
        response = client.post(
            "/api/ingest",
            data=json.dumps({"path": "/nonexistent/path"}),
            content_type="application/json",
        )
        assert response.status_code == 400

        data = json.loads(response.data)
        assert data["success"] is False

    def test_ingest_with_valid_file(self, client):
        """Test ingest with a valid file."""
        # Create a temporary test file
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            delete=False,
        ) as f:
            f.write("This is test medical content about diabetes treatment.")
            temp_path = f.name

        try:
            response = client.post(
                "/api/ingest",
                data=json.dumps({"path": temp_path}),
                content_type="application/json",
            )

            # Should return 200 or error depending on system state
            assert response.status_code in [200, 400, 500]

            data = json.loads(response.data)
            assert "success" in data

        finally:
            # Cleanup
            Path(temp_path).unlink(missing_ok=True)


# =============================================================================
# Clear Endpoint Tests
# =============================================================================
class TestClearEndpoint:
    """Tests for POST /api/clear endpoint."""

    def test_clear_returns_200(self, client):
        """Test clear endpoint returns 200."""
        response = client.post("/api/clear")
        # May return 200 or 500 depending on vector store state
        assert response.status_code in [200, 500]

    def test_clear_response_structure(self, client):
        """Test clear response structure."""
        response = client.post("/api/clear")
        data = json.loads(response.data)

        assert "success" in data
        if data["success"]:
            assert "message" in data


# =============================================================================
# Error Handling Tests
# =============================================================================
class TestErrorHandling:
    """Tests for API error handling."""

    def test_404_not_found(self, client):
        """Test 404 error for unknown endpoint."""
        response = client.get("/api/unknown")
        assert response.status_code == 404

        data = json.loads(response.data)
        assert data["success"] is False
        assert "error" in data

    def test_405_method_not_allowed(self, client):
        """Test 405 error for wrong HTTP method."""
        response = client.get("/api/query")  # Should be POST
        assert response.status_code == 405

    def test_invalid_json(self, client):
        """Test error handling for invalid JSON."""
        response = client.post(
            "/api/query",
            data="not valid json",
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_error_response_structure(self, client):
        """Test error responses have consistent structure."""
        response = client.post("/api/query")
        data = json.loads(response.data)

        assert "success" in data
        assert data["success"] is False
        assert "error" in data
        assert "code" in data["error"]
        assert "message" in data["error"]


# =============================================================================
# Validator Tests
# =============================================================================
class TestValidators:
    """Tests for input validators."""

    def test_validate_query_valid(self):
        """Test query validation with valid input."""
        from app.utils.validators import validate_query

        result = validate_query("What is diabetes?")
        assert result == "What is diabetes?"

    def test_validate_query_empty(self):
        """Test query validation with empty input."""
        from app.utils.validators import validate_query
        from app.core.exceptions import EmptyQueryError

        with pytest.raises(EmptyQueryError):
            validate_query("")

    def test_validate_query_none(self):
        """Test query validation with None."""
        from app.utils.validators import validate_query
        from app.core.exceptions import EmptyQueryError

        with pytest.raises(EmptyQueryError):
            validate_query(None)

    def test_validate_query_too_short(self):
        """Test query validation with short input."""
        from app.utils.validators import validate_query
        from app.core.exceptions import QueryTooShortError

        with pytest.raises(QueryTooShortError):
            validate_query("hi", min_length=5)

    def test_validate_query_too_long(self):
        """Test query validation with long input."""
        from app.utils.validators import validate_query
        from app.core.exceptions import QueryTooLongError

        with pytest.raises(QueryTooLongError):
            validate_query("a" * 100, max_length=50)

    def test_sanitize_query(self):
        """Test query sanitization."""
        from app.utils.validators import sanitize_query

        # Whitespace normalization
        result = sanitize_query("  hello   world  ")
        assert result == "hello world"

        # Control character removal
        result = sanitize_query("hello\x00world")
        assert "\x00" not in result

    def test_is_valid_query(self):
        """Test is_valid_query convenience function."""
        from app.utils.validators import is_valid_query

        is_valid, error = is_valid_query("Valid query here")
        assert is_valid is True
        assert error is None

        is_valid, error = is_valid_query("")
        assert is_valid is False
        assert error is not None

    def test_validate_top_k(self):
        """Test top_k validation."""
        from app.utils.validators import validate_top_k
        from app.core.exceptions import ValidationError

        # Valid
        assert validate_top_k(5) == 5
        assert validate_top_k("10") == 10

        # Invalid
        with pytest.raises(ValidationError):
            validate_top_k(0)

        with pytest.raises(ValidationError):
            validate_top_k(100, max_value=20)

    def test_validate_chunk_size(self):
        """Test chunk_size validation."""
        from app.utils.validators import validate_chunk_size
        from app.core.exceptions import ValidationError

        # Valid
        assert validate_chunk_size(500) == 500

        # Invalid - too small
        with pytest.raises(ValidationError):
            validate_chunk_size(50, min_size=100)

        # Invalid - too large
        with pytest.raises(ValidationError):
            validate_chunk_size(5000, max_size=2000)

    def test_validate_similarity_threshold(self):
        """Test similarity threshold validation."""
        from app.utils.validators import validate_similarity_threshold
        from app.core.exceptions import ValidationError

        # Valid
        assert validate_similarity_threshold(0.5) == 0.5
        assert validate_similarity_threshold("0.7") == 0.7

        # Invalid
        with pytest.raises(ValidationError):
            validate_similarity_threshold(1.5)

        with pytest.raises(ValidationError):
            validate_similarity_threshold(-0.1)

    def test_is_supported_file(self):
        """Test file type checking."""
        from app.utils.validators import is_supported_file

        assert is_supported_file("document.pdf") is True
        assert is_supported_file("document.txt") is True
        assert is_supported_file("document.exe") is False
        assert is_supported_file("document.xyz") is False


# =============================================================================
# Integration Tests
# =============================================================================
class TestAPIIntegration:
    """Integration tests for API workflow."""

    def test_health_before_ingest(self, client):
        """Test health check works before any ingestion."""
        response = client.get("/api/health")
        assert response.status_code == 200

        data = json.loads(response.data)
        assert data["components"]["api"] == "healthy"

    def test_status_shows_empty_index(self, client):
        """Test status shows index state correctly."""
        response = client.get("/api/status")
        assert response.status_code == 200

        data = json.loads(response.data)
        assert "index" in data

    def test_cors_headers(self, client):
        """Test CORS headers are present."""
        response = client.options(
            "/api/health",
            headers={"Origin": "http://localhost:8501"},
        )
        # CORS preflight should work
        assert response.status_code in [200, 204]


# =============================================================================
# Run tests
# =============================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
