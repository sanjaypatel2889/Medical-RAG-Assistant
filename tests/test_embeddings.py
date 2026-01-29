"""
Embeddings Tests
================
Tests for embedding generation and vector store operations.

Run with: pytest tests/test_embeddings.py -v

Note: These tests require downloading the embedding model on first run,
which may take some time.
"""

import pytest
import tempfile
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
from app.core.exceptions import (
    EmbeddingGenerationError,
    IndexNotFoundError,
    SimilaritySearchError,
)


# =============================================================================
# Fixtures
# =============================================================================
@pytest.fixture(scope="module")
def embedding_model():
    """Get embedding model (shared across tests for efficiency)."""
    model = get_embedding_model()
    # Ensure model is loaded
    _ = model.dimension
    return model


@pytest.fixture
def sample_texts():
    """Sample texts for testing."""
    return [
        "Metformin is used to treat type 2 diabetes.",
        "The patient presents with chest pain and shortness of breath.",
        "Blood pressure was measured at 120/80 mmHg.",
        "Aspirin is commonly used as a blood thinner.",
        "The diagnosis is confirmed by laboratory tests.",
    ]


@pytest.fixture
def sample_embeddings(embedding_model, sample_texts):
    """Generate sample embeddings."""
    return embedding_model.embed_texts(sample_texts)


@pytest.fixture
def temp_vectorstore_path():
    """Create temporary directory for vector store."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# =============================================================================
# Embedding Model Tests
# =============================================================================
class TestEmbeddingModel:
    """Tests for EmbeddingModel class."""

    def test_model_singleton(self):
        """Test that EmbeddingModel uses singleton pattern."""
        model1 = EmbeddingModel()
        model2 = EmbeddingModel()
        assert model1 is model2

    def test_model_dimension(self, embedding_model):
        """Test that model returns correct dimension."""
        dimension = embedding_model.dimension
        assert dimension > 0
        # Default model should have 384 dimensions
        assert dimension == 384

    def test_embed_single_text(self, embedding_model):
        """Test embedding a single text."""
        text = "This is a test sentence about medical information."
        embedding = embedding_model.embed_text(text)

        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (embedding_model.dimension,)
        assert embedding.dtype == np.float32

    def test_embed_multiple_texts(self, embedding_model, sample_texts):
        """Test embedding multiple texts."""
        embeddings = embedding_model.embed_texts(sample_texts)

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (len(sample_texts), embedding_model.dimension)
        assert embeddings.dtype == np.float32

    def test_embed_empty_text_raises_error(self, embedding_model):
        """Test that embedding empty text raises an error."""
        with pytest.raises(EmbeddingGenerationError):
            embedding_model.embed_text("")

        with pytest.raises(EmbeddingGenerationError):
            embedding_model.embed_text("   ")

    def test_embed_empty_list(self, embedding_model):
        """Test embedding an empty list."""
        embeddings = embedding_model.embed_texts([])
        assert embeddings.shape == (0, embedding_model.dimension)

    def test_normalized_embeddings(self, embedding_model):
        """Test that embeddings are L2-normalized."""
        text = "Test normalization of embeddings"
        embedding = embedding_model.embed_text(text)

        # L2 norm should be approximately 1.0 for normalized vectors
        norm = np.linalg.norm(embedding)
        assert abs(norm - 1.0) < 0.01

    def test_similarity_calculation(self, embedding_model):
        """Test similarity calculation between embeddings."""
        text1 = "Diabetes treatment with insulin"
        text2 = "Insulin therapy for diabetic patients"
        text3 = "The weather is sunny today"

        emb1 = embedding_model.embed_text(text1)
        emb2 = embedding_model.embed_text(text2)
        emb3 = embedding_model.embed_text(text3)

        # Similar texts should have higher similarity
        sim_related = embedding_model.similarity(emb1, emb2)
        sim_unrelated = embedding_model.similarity(emb1, emb3)

        assert sim_related > sim_unrelated

    def test_embedding_validation(self, embedding_model):
        """Test embedding validation."""
        text = "Test embedding"
        embedding = embedding_model.embed_text(text)

        assert embedding_model.validate_embedding(embedding)
        assert not embedding_model.validate_embedding(None)
        assert not embedding_model.validate_embedding(np.array([1, 2, 3]))


class TestEmbeddingConvenienceFunctions:
    """Tests for convenience functions."""

    def test_embed_text_function(self, embedding_model):
        """Test embed_text convenience function."""
        embedding = embed_text("Test text")
        assert embedding.shape == (embedding_model.dimension,)

    def test_embed_texts_function(self, embedding_model):
        """Test embed_texts convenience function."""
        texts = ["Text one", "Text two"]
        embeddings = embed_texts(texts)
        assert embeddings.shape == (2, embedding_model.dimension)

    def test_get_embedding_dimension(self, embedding_model):
        """Test get_embedding_dimension function."""
        dimension = get_embedding_dimension()
        assert dimension == embedding_model.dimension


# =============================================================================
# Vector Store Tests
# =============================================================================
class TestFAISSVectorStore:
    """Tests for FAISSVectorStore class."""

    def test_create_empty_store(self):
        """Test creating an empty vector store."""
        store = FAISSVectorStore(dimension=384)

        assert store.is_empty
        assert store.total_vectors == 0
        assert store.dimension == 384

    def test_add_vectors(self, sample_embeddings, sample_texts):
        """Test adding vectors to the store."""
        store = FAISSVectorStore(dimension=sample_embeddings.shape[1])

        metadatas = [{"source": f"doc_{i}"} for i in range(len(sample_texts))]
        count = store.add_vectors(sample_embeddings, sample_texts, metadatas)

        assert count == len(sample_texts)
        assert store.total_vectors == len(sample_texts)
        assert not store.is_empty

    def test_add_single_vector(self, embedding_model):
        """Test adding a single vector."""
        store = FAISSVectorStore(dimension=embedding_model.dimension)

        embedding = embedding_model.embed_text("Test text")
        index = store.add_vector(embedding, "Test text", {"source": "test"})

        assert index == 0
        assert store.total_vectors == 1

    def test_search(self, sample_embeddings, sample_texts, embedding_model):
        """Test similarity search."""
        store = FAISSVectorStore(dimension=embedding_model.dimension)
        store.add_vectors(sample_embeddings, sample_texts)

        # Search with a related query
        query = "medication for diabetes"
        query_embedding = embedding_model.embed_text(query)

        results = store.search(query_embedding, k=3)

        assert len(results) <= 3
        assert all(isinstance(r, SearchResult) for r in results)
        assert all(r.score >= 0 for r in results)
        # Results should be sorted by score (descending)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_with_threshold(self, sample_embeddings, sample_texts, embedding_model):
        """Test search with similarity threshold."""
        store = FAISSVectorStore(dimension=embedding_model.dimension)
        store.add_vectors(sample_embeddings, sample_texts)

        query_embedding = embedding_model.embed_text("diabetes treatment")
        results = store.search(query_embedding, k=5, threshold=0.5)

        # All results should meet threshold
        assert all(r.score >= 0.5 for r in results)

    def test_search_empty_store_raises_error(self, embedding_model):
        """Test that searching empty store raises error."""
        store = FAISSVectorStore(dimension=embedding_model.dimension)
        query_embedding = embedding_model.embed_text("test")

        with pytest.raises(IndexNotFoundError):
            store.search(query_embedding)

    def test_save_and_load(
        self,
        sample_embeddings,
        sample_texts,
        temp_vectorstore_path,
        embedding_model,
    ):
        """Test saving and loading the index."""
        # Create and save
        store1 = FAISSVectorStore(dimension=embedding_model.dimension)
        metadatas = [{"source": f"doc_{i}"} for i in range(len(sample_texts))]
        store1.add_vectors(sample_embeddings, sample_texts, metadatas)
        store1.save(temp_vectorstore_path)

        # Load into new store
        store2 = FAISSVectorStore(dimension=embedding_model.dimension)
        store2.load(temp_vectorstore_path)

        # Verify
        assert store2.total_vectors == store1.total_vectors
        assert store2.dimension == store1.dimension

        # Search should work
        query_embedding = embedding_model.embed_text("test query")
        results = store2.search(query_embedding, k=2)
        assert len(results) > 0

    def test_load_nonexistent_raises_error(self, temp_vectorstore_path):
        """Test loading nonexistent index raises error."""
        store = FAISSVectorStore(dimension=384)

        with pytest.raises(IndexNotFoundError):
            store.load(temp_vectorstore_path / "nonexistent")

    def test_get_vector(self, sample_embeddings, sample_texts, embedding_model):
        """Test retrieving a vector by index."""
        store = FAISSVectorStore(dimension=embedding_model.dimension)
        metadatas = [{"idx": i} for i in range(len(sample_texts))]
        store.add_vectors(sample_embeddings, sample_texts, metadatas)

        embedding, text, metadata = store.get_vector(0)

        assert isinstance(embedding, np.ndarray)
        assert text == sample_texts[0]
        assert metadata["idx"] == 0

    def test_get_vector_out_of_bounds(self, sample_embeddings, sample_texts, embedding_model):
        """Test getting vector with invalid index."""
        store = FAISSVectorStore(dimension=embedding_model.dimension)
        store.add_vectors(sample_embeddings, sample_texts)

        with pytest.raises(IndexError):
            store.get_vector(100)

    def test_delete_all(self, sample_embeddings, sample_texts, embedding_model):
        """Test clearing the vector store."""
        store = FAISSVectorStore(dimension=embedding_model.dimension)
        store.add_vectors(sample_embeddings, sample_texts)

        assert store.total_vectors > 0

        store.delete_all()

        assert store.total_vectors == 0
        assert store.is_empty

    def test_get_stats(self, sample_embeddings, sample_texts, embedding_model):
        """Test getting store statistics."""
        store = FAISSVectorStore(dimension=embedding_model.dimension)
        store.add_vectors(sample_embeddings, sample_texts)

        stats = store.get_stats()

        assert isinstance(stats, VectorStoreStats)
        assert stats.total_vectors == len(sample_texts)
        assert stats.dimension == embedding_model.dimension
        assert stats.index_type == "IndexFlatIP"
        assert stats.memory_usage_mb > 0

    def test_exists(self, sample_embeddings, sample_texts, temp_vectorstore_path, embedding_model):
        """Test checking if index exists."""
        store = FAISSVectorStore(dimension=embedding_model.dimension)

        assert not store.exists(temp_vectorstore_path)

        store.add_vectors(sample_embeddings, sample_texts)
        store.save(temp_vectorstore_path)

        assert store.exists(temp_vectorstore_path)


class TestVectorStoreConvenienceFunctions:
    """Tests for vector store convenience functions."""

    def test_get_vector_store(self, embedding_model):
        """Test get_vector_store function."""
        store = get_vector_store(dimension=embedding_model.dimension, load_existing=False)
        assert isinstance(store, FAISSVectorStore)
        assert store.dimension == embedding_model.dimension

    def test_create_vector_store(
        self,
        sample_embeddings,
        sample_texts,
        temp_vectorstore_path,
    ):
        """Test create_vector_store function."""
        metadatas = [{"idx": i} for i in range(len(sample_texts))]

        store = create_vector_store(
            embeddings=sample_embeddings,
            texts=sample_texts,
            metadatas=metadatas,
            save_path=temp_vectorstore_path,
        )

        assert store.total_vectors == len(sample_texts)
        assert store.exists(temp_vectorstore_path)


# =============================================================================
# Integration Tests
# =============================================================================
class TestEmbeddingVectorStoreIntegration:
    """Integration tests for embedding model and vector store."""

    def test_end_to_end_search(self, embedding_model, sample_texts):
        """Test complete flow: embed -> store -> search."""
        # Generate embeddings
        embeddings = embedding_model.embed_texts(sample_texts)

        # Create store
        store = FAISSVectorStore(dimension=embedding_model.dimension)
        metadatas = [{"text_idx": i} for i in range(len(sample_texts))]
        store.add_vectors(embeddings, sample_texts, metadatas)

        # Search
        query = "diabetes medication treatment"
        query_embedding = embedding_model.embed_query(query)
        results = store.search(query_embedding, k=2)

        # Verify results
        assert len(results) == 2
        assert results[0].score >= results[1].score
        assert "text_idx" in results[0].metadata

    def test_search_relevance(self, embedding_model):
        """Test that search returns relevant results."""
        texts = [
            "Insulin is used to treat diabetes mellitus.",
            "Acetaminophen is used for pain relief.",
            "Blood glucose monitoring is essential for diabetic patients.",
            "Ibuprofen is a non-steroidal anti-inflammatory drug.",
            "Diabetes management includes diet and exercise.",
        ]

        embeddings = embedding_model.embed_texts(texts)

        store = FAISSVectorStore(dimension=embedding_model.dimension)
        store.add_vectors(embeddings, texts)

        # Query about diabetes should return diabetes-related texts
        query = "How to treat diabetes?"
        query_embedding = embedding_model.embed_query(query)
        results = store.search(query_embedding, k=3)

        # Top results should contain diabetes-related texts
        top_texts = [r.content for r in results]
        assert any("diabetes" in t.lower() for t in top_texts)


# =============================================================================
# Run tests
# =============================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
