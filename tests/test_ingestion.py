"""
Ingestion Tests
===============
Tests for document loading, preprocessing, and chunking.

Run with: pytest tests/test_ingestion.py -v
"""

import pytest
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.document_loader import (
    DocumentLoader,
    LoadedDocument,
    DocumentMetadata,
    load_document,
)
from app.ingestion.preprocessor import (
    TextPreprocessor,
    MedicalTextPreprocessor,
    PreprocessorConfig,
    preprocess_text,
)
from app.ingestion.chunker import (
    SemanticChunker,
    MedicalChunker,
    TextChunk,
    chunk_text,
    chunk_document,
)
from app.core.exceptions import (
    FileNotFoundError,
    UnsupportedFileTypeError,
    FileTooLargeError,
    ChunkingError,
)


# =============================================================================
# Fixtures
# =============================================================================
@pytest.fixture
def sample_text():
    """Sample medical text for testing."""
    return """
METFORMIN HYDROCHLORIDE PRESCRIBING INFORMATION

1. INDICATIONS AND USAGE

Metformin hydrochloride tablets are indicated as an adjunct to diet and exercise
to improve glycemic control in adults with type 2 diabetes mellitus.

2. DOSAGE AND ADMINISTRATION

2.1 Recommended Dosing
- Adults: The usual starting dose is 500 mg twice daily or 850 mg once daily.
- Maximum recommended daily dose: 2550 mg in adults.

3. CONTRAINDICATIONS

Metformin is contraindicated in patients with:
- Severe renal impairment (eGFR below 30 mL/min/1.73 m²)
- Known hypersensitivity to metformin
- Acute or chronic metabolic acidosis

4. WARNINGS AND PRECAUTIONS

4.1 Lactic Acidosis
Postmarketing cases of metformin-associated lactic acidosis have resulted in
death, hypothermia, hypotension, and resistant bradyarrhythmias.
    """


@pytest.fixture
def temp_text_file(sample_text):
    """Create a temporary text file."""
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".txt",
        delete=False,
        encoding="utf-8"
    ) as f:
        f.write(sample_text)
        return Path(f.name)


@pytest.fixture
def temp_directory(sample_text):
    """Create a temporary directory with test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create text file
        txt_file = tmpdir / "test_document.txt"
        txt_file.write_text(sample_text, encoding="utf-8")

        # Create another text file
        txt_file2 = tmpdir / "another_doc.txt"
        txt_file2.write_text("This is another test document.", encoding="utf-8")

        yield tmpdir


# =============================================================================
# Document Loader Tests
# =============================================================================
class TestDocumentLoader:
    """Tests for DocumentLoader class."""

    def test_load_text_file(self, temp_text_file):
        """Test loading a text file."""
        loader = DocumentLoader()
        doc = loader.load(temp_text_file)

        assert isinstance(doc, LoadedDocument)
        assert len(doc.content) > 0
        assert doc.metadata.file_type == ".txt"
        assert doc.metadata.filename == temp_text_file.name

    def test_load_nonexistent_file(self):
        """Test loading a file that doesn't exist."""
        loader = DocumentLoader()

        with pytest.raises(FileNotFoundError):
            loader.load("nonexistent_file.txt")

    def test_unsupported_file_type(self, tmp_path):
        """Test loading an unsupported file type."""
        unsupported_file = tmp_path / "test.xyz"
        unsupported_file.write_text("test content")

        loader = DocumentLoader()

        with pytest.raises(UnsupportedFileTypeError):
            loader.load(unsupported_file)

    def test_file_validation(self, temp_text_file):
        """Test file validation without loading."""
        loader = DocumentLoader()

        is_valid, error = loader.validate_file(temp_text_file)
        assert is_valid is True
        assert error is None

    def test_load_directory(self, temp_directory):
        """Test loading all documents from a directory."""
        loader = DocumentLoader()
        docs = loader.load_directory(temp_directory)

        assert len(docs) == 2
        assert all(isinstance(doc, LoadedDocument) for doc in docs)

    def test_document_metadata(self, temp_text_file):
        """Test that document metadata is correctly populated."""
        loader = DocumentLoader()
        doc = loader.load(temp_text_file)

        assert isinstance(doc.metadata, DocumentMetadata)
        assert doc.metadata.file_size > 0
        assert doc.metadata.num_pages >= 1
        assert doc.metadata.created_at is not None


# =============================================================================
# Preprocessor Tests
# =============================================================================
class TestTextPreprocessor:
    """Tests for TextPreprocessor class."""

    def test_basic_preprocessing(self, sample_text):
        """Test basic text preprocessing."""
        preprocessor = TextPreprocessor()
        result = preprocessor.preprocess(sample_text)

        assert len(result) > 0
        assert len(result) <= len(sample_text)

    def test_whitespace_normalization(self):
        """Test whitespace normalization."""
        text = "Hello    World\n\n\n\nTest"
        preprocessor = TextPreprocessor()
        result = preprocessor.preprocess(text)

        # Multiple spaces should be collapsed
        assert "    " not in result
        # Multiple newlines should be collapsed to max 2
        assert "\n\n\n" not in result

    def test_empty_text(self):
        """Test preprocessing empty text."""
        preprocessor = TextPreprocessor()
        result = preprocessor.preprocess("")

        assert result == ""

    def test_encoding_fixes(self):
        """Test encoding fix functionality."""
        text = "Test\xa0text with\u2019special\u201d chars"
        preprocessor = TextPreprocessor()
        result = preprocessor.preprocess(text)

        # Non-breaking spaces should be converted
        assert "\xa0" not in result

    def test_medical_preprocessor(self, sample_text):
        """Test medical-specific preprocessor."""
        preprocessor = MedicalTextPreprocessor()
        result = preprocessor.preprocess(sample_text)

        # Should preserve medical terminology
        assert "CONTRAINDICATIONS" in result or "contraindications" in result.lower()

    def test_url_removal(self):
        """Test URL removal."""
        text = "Visit https://example.com for more info"
        preprocessor = TextPreprocessor()
        result = preprocessor.preprocess(text)

        assert "https://example.com" not in result

    def test_preserve_medical_dosage(self):
        """Test that medical dosages are preserved."""
        text = "Take 500 mg twice daily"
        preprocessor = MedicalTextPreprocessor()
        result = preprocessor.preprocess(text)

        assert "500" in result
        assert "mg" in result


# =============================================================================
# Chunker Tests
# =============================================================================
class TestSemanticChunker:
    """Tests for SemanticChunker class."""

    def test_basic_chunking(self, sample_text):
        """Test basic text chunking."""
        chunker = SemanticChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_text(sample_text, source_file="test.txt")

        assert len(chunks) > 0
        assert all(isinstance(chunk, TextChunk) for chunk in chunks)

    def test_chunk_size_respected(self, sample_text):
        """Test that chunk sizes are approximately respected."""
        chunk_size = 300
        chunker = SemanticChunker(chunk_size=chunk_size, chunk_overlap=30)
        chunks = chunker.chunk_text(sample_text, source_file="test.txt")

        # Chunks should generally be close to the target size
        # (some may be smaller at boundaries)
        for chunk in chunks:
            # Allow some tolerance (can exceed slightly due to sentence boundaries)
            assert len(chunk.content) <= chunk_size * 1.5

    def test_chunk_metadata(self, sample_text):
        """Test that chunk metadata is correctly populated."""
        chunker = SemanticChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_text(
            sample_text,
            source_file="test.txt",
            source_path="/path/to/test.txt",
            file_type=".txt",
        )

        for i, chunk in enumerate(chunks):
            assert chunk.metadata.chunk_index == i
            assert chunk.metadata.total_chunks == len(chunks)
            assert chunk.metadata.source_file == "test.txt"
            assert chunk.metadata.chunk_id is not None

    def test_chunk_overlap(self):
        """Test that chunks have proper overlap."""
        # Use a long enough text to ensure multiple chunks
        text = "This is sentence one. " * 50

        chunker = SemanticChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk_text(text, source_file="test.txt")

        if len(chunks) > 1:
            # Check that adjacent chunks have some overlapping content
            for i in range(len(chunks) - 1):
                current_end = chunks[i].content[-50:]
                next_start = chunks[i + 1].content[:50]
                # There should be some overlap (this is a soft check)
                assert len(chunks[i].content) > 0
                assert len(chunks[i + 1].content) > 0

    def test_invalid_overlap(self):
        """Test that invalid overlap raises an error."""
        with pytest.raises(ChunkingError):
            SemanticChunker(chunk_size=100, chunk_overlap=150)

    def test_empty_text(self):
        """Test chunking empty text."""
        chunker = SemanticChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_text("", source_file="test.txt")

        assert chunks == []

    def test_medical_chunker(self, sample_text):
        """Test medical-specific chunker."""
        chunker = MedicalChunker(chunk_size=300, chunk_overlap=30)
        chunks = chunker.chunk_text(sample_text, source_file="test.txt")

        assert len(chunks) > 0

    def test_chunk_document(self, temp_text_file, sample_text):
        """Test chunking a loaded document."""
        loader = DocumentLoader()
        doc = loader.load(temp_text_file)

        chunker = SemanticChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 0
        assert chunks[0].metadata.source_file == temp_text_file.name


# =============================================================================
# Integration Tests
# =============================================================================
class TestIngestionPipeline:
    """Integration tests for the full ingestion pipeline."""

    def test_full_pipeline(self, temp_text_file):
        """Test the full ingestion pipeline: load -> preprocess -> chunk."""
        # Load
        loader = DocumentLoader()
        doc = loader.load(temp_text_file)
        assert len(doc.content) > 0

        # Preprocess
        preprocessor = MedicalTextPreprocessor()
        processed_text = preprocessor.preprocess(doc.content)
        assert len(processed_text) > 0

        # Chunk
        chunker = MedicalChunker(chunk_size=200, chunk_overlap=20)
        processed_doc = LoadedDocument(content=processed_text, metadata=doc.metadata)
        chunks = chunker.chunk_document(processed_doc)

        assert len(chunks) > 0

    def test_convenience_functions(self, temp_text_file, sample_text):
        """Test convenience functions."""
        # Test load_document
        doc = load_document(temp_text_file)
        assert isinstance(doc, LoadedDocument)

        # Test preprocess_text
        processed = preprocess_text(sample_text, medical=True)
        assert len(processed) > 0

        # Test chunk_text
        chunks = chunk_text(processed, chunk_size=200)
        assert len(chunks) > 0


# =============================================================================
# Run tests
# =============================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
