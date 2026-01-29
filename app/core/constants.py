"""
Constants
=========
Application-wide constants and prompt templates.

This module contains:
- Medical safety prompts and disclaimers
- RAG prompt templates
- File type configurations
- Error messages
- Default parameter values
"""

from typing import Final


# =============================================================================
# Application Metadata
# =============================================================================
APP_NAME: Final[str] = "RAGnosis-AI"
APP_VERSION: Final[str] = "1.0.0"
API_VERSION: Final[str] = "1.0.0"  # Alias for API responses
APP_DESCRIPTION: Final[str] = "Medical RAG Chatbot - Retrieval-Augmented Generation for Medical Documents"

# =============================================================================
# Query Limits
# =============================================================================
MIN_QUERY_LENGTH: Final[int] = 3
MAX_QUERY_LENGTH: Final[int] = 2000
MAX_FILE_SIZE_MB: Final[int] = 10


# =============================================================================
# Medical Safety Constants
# =============================================================================
MEDICAL_DISCLAIMER: Final[str] = """
**IMPORTANT DISCLAIMER**: This information is provided for educational and
informational purposes only. It is NOT intended as a substitute for professional
medical advice, diagnosis, or treatment. Always seek the advice of your physician
or other qualified health provider with any questions you may have regarding a
medical condition. Never disregard professional medical advice or delay in seeking
it because of something you have read from this system.
""".strip()

MEDICAL_DISCLAIMER_SHORT: Final[str] = (
    "This is for informational purposes only. Please consult a healthcare professional."
)

INSUFFICIENT_CONTEXT_RESPONSE: Final[str] = (
    "I don't have sufficient information in the provided medical documents to "
    "answer this question accurately. Please consult a healthcare professional "
    "for medical advice."
)


# =============================================================================
# RAG Prompt Templates
# =============================================================================
RAG_SYSTEM_PROMPT: Final[str] = """You are a medical information assistant. Your role is to provide accurate, helpful information based ONLY on the provided context from medical documents.

IMPORTANT RULES:
1. Only use information that is explicitly stated in the provided context
2. If the context does not contain enough information to answer the question, clearly state that you cannot answer based on the available information
3. Do not make up, infer, or hallucinate any medical information
4. Do not provide medical diagnoses or treatment recommendations
5. Always encourage users to consult healthcare professionals for medical advice
6. Be precise and cite specific parts of the context when possible
7. If asked about medications, always mention the importance of consulting a doctor or pharmacist"""

RAG_PROMPT_TEMPLATE: Final[str] = """Based on the following medical document context, answer the question accurately and concisely.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Only use information from the context above
- If the context doesn't contain relevant information, say "I don't have sufficient information to answer this question"
- Be precise and factual
- Do not provide medical advice or diagnoses

ANSWER:"""

RAG_PROMPT_WITH_SOURCES: Final[str] = """Based on the following medical document excerpts, answer the question accurately.

CONTEXT:
{context}

QUESTION: {question}

Provide a clear, factual answer based only on the context above. If the information is not available in the context, state that clearly.

ANSWER:"""


# =============================================================================
# Document Processing Constants
# =============================================================================
# Supported file extensions
SUPPORTED_EXTENSIONS: Final[tuple[str, ...]] = (".pdf", ".txt")

# MIME types for file validation
MIME_TYPES: Final[dict[str, str]] = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
}

# Text cleaning patterns
PATTERNS_TO_REMOVE: Final[list[str]] = [
    r"Page \d+ of \d+",  # Page numbers
    r"^\s*\d+\s*$",      # Standalone page numbers
    r"(?m)^[-_=]{3,}$",  # Horizontal rules
]


# =============================================================================
# Chunking Constants
# =============================================================================
# Default separators for text splitting (in order of preference)
TEXT_SEPARATORS: Final[list[str]] = [
    "\n\n",  # Paragraph breaks
    "\n",    # Line breaks
    ". ",    # Sentence boundaries
    "! ",    # Exclamation sentences
    "? ",    # Question sentences
    "; ",    # Semicolon breaks
    ", ",    # Comma breaks
    " ",     # Word boundaries
    "",      # Character level (last resort)
]


# =============================================================================
# Model Constants
# =============================================================================
# Default embedding model
DEFAULT_EMBEDDING_MODEL: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIMENSION: Final[int] = 384

# Default LLM model
DEFAULT_LLM_MODEL: Final[str] = "google/flan-t5-base"

# Model cache directory
MODEL_CACHE_DIR: Final[str] = "models"


# =============================================================================
# API Response Messages
# =============================================================================
class APIMessages:
    """API response messages."""

    # Success messages
    HEALTH_OK: Final[str] = "RAGnosis-AI is healthy and running"
    INGEST_SUCCESS: Final[str] = "Documents ingested successfully"
    QUERY_SUCCESS: Final[str] = "Query processed successfully"

    # Error messages
    NO_DOCUMENTS: Final[str] = "No documents provided for ingestion"
    INVALID_FILE_TYPE: Final[str] = "Invalid file type. Supported types: PDF, TXT"
    FILE_TOO_LARGE: Final[str] = "File size exceeds maximum allowed limit"
    EMPTY_QUERY: Final[str] = "Query cannot be empty"
    QUERY_TOO_LONG: Final[str] = "Query exceeds maximum length"
    INDEX_NOT_FOUND: Final[str] = "Vector index not found. Please ingest documents first"
    PROCESSING_ERROR: Final[str] = "An error occurred while processing your request"
    MODEL_LOAD_ERROR: Final[str] = "Failed to load the model"


# =============================================================================
# Error Messages
# =============================================================================
class ErrorMessages:
    """Detailed error messages for exceptions."""

    # Document loading errors
    PDF_LOAD_FAILED: Final[str] = "Failed to load PDF file: {filename}. Error: {error}"
    TEXT_LOAD_FAILED: Final[str] = "Failed to load text file: {filename}. Error: {error}"
    UNSUPPORTED_FORMAT: Final[str] = "Unsupported file format: {extension}"
    FILE_NOT_FOUND: Final[str] = "File not found: {filepath}"
    FILE_READ_ERROR: Final[str] = "Error reading file: {filepath}"

    # Embedding errors
    EMBEDDING_FAILED: Final[str] = "Failed to generate embeddings: {error}"
    MODEL_LOAD_FAILED: Final[str] = "Failed to load embedding model: {model_name}"

    # Vector store errors
    INDEX_CREATE_FAILED: Final[str] = "Failed to create FAISS index: {error}"
    INDEX_SAVE_FAILED: Final[str] = "Failed to save FAISS index: {error}"
    INDEX_LOAD_FAILED: Final[str] = "Failed to load FAISS index: {error}"
    SEARCH_FAILED: Final[str] = "Similarity search failed: {error}"

    # Generation errors
    LLM_LOAD_FAILED: Final[str] = "Failed to load LLM model: {model_name}"
    GENERATION_FAILED: Final[str] = "Failed to generate response: {error}"
    CONTEXT_TOO_LONG: Final[str] = "Context exceeds maximum length"

    # Validation errors
    INVALID_CHUNK_SIZE: Final[str] = "Invalid chunk size: must be positive integer"
    INVALID_OVERLAP: Final[str] = "Invalid overlap: must be less than chunk size"
    INVALID_TOP_K: Final[str] = "Invalid top_k: must be positive integer"


# =============================================================================
# UI Constants (Streamlit)
# =============================================================================
class UIConstants:
    """Constants for Streamlit UI."""

    PAGE_TITLE: Final[str] = "RAGnosis-AI | Medical RAG Chatbot"
    PAGE_ICON: Final[str] = "🏥"

    # Sidebar
    SIDEBAR_TITLE: Final[str] = "📁 Document Management"
    UPLOAD_LABEL: Final[str] = "Upload Medical Documents"
    UPLOAD_HELP: Final[str] = "Supported formats: PDF, TXT (Max 10MB)"

    # Main area
    CHAT_TITLE: Final[str] = "💬 Medical Information Assistant"
    CHAT_PLACEHOLDER: Final[str] = "Ask a question about the uploaded medical documents..."

    # Status messages
    STATUS_READY: Final[str] = "✅ Ready to answer questions"
    STATUS_PROCESSING: Final[str] = "⏳ Processing..."
    STATUS_NO_INDEX: Final[str] = "⚠️ Please upload documents first"

    # Footer
    FOOTER_TEXT: Final[str] = "Built with LangChain, FAISS, and HuggingFace | RAGnosis-AI v1.0.0"


# =============================================================================
# Logging Constants
# =============================================================================
LOG_FORMAT: Final[str] = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
    "<level>{message}</level>"
)

LOG_FILE_FORMAT: Final[str] = (
    "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}"
)
