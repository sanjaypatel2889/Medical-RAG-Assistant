"""
API Routes
==========
REST API endpoint definitions for the Medical RAG Chatbot.

Endpoints:
- POST /api/ingest  : Ingest documents into the vector store
- POST /api/query   : Query the RAG system
- GET  /api/health  : Health check endpoint
- GET  /api/status  : Get index status and statistics

All endpoints return JSON responses with consistent structure.
"""

import time
from pathlib import Path
from typing import Optional

from flask import Blueprint, request, jsonify, current_app

from app.core.config import settings
from app.core.constants import (
    API_VERSION,
    SUPPORTED_EXTENSIONS,
    MAX_QUERY_LENGTH,
    MIN_QUERY_LENGTH,
)
from app.core.exceptions import (
    RAGBaseException,
    EmptyQueryError,
    QueryTooLongError,
    QueryTooShortError,
    ValidationError,
    VectorStoreError,
    IndexNotFoundError,
    DocumentNotFoundError,
)
from app.utils.logger import logger, rag_logger

# Lazy imports to avoid circular dependencies
_retriever = None
_vector_store = None
_ingestion_pipeline = None


def get_retriever():
    """Get retriever instance (lazy loading)."""
    global _retriever
    if _retriever is None:
        from app.retrieval import get_retriever as _get_retriever
        _retriever = _get_retriever()
    return _retriever


def get_vector_store():
    """Get vector store instance (lazy loading)."""
    global _vector_store
    if _vector_store is None:
        from app.embeddings import get_vector_store as _get_vector_store
        _vector_store = _get_vector_store()
    return _vector_store


# =============================================================================
# Blueprint Definition
# =============================================================================
api_bp = Blueprint("api", __name__, url_prefix="/api")


# =============================================================================
# Request Validation Helpers
# =============================================================================
def validate_query_request(data: dict) -> tuple[str, Optional[dict]]:
    """
    Validate query request data.

    Args:
        data: Request JSON data

    Returns:
        Tuple of (query, options) or raises ValidationError
    """
    if not data:
        raise ValidationError("Request body is required", field="body")

    query = data.get("query", "").strip()

    if not query:
        raise EmptyQueryError()

    if len(query) < MIN_QUERY_LENGTH:
        raise QueryTooShortError(len(query), MIN_QUERY_LENGTH)

    if len(query) > MAX_QUERY_LENGTH:
        raise QueryTooLongError(len(query), MAX_QUERY_LENGTH)

    options = data.get("options", {})

    return query, options


def validate_ingest_request(data: dict) -> tuple[str, Optional[dict]]:
    """
    Validate ingest request data.

    Args:
        data: Request JSON data

    Returns:
        Tuple of (path, options) or raises ValidationError
    """
    if not data:
        raise ValidationError("Request body is required", field="body")

    path = data.get("path", "").strip()

    if not path:
        raise ValidationError("Document path is required", field="path")

    # Validate path exists
    doc_path = Path(path)
    if not doc_path.exists():
        raise DocumentNotFoundError(path)

    # Check if it's a file or directory
    if doc_path.is_file():
        # Validate extension
        if doc_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValidationError(
                f"Unsupported file type: {doc_path.suffix}. "
                f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
                field="path",
            )

    options = data.get("options", {})

    return path, options


# =============================================================================
# API Endpoints
# =============================================================================
@api_bp.route("/health", methods=["GET"])
def health_check():
    """
    Health check endpoint.

    Returns service status, version, and component health.

    Response:
        200: {
            "status": "healthy",
            "version": "1.0.0",
            "components": {
                "api": "healthy",
                "vector_store": "healthy|degraded|unavailable",
                "llm": "healthy|not_loaded"
            }
        }
    """
    start_time = time.perf_counter()

    # Check vector store
    vector_store_status = "unavailable"
    index_loaded = False

    try:
        vs = get_vector_store()
        if vs.is_loaded:
            vector_store_status = "healthy"
            index_loaded = True
        else:
            vector_store_status = "not_loaded"
    except Exception as e:
        logger.warning(f"Vector store health check failed: {e}")
        vector_store_status = "unavailable"

    # Check LLM (just check if module is importable)
    llm_status = "not_loaded"
    try:
        from app.generation.llm import LLMGenerator
        if LLMGenerator._model is not None:
            llm_status = "healthy"
    except Exception:
        llm_status = "unavailable"

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    overall_status = "healthy" if index_loaded else "degraded"

    return jsonify({
        "status": overall_status,
        "version": API_VERSION,
        "components": {
            "api": "healthy",
            "vector_store": vector_store_status,
            "llm": llm_status,
        },
        "latency_ms": round(elapsed_ms, 1),
    }), 200


@api_bp.route("/status", methods=["GET"])
def get_status():
    """
    Get detailed system status and statistics.

    Response:
        200: {
            "index": {
                "loaded": true,
                "num_vectors": 1000,
                "dimension": 384,
                "index_path": "vectorstore/faiss_index"
            },
            "config": {
                "embedding_model": "all-MiniLM-L6-v2",
                "llm_model": "google/flan-t5-base",
                "chunk_size": 500,
                "top_k": 5
            },
            "metrics": {
                "queries_processed": 150,
                "avg_latency_ms": 250
            }
        }
    """
    # Index info
    index_info = {
        "loaded": False,
        "num_vectors": 0,
        "dimension": settings.embedding_dimension,
        "index_path": str(settings.index_path),
    }

    try:
        vs = get_vector_store()
        if vs.is_loaded:
            index_info["loaded"] = True
            index_info["num_vectors"] = vs.num_vectors
    except Exception as e:
        logger.warning(f"Failed to get index info: {e}")

    # Config info
    config_info = {
        "embedding_model": settings.embedding_model_name,
        "llm_model": settings.llm_model_name,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.retrieval_top_k,
        "similarity_threshold": settings.similarity_threshold,
    }

    # Metrics from RAG logger
    metrics = {
        "queries_processed": rag_logger.metrics.get("queries_processed", 0),
        "avg_retrieval_time_ms": round(
            rag_logger.metrics.get("avg_retrieval_time_ms", 0), 1
        ),
        "avg_generation_time_ms": round(
            rag_logger.metrics.get("avg_generation_time_ms", 0), 1
        ),
    }

    return jsonify({
        "index": index_info,
        "config": config_info,
        "metrics": metrics,
    }), 200


@api_bp.route("/query", methods=["POST"])
def query():
    """
    Query the RAG system.

    Request Body:
        {
            "query": "What are the symptoms of diabetes?",
            "options": {
                "top_k": 5,
                "include_sources": true,
                "include_disclaimer": true
            }
        }

    Response:
        200: {
            "success": true,
            "data": {
                "query": "What are the symptoms of diabetes?",
                "answer": "...",
                "sources": [...],
                "confidence": 0.85,
                "disclaimer": "...",
                "latency": {
                    "retrieval_ms": 50,
                    "generation_ms": 200,
                    "total_ms": 250
                }
            }
        }
        400: {"success": false, "error": {...}}
    """
    start_time = time.perf_counter()
    print(f"[DEBUG] Query endpoint called", flush=True)  # Debug line

    try:
        # Parse and validate request
        data = request.get_json(force=True, silent=True) or {}
        query_text, options = validate_query_request(data)

        # Get options
        top_k = options.get("top_k", settings.retrieval_top_k)
        include_sources = options.get("include_sources", True)
        include_disclaimer = options.get("include_disclaimer", True)

        logger.info(f"Processing query: '{query_text[:50]}...'")

        # Check if index files exist before trying to use retriever
        # The vectorstore directory might exist (with .gitkeep) but have no index files
        index_dir = settings.get_vectorstore_path()
        index_file = index_dir / "index.faiss"
        context = None
        use_web_search = False

        if not index_file.exists():
            logger.info("No index found, will use web search")
            use_web_search = True
        else:
            try:
                # Get retriever and run RAG pipeline
                retriever = get_retriever()
                # Retrieve context
                context = retriever.retrieve(query_text, top_k=top_k)
            except IndexNotFoundError:
                logger.info("No index available, will use web search")
                use_web_search = True
            except Exception as e:
                logger.warning(f"Retrieval failed: {e}, will try web search")
                use_web_search = True

        # Check if we should use web search (no index or no relevant context)
        if use_web_search or (context is not None and not context.has_relevant_context):
            # Try web search as fallback
            try:
                from app.retrieval.web_search import get_web_searcher
                from app.generation.llm import get_llm_generator
                from app.generation.prompts import build_web_rag_prompt
                from app.generation.response_builder import get_response_builder

                logger.info(f"No local context found, trying web search for: '{query_text}'")

                web_searcher = get_web_searcher()
                web_context = web_searcher.search(query_text)

                if web_context.results and web_context.context_text:
                    # Generate answer using web context
                    llm = get_llm_generator()
                    prompt = build_web_rag_prompt(
                        context=web_context.context_text,
                        question=query_text,
                    )

                    generation_result = llm.generate(str(prompt))

                    # Build web-sourced response
                    builder = get_response_builder()
                    response = builder.build_web_response(
                        query=query_text,
                        answer=generation_result.text,
                        web_context=web_context,
                        generation_result=generation_result,
                        total_start_time=start_time,
                    )

                    return jsonify({
                        "success": True,
                        "data": _format_response(response, include_sources, include_disclaimer),
                    }), 200

            except Exception as e:
                logger.warning(f"Web search fallback failed: {e}")

            # If web search also fails, return no-context response
            from app.generation.response_builder import get_response_builder

            builder = get_response_builder()
            retrieval_time = context.retrieval_time_ms if context else 0
            response = builder.build_no_context_response(
                query=query_text,
                retrieval_time_ms=retrieval_time,
            )

            return jsonify({
                "success": True,
                "data": _format_response(response, include_sources, include_disclaimer),
            }), 200

        # We have relevant context from local documents - generate response
        from app.generation.llm import get_llm_generator
        from app.generation.prompts import build_rag_prompt
        from app.generation.response_builder import get_response_builder

        llm = get_llm_generator()
        prompt = build_rag_prompt(
            context=context.context_text,
            question=query_text,
            model_type="flan-t5",
        )

        generation_result = llm.generate(str(prompt))

        # Build response
        builder = get_response_builder()
        response = builder.build(
            context=context,
            generation_result=generation_result,
            total_start_time=start_time,
        )

        return jsonify({
            "success": True,
            "data": _format_response(response, include_sources, include_disclaimer),
        }), 200

    except (EmptyQueryError, QueryTooLongError, QueryTooShortError, ValidationError) as e:
        return jsonify({
            "success": False,
            "error": {
                "code": e.error_code,
                "message": str(e),
            },
        }), 400

    except RAGBaseException as e:
        logger.error(f"RAG error during query: {e}")
        return jsonify({
            "success": False,
            "error": {
                "code": e.error_code,
                "message": str(e),
            },
        }), 500

    except Exception as e:
        # Catch-all for unexpected errors to ensure consistent JSON format
        logger.exception(f"Unexpected error during query: {e}")
        return jsonify({
            "success": False,
            "error": {
                "code": "UNEXPECTED_ERROR",
                "message": str(e) if str(e) else "An unexpected error occurred during query",
            },
        }), 500


@api_bp.route("/ingest", methods=["POST"])
def ingest():
    """
    Ingest documents into the vector store.

    Request Body:
        {
            "path": "data/raw/documents",
            "options": {
                "chunk_size": 500,
                "chunk_overlap": 50,
                "rebuild_index": false
            }
        }

    Response:
        200: {
            "success": true,
            "data": {
                "documents_processed": 5,
                "chunks_created": 150,
                "index_size": 150,
                "processing_time_ms": 5000
            }
        }
        400: {"success": false, "error": {...}}
    """
    start_time = time.perf_counter()

    try:
        # Parse and validate request
        data = request.get_json(force=True, silent=True) or {}
        doc_path, options = validate_ingest_request(data)

        # Get options
        chunk_size = options.get("chunk_size", settings.chunk_size)
        chunk_overlap = options.get("chunk_overlap", settings.chunk_overlap)
        rebuild_index = options.get("rebuild_index", False)

        logger.info(f"Starting ingestion from: {doc_path}")

        # Import ingestion components
        from app.ingestion import (
            DocumentLoader,
            TextPreprocessor,
            SemanticChunker,
        )
        from app.embeddings import get_embedding_model, get_vector_store

        # Initialize components
        loader = DocumentLoader()
        preprocessor = TextPreprocessor()
        chunker = SemanticChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        embedding_model = get_embedding_model()
        vector_store = get_vector_store()

        # Clear index if rebuilding
        if rebuild_index and vector_store.is_loaded:
            vector_store.clear()
            logger.info("Existing index cleared for rebuild")

        # Load documents
        doc_path_obj = Path(doc_path)
        if doc_path_obj.is_file():
            documents = [loader.load_file(doc_path_obj)]
        else:
            documents = loader.load_directory(doc_path_obj)

        if not documents:
            return jsonify({
                "success": False,
                "error": {
                    "code": "NO_DOCUMENTS",
                    "message": f"No supported documents found in {doc_path}",
                },
            }), 400

        # Process documents
        all_chunks = []
        for doc in documents:
            # Preprocess
            cleaned_text = preprocessor.clean(doc.content)

            # Chunk
            chunks = chunker.chunk(
                text=cleaned_text,
                metadata={
                    "source_file": doc.source_file,
                    "file_type": doc.file_type,
                },
            )
            all_chunks.extend(chunks)

        if not all_chunks:
            return jsonify({
                "success": False,
                "error": {
                    "code": "NO_CHUNKS",
                    "message": "No text chunks were created from the documents",
                },
            }), 400

        # Generate embeddings
        texts = [chunk.content for chunk in all_chunks]
        metadatas = [chunk.metadata for chunk in all_chunks]

        embeddings = embedding_model.embed_documents(texts)

        # Add to vector store
        vector_store.add(
            embeddings=embeddings,
            texts=texts,
            metadatas=metadatas,
        )

        # Save index
        vector_store.save()

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            f"Ingestion complete | Documents: {len(documents)} | "
            f"Chunks: {len(all_chunks)} | Time: {elapsed_ms:.0f}ms"
        )

        return jsonify({
            "success": True,
            "data": {
                "documents_processed": len(documents),
                "chunks_created": len(all_chunks),
                "index_size": vector_store.num_vectors,
                "processing_time_ms": round(elapsed_ms, 1),
            },
        }), 200

    except (ValidationError, DocumentNotFoundError) as e:
        return jsonify({
            "success": False,
            "error": {
                "code": e.error_code,
                "message": str(e),
            },
        }), 400

    except RAGBaseException as e:
        logger.error(f"RAG error during ingestion: {e}")
        return jsonify({
            "success": False,
            "error": {
                "code": e.error_code,
                "message": str(e),
            },
        }), 500

    except Exception as e:
        # Catch-all for unexpected errors to ensure consistent JSON format
        logger.exception(f"Unexpected error during ingestion: {e}")
        return jsonify({
            "success": False,
            "error": {
                "code": "UNEXPECTED_ERROR",
                "message": str(e) if str(e) else "An unexpected error occurred during ingestion",
            },
        }), 500


@api_bp.route("/clear", methods=["POST"])
def clear_index():
    """
    Clear the vector store index.

    Response:
        200: {"success": true, "message": "Index cleared"}
        500: {"success": false, "error": {...}}
    """
    try:
        vs = get_vector_store()

        if vs.is_loaded:
            vs.clear()
            logger.info("Vector store index cleared via API")

        return jsonify({
            "success": True,
            "message": "Index cleared successfully",
        }), 200

    except Exception as e:
        logger.error(f"Failed to clear index: {e}")
        return jsonify({
            "success": False,
            "error": {
                "code": "CLEAR_FAILED",
                "message": str(e),
            },
        }), 500


# =============================================================================
# Helper Functions
# =============================================================================
def _format_response(
    response,
    include_sources: bool = True,
    include_disclaimer: bool = True,
) -> dict:
    """
    Format RAGResponse for API output.

    Args:
        response: RAGResponse object
        include_sources: Whether to include sources
        include_disclaimer: Whether to include disclaimer

    Returns:
        Formatted dictionary
    """
    result = {
        "query": response.query,
        "answer": response.answer,
        "confidence": round(response.confidence, 3),
        "has_answer": response.has_answer,
        "is_web_sourced": getattr(response, 'is_web_sourced', False),
        "latency": {
            "retrieval_ms": round(response.retrieval_time_ms, 1),
            "generation_ms": round(response.generation_time_ms, 1),
            "total_ms": round(response.total_time_ms, 1),
        },
    }

    if include_sources:
        result["sources"] = [s.to_dict() for s in response.sources]

    if include_disclaimer and response.disclaimer:
        result["disclaimer"] = response.disclaimer

    return result
