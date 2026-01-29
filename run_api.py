"""
Flask API Runner
================
Entry point for running the Flask API server.

Usage:
    python run_api.py [--host HOST] [--port PORT] [--debug]

Environment Variables:
    API_HOST: Host to bind to (default: 0.0.0.0)
    API_PORT: Port to listen on (default: 5000)
    DEBUG: Enable debug mode (default: false)

Examples:
    # Run with defaults
    python run_api.py

    # Run on specific port
    python run_api.py --port 8080

    # Run in debug mode
    python run_api.py --debug
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from app.api.flask_app import create_app
from app.core.config import settings
from app.utils.logger import logger


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the Medical RAG Chatbot API server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_api.py                    # Run with defaults
  python run_api.py --port 8080        # Run on port 8080
  python run_api.py --debug            # Run in debug mode
  python run_api.py --host 127.0.0.1   # Bind to localhost only
        """,
    )

    parser.add_argument(
        "--host",
        type=str,
        default=settings.api_host,
        help=f"Host to bind to (default: {settings.api_host})",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=settings.api_port,
        help=f"Port to listen on (default: {settings.api_port})",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        default=settings.debug,
        help="Enable debug mode",
    )

    parser.add_argument(
        "--preload-models",
        action="store_true",
        default=False,
        help="Preload embedding and LLM models on startup",
    )

    return parser.parse_args()


def preload_models() -> None:
    """Preload models to avoid cold start latency."""
    logger.info("Preloading models...")

    try:
        # Load embedding model
        from app.embeddings import get_embedding_model
        embedding_model = get_embedding_model()
        _ = embedding_model.model  # Trigger lazy load
        logger.info("Embedding model loaded")

        # Load vector store
        from app.embeddings import get_vector_store
        vector_store = get_vector_store()
        if vector_store.is_loaded:
            logger.info(f"Vector store loaded with {vector_store.num_vectors} vectors")
        else:
            logger.warning("Vector store not loaded - run ingestion first")

        # Optionally load LLM (heavy, skip by default)
        # from app.generation.llm import get_llm_generator
        # llm = get_llm_generator()
        # _ = llm.model

    except Exception as e:
        logger.warning(f"Model preloading failed: {e}")


def print_startup_banner(host: str, port: int, debug: bool) -> None:
    """Print startup information."""
    banner = f"""
╔══════════════════════════════════════════════════════════════╗
║           Medical RAG Chatbot API Server                     ║
╠══════════════════════════════════════════════════════════════╣
║  Status:  Running                                            ║
║  Host:    {host:<50} ║
║  Port:    {port:<50} ║
║  Debug:   {str(debug):<50} ║
║  URL:     http://{host}:{port:<39} ║
╠══════════════════════════════════════════════════════════════╣
║  Endpoints:                                                  ║
║    GET  /api/health  - Health check                          ║
║    GET  /api/status  - System status                         ║
║    POST /api/query   - Query the RAG system                  ║
║    POST /api/ingest  - Ingest documents                      ║
║    POST /api/clear   - Clear vector index                    ║
╠══════════════════════════════════════════════════════════════╣
║  Press Ctrl+C to stop                                        ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Configure host/port
    host = args.host
    port = args.port
    debug = args.debug

    # Create Flask app
    app = create_app()

    # Preload models if requested
    if args.preload_models:
        with app.app_context():
            preload_models()

    # Print startup banner
    print_startup_banner(host, port, debug)

    # Log startup
    logger.info(
        f"Starting API server | Host: {host} | Port: {port} | Debug: {debug}"
    )

    try:
        # Run the Flask development server
        # For production, use gunicorn or waitress instead
        app.run(
            host=host,
            port=port,
            debug=debug,
            threaded=True,
            use_reloader=debug,
        )
        return 0

    except KeyboardInterrupt:
        logger.info("Server shutdown requested")
        return 0

    except Exception as e:
        logger.error(f"Server error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
