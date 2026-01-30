"""
Flask Application Factory
=========================
Creates and configures the Flask application instance.

This module provides:
- Application factory pattern
- Blueprint registration
- CORS configuration
- Error handlers
- Health check endpoint
- Request/response logging

Entry point: create_app()
"""

import time
from typing import Optional
from functools import wraps

from flask import Flask, jsonify, request, g
from flask_cors import CORS

from app.core.config import settings
from app.core.constants import APIMessages
from app.core.exceptions import (
    RAGnosisBaseException,
    ValidationError,
    IndexNotFoundError,
    EmbeddingError,
    GenerationError,
)
from app.utils.logger import setup_logger, logger, api_logger


def create_app(config_override: Optional[dict] = None) -> Flask:
    """
    Application factory for creating Flask app.

    Args:
        config_override: Optional configuration overrides

    Returns:
        Configured Flask application
    """
    # Create Flask app
    app = Flask(__name__)

    # Configure app
    app.config.update(
        DEBUG=settings.debug,
        JSON_SORT_KEYS=False,
        JSONIFY_PRETTYPRINT_REGULAR=True,
        MAX_CONTENT_LENGTH=settings.get_max_file_size_bytes(),
    )

    # Apply config overrides
    if config_override:
        app.config.update(config_override)

    # Setup logging
    setup_logger(level=settings.log_level)

    # Enable CORS
    CORS(app, resources={
        r"/api/*": {
            "origins": "*",
            "methods": ["GET", "POST", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization"],
        }
    })

    # Register error handlers
    register_error_handlers(app)

    # Register request hooks
    register_request_hooks(app)

    # Register blueprints
    register_blueprints(app)

    # Register health check (at root level)
    register_health_check(app)

    logger.info(
        f"Flask app created | Debug: {app.config['DEBUG']} | "
        f"Environment: {settings.app_env}"
    )

    return app


def register_blueprints(app: Flask) -> None:
    """
    Register all blueprints with the app.

    Args:
        app: Flask application
    """
    from app.api.routes import api_bp

    app.register_blueprint(api_bp, url_prefix="/api")

    logger.debug("Blueprints registered")


def register_error_handlers(app: Flask) -> None:
    """
    Register error handlers for the app.

    Args:
        app: Flask application
    """

    @app.errorhandler(400)
    def bad_request(error):
        """Handle 400 Bad Request."""
        return jsonify({
            "success": False,
            "error": "Bad Request",
            "message": str(error.description) if hasattr(error, 'description') else str(error),
        }), 400

    @app.errorhandler(404)
    def not_found(error):
        """Handle 404 Not Found."""
        return jsonify({
            "success": False,
            "error": "Not Found",
            "message": "The requested resource was not found",
        }), 404

    @app.errorhandler(405)
    def method_not_allowed(error):
        """Handle 405 Method Not Allowed."""
        return jsonify({
            "success": False,
            "error": "Method Not Allowed",
            "message": "This HTTP method is not allowed for this endpoint",
        }), 405

    @app.errorhandler(413)
    def request_entity_too_large(error):
        """Handle 413 Request Entity Too Large."""
        return jsonify({
            "success": False,
            "error": "File Too Large",
            "message": f"File size exceeds maximum allowed ({settings.max_file_size_mb}MB)",
        }), 413

    @app.errorhandler(500)
    def internal_error(error):
        """Handle 500 Internal Server Error."""
        logger.error(f"Internal server error: {error}")
        return jsonify({
            "success": False,
            "error": "Internal Server Error",
            "message": "An unexpected error occurred",
        }), 500

    @app.errorhandler(ValidationError)
    def handle_validation_error(error):
        """Handle ValidationError exceptions."""
        return jsonify({
            "success": False,
            "error": "Validation Error",
            "message": error.message,
            "details": error.details,
        }), 400

    @app.errorhandler(IndexNotFoundError)
    def handle_index_not_found(error):
        """Handle IndexNotFoundError by allowing web search fallback."""
        # Don't return an error - let the route handler use web search fallback
        # This handler should only trigger if the route didn't catch the error
        logger.debug(f"IndexNotFoundError caught by Flask handler: {error}")
        return jsonify({
            "success": False,
            "error": {
                "code": "INDEX_NOT_FOUND",
                "message": "No local index available. Please ask a question to use web search.",
            },
        }), 503

    @app.errorhandler(EmbeddingError)
    def handle_embedding_error(error):
        """Handle EmbeddingError exceptions."""
        logger.error(f"Embedding error: {error}")
        return jsonify({
            "success": False,
            "error": "Embedding Error",
            "message": str(error),
        }), 500

    @app.errorhandler(GenerationError)
    def handle_generation_error(error):
        """Handle GenerationError exceptions."""
        logger.error(f"Generation error: {error}")
        return jsonify({
            "success": False,
            "error": "Generation Error",
            "message": str(error),
        }), 500

    @app.errorhandler(RAGnosisBaseException)
    def handle_ragnosis_error(error):
        """Handle all RAGnosis custom exceptions."""
        status_code = getattr(error, 'status_code', 500)
        logger.error(f"RAGnosis error: {error}")
        return jsonify({
            "success": False,
            "error": error.__class__.__name__,
            "message": error.message,
            "details": error.details,
        }), status_code

    @app.errorhandler(Exception)
    def handle_unexpected_error(error):
        """Handle any unexpected exceptions."""
        logger.exception(f"Unexpected error: {error}")
        return jsonify({
            "success": False,
            "error": "Unexpected Error",
            "message": "An unexpected error occurred. Please try again.",
        }), 500

    logger.debug("Error handlers registered")


def register_request_hooks(app: Flask) -> None:
    """
    Register request lifecycle hooks.

    Args:
        app: Flask application
    """

    @app.before_request
    def before_request():
        """Log incoming requests and start timer."""
        g.start_time = time.perf_counter()

        # Log request (skip health checks to reduce noise)
        if not request.path.endswith('/health'):
            api_logger.log_request(
                method=request.method,
                endpoint=request.path,
                client_ip=request.remote_addr,
            )

    @app.after_request
    def after_request(response):
        """Log response and add headers."""
        # Calculate response time
        if hasattr(g, 'start_time'):
            response_time_ms = (time.perf_counter() - g.start_time) * 1000

            # Add response time header
            response.headers['X-Response-Time'] = f"{response_time_ms:.2f}ms"

            # Log response (skip health checks)
            if not request.path.endswith('/health'):
                api_logger.log_response(
                    method=request.method,
                    endpoint=request.path,
                    status_code=response.status_code,
                    response_time_ms=response_time_ms,
                )

        # Add CORS headers
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'

        return response

    logger.debug("Request hooks registered")


def register_health_check(app: Flask) -> None:
    """
    Register root-level health check endpoint.

    Args:
        app: Flask application
    """

    @app.route('/')
    def root():
        """Root endpoint - redirects info."""
        return jsonify({
            "service": settings.app_name,
            "version": "1.0.0",
            "status": "running",
            "endpoints": {
                "health": "/api/health",
                "query": "POST /api/query",
                "ingest": "POST /api/ingest",
                "status": "/api/status",
            }
        })

    logger.debug("Health check registered")


# =============================================================================
# Request decorators
# =============================================================================
def require_json(f):
    """
    Decorator to require JSON content type.

    Usage:
        @require_json
        def my_endpoint():
            ...
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not request.is_json:
            return jsonify({
                "success": False,
                "error": "Invalid Content-Type",
                "message": "Content-Type must be application/json",
            }), 400
        return f(*args, **kwargs)
    return decorated_function


def handle_exceptions(f):
    """
    Decorator to handle exceptions in endpoints.

    Usage:
        @handle_exceptions
        def my_endpoint():
            ...
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except RAGnosisBaseException as e:
            status_code = getattr(e, 'status_code', 500)
            return jsonify({
                "success": False,
                "error": e.__class__.__name__,
                "message": e.message,
            }), status_code
        except Exception as e:
            logger.exception(f"Unhandled error in {f.__name__}: {e}")
            return jsonify({
                "success": False,
                "error": "Internal Error",
                "message": str(e),
            }), 500
    return decorated_function
