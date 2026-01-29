"""
API Module
==========
Flask REST API endpoints for the RAG chatbot.

This module provides:
- Flask application factory
- API route definitions
- Request/response handling

Usage:
    from app.api import create_app
    app = create_app()
"""

from app.api.flask_app import create_app
from app.api.routes import api_bp

__all__ = [
    "create_app",
    "api_bp",
]
