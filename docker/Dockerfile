# =============================================================================
# Dockerfile for RAGnosis-AI Medical Chatbot - Flask API
# =============================================================================
# Multi-stage build for optimized image size
# Base image: Python 3.10 slim
#
# Build: docker build -f docker/Dockerfile -t ragnosis-api .
# Run:   docker run -p 5000:5000 ragnosis-api
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: Builder - Install dependencies
# -----------------------------------------------------------------------------
FROM python:3.10-slim as builder

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# -----------------------------------------------------------------------------
# Stage 2: Runtime - Final slim image
# -----------------------------------------------------------------------------
FROM python:3.10-slim as runtime

# Labels
LABEL maintainer="RAGnosis-AI Team" \
      version="1.0.0" \
      description="Medical RAG Chatbot API Server"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    # Application settings
    API_HOST=0.0.0.0 \
    API_PORT=5000 \
    DEBUG=false \
    LOG_LEVEL=INFO \
    # Model settings (will download on first use)
    EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2 \
    LLM_MODEL_NAME=google/flan-t5-base \
    DEVICE=cpu

# Create non-root user for security
RUN groupadd --gid 1000 appgroup && \
    useradd --uid 1000 --gid appgroup --shell /bin/bash --create-home appuser

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy application code
COPY --chown=appuser:appgroup app/ ./app/
COPY --chown=appuser:appgroup run_api.py .
COPY --chown=appuser:appgroup pyproject.toml .

# Create directories for data and models
RUN mkdir -p /app/data/raw /app/data/processed /app/vectorstore /app/logs \
    && chown -R appuser:appgroup /app

# Switch to non-root user
USER appuser

# Expose API port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5000/api/health || exit 1

# Default command
CMD ["python", "run_api.py", "--host", "0.0.0.0", "--port", "5000"]
