# Docker & CI/CD Guide

This document explains how to build, run, and deploy RAGnosis-AI using Docker and the CI/CD pipeline.

## Quick Start

### Prerequisites

- Docker 20.10+
- Docker Compose 2.0+
- 4GB+ RAM available

### Build and Run with Docker Compose

```bash
# Build images
docker-compose -f docker/docker-compose.yml build

# Start services
docker-compose -f docker/docker-compose.yml up -d

# View logs
docker-compose -f docker/docker-compose.yml logs -f

# Stop services
docker-compose -f docker/docker-compose.yml down
```

**Access the application:**
- API: http://localhost:5000
- UI: http://localhost:8501

## Manual Docker Build

### Build API Image

```bash
# Build
docker build -f docker/Dockerfile -t ragnosis-api:latest .

# Run
docker run -d \
  --name ragnosis-api \
  -p 5000:5000 \
  -v ragnosis-vectorstore:/app/vectorstore \
  -v ragnosis-data:/app/data \
  ragnosis-api:latest
```

### Build UI Image

```bash
# Build
docker build -f docker/Dockerfile.streamlit -t ragnosis-ui:latest .

# Run (API must be running)
docker run -d \
  --name ragnosis-ui \
  -p 8501:8501 \
  -e API_BASE_URL=http://host.docker.internal:5000 \
  ragnosis-ui:latest
```

## Environment Variables

### API Service

| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | 0.0.0.0 | API bind address |
| `API_PORT` | 5000 | API port |
| `DEBUG` | false | Enable debug mode |
| `LOG_LEVEL` | INFO | Logging level |
| `EMBEDDING_MODEL_NAME` | sentence-transformers/all-MiniLM-L6-v2 | Embedding model |
| `LLM_MODEL_NAME` | google/flan-t5-base | LLM model |
| `DEVICE` | cpu | Compute device |

### UI Service

| Variable | Default | Description |
|----------|---------|-------------|
| `API_BASE_URL` | http://api:5000 | API server URL |
| `STREAMLIT_SERVER_PORT` | 8501 | Streamlit port |

## Persistent Volumes

The docker-compose setup creates these volumes:

| Volume | Purpose |
|--------|---------|
| `vectorstore_data` | FAISS index persistence |
| `document_data` | Uploaded documents |
| `model_cache` | HuggingFace model cache |
| `api_logs` | Application logs |

## CI/CD Pipeline

### Jenkins Pipeline Overview

The `Jenkinsfile` defines a multi-stage pipeline:

```
┌─────────────┐
│  Checkout   │  Clone repository
└──────┬──────┘
       │
┌──────▼──────┐
│    Setup    │  Install Python dependencies
└──────┬──────┘
       │
┌──────▼──────┐
│    Lint     │  Code quality (black, flake8)
└──────┬──────┘
       │
┌──────▼──────┐
│    Test     │  Run pytest with coverage
└──────┬──────┘
       │
┌──────▼──────┐
│    Build    │  Build Docker images (parallel)
└──────┬──────┘
       │
┌──────▼──────┐
│ Security    │  Trivy vulnerability scan
│    Scan     │  FAILS on CRITICAL vulns
└──────┬──────┘
       │
┌──────▼──────┐
│    Push     │  Push to registry (optional)
└─────────────┘
```

### Running Pipeline Locally

```bash
# Install dependencies
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install pytest pytest-cov flake8 black

# Run tests
pytest tests/ -v --cov=app

# Build Docker images
docker build -f docker/Dockerfile -t ragnosis-api:local .
docker build -f docker/Dockerfile.streamlit -t ragnosis-ui:local .

# Run Trivy scan
trivy image --config security/trivy.yaml ragnosis-api:local
```

### Pipeline Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SKIP_TESTS` | false | Skip unit tests |
| `PUSH_IMAGES` | false | Push to Docker registry |
| `TRIVY_SEVERITY` | CRITICAL,HIGH | Vulnerability threshold |

## Security Scanning

### Trivy Configuration

The `security/trivy.yaml` configures vulnerability scanning:

```bash
# Scan API image
trivy image --config security/trivy.yaml ragnosis-api:latest

# Scan with specific severity
trivy image --severity CRITICAL,HIGH ragnosis-api:latest

# Generate JSON report
trivy image --format json --output report.json ragnosis-api:latest

# Fail on critical vulnerabilities
trivy image --exit-code 1 --severity CRITICAL ragnosis-api:latest
```

### Security Best Practices

1. **No secrets in images** - Use environment variables or secrets managers
2. **Non-root user** - Containers run as `appuser` (UID 1000)
3. **Slim base image** - Uses `python:3.10-slim`
4. **Multi-stage build** - Separates build and runtime dependencies
5. **Health checks** - Both services have health check endpoints

## Troubleshooting

### API not starting
```bash
# Check logs
docker logs ragnosis-api

# Verify health
curl http://localhost:5000/api/health
```

### UI can't connect to API
```bash
# Ensure API is healthy first
curl http://localhost:5000/api/health

# Check UI logs
docker logs ragnosis-ui

# Verify network
docker network inspect ragnosis-network
```

### Out of memory
```bash
# Increase Docker memory limit
# Or reduce model size in environment variables
```

## Production Deployment

For production, consider:

1. **Use a reverse proxy** (nginx/traefik) for SSL termination
2. **Use gunicorn** instead of Flask dev server
3. **Set up proper logging** to external service
4. **Configure resource limits** appropriately
5. **Use Docker secrets** for sensitive data
6. **Set up monitoring** (Prometheus/Grafana)
