FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

# Install minimal required OS dependencies (including libgl1 and libglib2.0-0 for OpenCV)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libpq5 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged system user 'appuser' with explicit UID 1000
RUN groupadd -g 1000 appuser && \
    useradd -u 1000 -g appuser -m -d /home/appuser -s /bin/bash appuser

WORKDIR /app

# Copy uv binary for rapid dependency resolution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy dependencies definition for efficient layer caching
COPY pyproject.toml uv.lock ./

# Install dependencies in system environment
RUN uv pip install --system --no-cache -r pyproject.toml

# Copy application source code and migrations
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./
COPY models ./models

# Ensure models directory exists and ownership belongs to non-root appuser
RUN mkdir -p models/onnx && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

