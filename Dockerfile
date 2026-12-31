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

# Copy project metadata and library source so yp_med_image_analysis is installed in the image
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# Install CPU-only PyTorch first (avoids ~3.5 GB of unused CUDA wheels in CPU container),
# then install the project dependencies and yp_med_image_analysis package.
RUN uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0" "torchvision>=0.17.0" "numpy<2" && \
    uv pip install --system --no-cache .

# Copy application source code, migrations, reproducible export script, and trained baseline weights
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./
COPY scripts/export_onnx.py ./scripts/export_onnx.py
COPY models ./models

# Reproducibly export ONNX graphs from real trained checkpoints during image build
RUN python scripts/export_onnx.py && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

