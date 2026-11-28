FROM python:3.12-slim

# Copy uv binary from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Minimal system libraries required for document parsing (Docling / PDF rendering)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching
COPY pyproject.toml README.md ./
COPY uv.lock* ./
RUN uv sync --no-dev --no-install-project

# Copy application source and evaluation datasets, then install the project
COPY src/ ./src/
COPY evals/ ./evals/
RUN uv sync --no-dev && mkdir -p /app/data /app/Data

EXPOSE 8000

CMD ["mind", "serve", "--host", "0.0.0.0", "--port", "8000"]
