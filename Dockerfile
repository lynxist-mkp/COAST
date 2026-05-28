FROM nvidia/cuda:12.4-devel-ubuntu22.04

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3.11-venv curl git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /workspace/COAST

# Install CPU-safe dependencies first (leverages layer caching)
COPY pyproject.toml uv.lock ./
RUN uv sync --group dev --no-install-project

# Copy project source
COPY . .

# Install project in editable mode
RUN uv sync --group dev

# GPU dependencies are installed at runtime via UV_TORCH_BACKEND=auto
# because CUDA driver version must match the host at runtime

ENV PYTHONUNBUFFERED=1

# Default: validate environment
RUN uv run coast doctor --mock

ENTRYPOINT ["uv", "run", "coast"]
