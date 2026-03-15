FROM mcr.microsoft.com/playwright/python:v1.49.0-jammy

# System deps
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libpango-1.0-0 \
    libpangoft2-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

# Install uv and project deps
RUN pip install uv && uv sync

# Pre-download sentence-transformers model to avoid slow first run
RUN uv run python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"

# Playwright browsers (already in base image; this syncs any missing ones)
RUN uv run playwright install chromium

CMD ["uv", "run", "python", "getnews.py"]
