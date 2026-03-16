FROM python:3.13-slim

# System deps: ffmpeg for MP3 conversion, pango for WeasyPrint PDF rendering
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libpango-1.0-0 \
    libpangoft2-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

# Install uv and project deps (excludes sentence-transformers/PyTorch — not needed for llm strategy)
RUN pip install uv && uv sync

# Install playwright chromium + its system dependencies
RUN uv run playwright install --with-deps chromium

# Use llm clustering strategy (avoids sentence-transformers/PyTorch ~1GB dependency)
CMD ["uv", "run", "python", "getnews.py", "--strategy", "llm"]
