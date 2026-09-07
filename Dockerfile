# News Briefing — self-hostable image (runs the daily pipeline on a schedule).
#
# Base: official uv image with Python 3.13 on Debian bookworm-slim.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

# System dependencies:
#  - ffmpeg                              → audio (MP3 encode) for make_audio
#  - libpango / cairo / gdk-pixbuf       → WeasyPrint (PDF rendering)
#  - fonts                               → PDF text
#  - tzdata                              → America/Argentina/Buenos_Aires timestamps
#  - ca-certificates / curl              → HTTPS
# Playwright's own OS libs are installed later via `playwright install --with-deps`.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg \
      libpango-1.0-0 libpangoft2-1.0-0 libpangocairo-1.0-0 \
      libcairo2 libgdk-pixbuf-2.0-0 libharfbuzz0b libffi8 \
      fonts-dejavu-core fonts-liberation \
      tzdata ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) Install Python dependencies first for layer caching (only re-runs when the
#    lockfile changes). The project is dependency-only (no build backend), so
#    this installs everything the pipeline needs into /app/.venv.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --extra local-embeddings --frozen --no-dev

# 2) Chromium + its OS deps (used only by the web-scraping harvest fallback).
RUN uv run playwright install --with-deps chromium

# 3) Application source.
COPY . .

# Defaults (override at runtime). RUN_AT_UTC 09:30 = 06:30 in Buenos Aires.
ENV TZ=America/Argentina/Buenos_Aires \
    RUN_AT_UTC=09:30 \
    RUN_ONCE=false

RUN chmod +x scripts/entrypoint.sh
ENTRYPOINT ["scripts/entrypoint.sh"]
