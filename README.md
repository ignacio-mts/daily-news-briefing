# News Briefing

A CLI tool for harvesting, curating, and publishing news briefings.

## Setup

This project uses `uv` for dependency management.

```bash
uv sync
```

## Usage

Since the project uses absolute imports (e.g., `from src.tools...`), you must run the script as a module from the project root.

### 1. Harvest News
Fetch news from configured sources.

```bash
# Using Make (Recommended)
make harvest

# Or using uv directly
uv run -m src.main harvest
```

### 2. Curate & Publish
Process harvested news and generate a briefing PDF.

```bash
# Using Make (Recommended)
make curate

# Or using uv directly
uv run -m src.main curate
```

## Configuration

Modify `config.yaml` to add/remove RSS sources and configure categories.
