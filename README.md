# News Briefing

A CLI tool for harvesting, curating, and publishing news briefings.

## Setup

This project uses `uv` for dependency management.

```bash
uv sync
```

## Usage

The monolithic `run_curator` design has been separated into modular stages that communicate via JSON files in the `workspace/raw_news/{timestamp}` directory. 
You can run the entire pipeline at once, or stage by stage if you wish to inspect/modify intermediate results.

### Entire Pipeline

To run the full end-to-end pipeline (Harvest -> Cluster -> Select -> Redact -> Publish):

```bash
# Using Make (Recommended)
make getnews

# Or using uv directly
uv run getnews.py
```

You can also pass arguments to isolate sources or resume a pipeline:
```bash
# Harvest only from a specific source
make getnews SOURCE="BBC World"

# Skip harvest and resume pipeline from an existing directory
make getnews DIR="workspace/raw_news/20260228-113244"
```

### Individual Stages

If you prefer step-by-step execution, run the following sequentially:

1. **Harvesting:**
   ```bash
   make harvest 
   # Or with a filter: make harvest SOURCE="BBC World"
   ```
2. **Clustering:** 
   ```bash
   make cluster
   # Or target specific run: make cluster DIR="workspace/raw_news/20260228-113244"
   ```
3. **Selection:** `make select`
4. **Redaction:** `make redact`
5. **Publishing:** `make publish`

## Configuration

Modify `config.yaml` to add/remove RSS/Web sources and configure categories.

## Testing

A `tests/` directory is available to safely verify new additions without running the full pipeline:

```bash
# Test the web scraper and RSS fallback logic in isolation
uv run tests/test_web_harvest.py
```
