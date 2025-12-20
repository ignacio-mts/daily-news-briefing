.PHONY: harvest curate help

help:
	@echo "Available commands:"
	@echo "  make harvest   - Harvest news from RSS feeds (last 24h)"
	@echo "  make curate    - Curate and publish the latest harvest"

harvest:
	PYTHONPATH=. uv run python src/main.py harvest

curate:
	PYTHONPATH=. uv run python src/main.py curate $(if $(DIR),--dir $(DIR),)

getnews:
	PYTHONPATH=. uv run python src/main.py harvest
	PYTHONPATH=. uv run python src/main.py curate
