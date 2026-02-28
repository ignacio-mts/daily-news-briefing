.PHONY: harvest curate help

help:
	@echo "Available commands:"
	@echo "  make harvest   - Harvest news from RSS feeds (last 24h)"
	@echo "  make curate    - Curate and publish the latest harvest"

harvest:
	uv run -m src.main harvest

curate:
	uv run -m src.main curate $(if $(DIR),--dir $(DIR),)

getnews:
	uv run -m src.main harvest
	uv run -m src.main curate
