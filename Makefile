.PHONY: harvest cluster select redact publish getnews test-tts help

help:
	@echo "Available commands:"
	@echo "  make harvest   - Harvest news from RSS feeds (last 24h)"
	@echo "  make cluster   - Group topics using Flash models"
	@echo "  make select    - Select topics based on defined criteria"
	@echo "  make redact    - Redact newsletter content using Gemini Pro"
	@echo "  make publish   - Generate PDF programmatically"
	@echo "  make getnews   - Run all stages sequentially"

harvest:
	uv run -m src.harvest $(if $(SOURCE),--source "$(SOURCE)",)

cluster:
	uv run -m src.cluster $(if $(DIR),--dir $(DIR),)

select:
	uv run -m src.select $(if $(DIR),--dir $(DIR),)

redact:
	uv run -m src.redact $(if $(DIR),--dir $(DIR),)

publish:
	uv run -m src.publish $(if $(DIR),--dir $(DIR),)

getnews:
	uv run getnews.py $(if $(DIR),--dir $(DIR),) $(if $(SOURCE),--source "$(SOURCE)",)

test-tts:
	uv run python tests/test_tts_providers.py
