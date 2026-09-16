.PHONY: harvest cluster select redact publish getnews test-tts label precision help

help:
	@echo "Available commands:"
	@echo "  make harvest   - Harvest news from RSS feeds (last 24h)"
	@echo "  make cluster   - Group topics using Flash models"
	@echo "  make select    - Select topics based on defined criteria"
	@echo "  make redact    - Redact newsletter content using Gemini Pro"
	@echo "  make publish   - Generate PDF programmatically"
	@echo "  make getnews   - Run all stages sequentially"
	@echo "  make label     - Label today's selection ✓/✗ (DIR=<run dir|ts>, SET='0049=deal 0012=ok')"
	@echo "  make precision - Precision report (DIR=<run dir|ts>, or ALL=1 for every labelled run)"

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

# S1 — golden set / precision KPI (src/tools/label_selection.py)
label:
	uv run python -m src.tools.label_selection label $(if $(DIR),--dir $(DIR),) $(foreach s,$(SET),--set $(s))

precision:
	uv run python -m src.tools.label_selection report $(if $(ALL),--all,$(if $(DIR),--dir $(DIR),))
