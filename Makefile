.PHONY: harvest cluster select redact publish getnews test-tts label precision help

help:
	@echo "Comandos:"
	@echo "  make harvest   - Junta noticias (SOURCE='Nombre exacto')"
	@echo "  make cluster   - Agrupa noticias similares (DIR=<corrida>)"
	@echo "  make select    - Elige historias (DIR=<corrida>)"
	@echo "  make redact    - Redacta el briefing (DIR=<corrida>)"
	@echo "  make publish   - Genera el PDF (DIR=<corrida>)"
	@echo "  make getnews   - Corre el pipeline completo (DIR= para reanudar)"
	@echo "  make test-tts  - Muestra de voz con OpenRouter (scripts/tts_smoke_test.py)"
	@echo "  make label     - Etiqueta la selección de hoy ✓/✗ (DIR=<corrida>, SET='0049=deal 0012=ok')"
	@echo "  make precision - Reporte de precisión (DIR=<corrida>, o ALL=1 para todas)"

harvest:
	uv run -m src.stages.harvest $(if $(SOURCE),--sources $(SOURCE),)

cluster:
	uv run -m src.stages.cluster $(if $(DIR),--dir $(DIR),)

select:
	uv run -m src.stages.select_stories $(if $(DIR),--dir $(DIR),)

redact:
	uv run -m src.stages.redact $(if $(DIR),--dir $(DIR),)

publish:
	uv run -m src.stages.publish $(if $(DIR),--dir $(DIR),)

getnews:
	uv run python getnews.py $(if $(DIR),--dir $(DIR),)

test-tts:
	uv run python scripts/tts_smoke_test.py

# S1 — golden set / precision KPI (src/tools/label_selection.py)
label:
	uv run python -m src.tools.label_selection label $(if $(DIR),--dir $(DIR),) $(foreach s,$(SET),--set $(s))

precision:
	uv run python -m src.tools.label_selection report $(if $(ALL),--all,$(if $(DIR),--dir $(DIR),))
