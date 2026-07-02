# El Estado de las Cosas — News Briefing

Resumen diario de noticias en PDF y audio, generado automáticamente con IA y publicado cada mañana.

- **Web:** https://ignacio-mts.github.io/estado-de-las-cosas/
- **Cron:** 06:30 ART (09:30 UTC), todos los días

## Pipeline

```mermaid
flowchart TD
    CRON["⏰ Cron — 06:30 ART"]:::trigger --> HARVEST

    HARVEST["1 · harvest<br/>RSS + web scraping — ~20 fuentes"]
    CLUSTER["2 · cluster<br/>Agrupa noticias similares<br/>local embeddings / LLM"]
    SELECT["3 · select<br/>Elige las mejores historias — Gemini LLM"]
    REDACT["4 · redact<br/>Redacta resúmenes — Gemini LLM"]
    WEATHER["4.5 · fetch_weather<br/>Pronóstico del día y próximos días<br/>Open-Meteo (sin API key)"]

    PUBLISH["5a · publish<br/>Genera PDF — WeasyPrint"]
    WRITE_SCRIPT["5b · write_script<br/>Escribe radio script — Gemini LLM"]
    MAKE_AUDIO["6 · make_audio<br/>Síntesis de voz — Gemini TTS"]

    PAYLOAD(["📦 payload<br/>PDF + MP3"]):::payload

    EMAIL["email_deliver<br/>Gmail SMTP"]:::delivery
    WEB["publish_web<br/>GitHub Pages"]:::delivery
    TWITTER["twitter<br/>próximamente..."]:::future

    DEDUP["2.5 · dedup<br/>Filtra noticias repetidas<br/>embedding similarity vs historial"]

    HARVEST --> CLUSTER --> DEDUP --> SELECT --> REDACT --> WEATHER
    WEATHER --> PUBLISH & WRITE_SCRIPT
    WRITE_SCRIPT --> MAKE_AUDIO
    PUBLISH --> PAYLOAD
    MAKE_AUDIO --> PAYLOAD
    PAYLOAD --> EMAIL & WEB & TWITTER

    classDef trigger fill:#f5f0e8,stroke:#999
    classDef parallel fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px
    classDef sequential fill:#fff,stroke:#555
    classDef payload fill:#fef9c3,stroke:#ca8a04,stroke-width:1.5px
    classDef delivery fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px
    classDef future fill:#f4f4f5,stroke:#a1a1aa,stroke-dasharray:5 5

    class PUBLISH,WRITE_SCRIPT parallel
    class HARVEST,CLUSTER,DEDUP,SELECT,REDACT,WEATHER,MAKE_AUDIO sequential
```

Los nodos azules (5a y 5b) corren en paralelo. Los nodos verdes (delivery) también corren en paralelo a partir del payload.

## Setup

```bash
uv sync --extra local-embeddings
```

Requiere `ffmpeg` instalado en el sistema.

## Variables de entorno

Crear un archivo `.env` en la raíz:

```env
GOOGLE_API_KEY=...        # Gemini API (LLM + TTS)
OPENAI_API_KEY=...        # OpenAI API — fallback automático si Gemini falla
GMAIL_SENDER=...          # Dirección Gmail remitente
GMAIL_APP_PASSWORD=...    # App password de Gmail
GMAIL_RECIPIENT=...       # Destinatario del email
PAGES_PAT=...             # GitHub PAT con acceso a estado-de-las-cosas
```

## Agregar un nuevo stage con LLM

Todos los stages que usan LLM deben pasar por `ProviderPool` para tener fallback automático a OpenAI cuando Gemini alcanza su límite de RPM o su cuota diaria.

```python
from src.core.provider_pool import build_provider_pool

class MiNuevoStage:
    def __init__(self):
        # Gemini como primario, OpenAI como fallback automático
        self._pool = build_provider_pool(gemini_model="gemini-flash-latest")

    def run(self, data):
        prompt = ChatPromptTemplate.from_messages([...])
        parser = PydanticOutputParser(pydantic_object=MiModelo)
        invoke_input = {...}

        return self._pool.invoke(
            lambda p: (prompt | p.llm | parser).invoke(invoke_input),
            error_prefix="Mi stage: ",
        )
```

El pool maneja automáticamente:
- **Rotación instantánea**: al primer error 429 o `RESOURCE_EXHAUSTED`, pasa al siguiente provider sin reintentar.
- **Recuperación RPM**: si todos los providers están agotados, espera 60 segundos (contados desde la *última* falla) y reintenta la rotación completa.
- **Falla definitiva**: si todos los providers siguen fallando después de N ciclos de recuperación (N = cantidad de providers), lanza excepción → se envía email de notificación de fallo.
- **Thread-safe**: funciona correctamente con múltiples workers en paralelo.

## Uso

### Pipeline completo

```bash
uv run getnews.py
```

### Reanudar desde un directorio existente (saltea harvest)

```bash
uv run getnews.py --dir workspace/raw_news/20260317-093446
```

### Stages individuales

Cada stage es un módulo ejecutable independiente que por defecto toma el último directorio de `workspace/raw_news/`:

```bash
uv run -m src.stages.harvest
uv run -m src.stages.cluster
uv run -m src.stages.dedup           # filtra duplicados vs historial
uv run -m src.stages.select_stories
uv run -m src.stages.redact
uv run -m src.stages.fetch_weather   # pronóstico Open-Meteo (no requiere API key)
uv run -m src.stages.publish         # genera PDF
uv run -m src.stages.write_script    # genera radio_script.txt
uv run -m src.stages.make_audio      # genera MP3 (requiere radio_script.txt)
uv run -m src.stages.email_deliver
uv run -m src.stages.publish_web
```

## Deduplicación cross-day

El stage `dedup` compara los clusters de hoy contra un historial de briefings anteriores usando cosine similarity de embeddings (`paraphrase-multilingual-MiniLM-L12-v2`). Los clusters con similarity >= 0.85 contra cualquier story publicada en los últimos 14 días se eliminan antes de la selección.

El historial se persiste en `workspace/briefing_history.jsonl` y se cachea entre corridas de GitHub Actions via `actions/cache`. Si el cache se pierde (primer run, evicción), el pipeline corre sin dedup y regenera el historial.

## Configuración

`config.yaml` controla fuentes RSS/web por categoría, el modelo TTS, la voz, y el orden de categorías en el briefing.

### Perfil del lector

`config.yaml > project.reader_profile` describe para quién se redacta el briefing. Se inyecta en el prompt de redacción (`redact`) y en el del guión de radio (`write_script`) para calibrar qué dar por sabido y qué explicar — por ejemplo, no glosar qué es Nvidia o un LLM para un lector técnico. Editá ese texto para cambiar el nivel de detalle sin tocar código; si lo dejás vacío, se usa un default neutro ("oyente informado, sin explicar lo obvio").

El saludo, la fecha y la hora del audio son deterministas: los arma el código (`_build_intro_line`) y se anteponen una sola vez al guión. El LLM tiene prohibido escribir su propio saludo, y un guardarraíl (`_strip_leading_greeting`) elimina cualquiera que emita igual, para que nunca se escuche dos veces.

### Clima

El bloque de clima se incluye al inicio del PDF y del audio (justo después del saludo). Por defecto usa Buenos Aires; cambialo desde `config.yaml > weather`:

```yaml
weather:
  location_name: "Buenos Aires"
  latitude: -34.6037
  longitude: -58.3816
  timezone: "America/Argentina/Buenos_Aires"
  forecast_days: 4   # hoy + 3 días siguientes
```

La fuente es [Open-Meteo](https://open-meteo.com/): gratis, sin API key, unidades métricas (°C, mm, km/h). Si la API falla, el briefing se genera sin clima — no rompe el pipeline.

## Estructura de archivos generados

Cada run genera un directorio `workspace/raw_news/{timestamp}/` con:

```
clusters.json
selections.json
redactions.json
weather.json            # pronóstico del día (opcional, si Open-Meteo respondió)
radio_script.txt
briefing_{timestamp}.pdf
briefing_audio_{timestamp}.mp3
```
