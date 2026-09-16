# El Estado de las Cosas — News Briefing

Resumen diario de noticias en **PDF + audio**, generado automáticamente con IA y
entregado por email cada mañana. Junta ~20 fuentes (RSS + scraping), agrupa y
selecciona lo importante, redacta resúmenes sobrios (estilo *Financial Times
Daily Briefing*), arma un PDF, lo convierte en un guión de radio y lo locuta.

- **Web:** https://ignacio-mts.github.io/estado-de-las-cosas/
- **Horario:** pensado para entregarse a la mañana (hora de Buenos Aires, ART / UTC-3).

> El briefing está calibrado para un lector argentino: el saludo, la fecha y el
> clima siempre se calculan en hora de Buenos Aires, sin importar dónde corra el
> pipeline.

## Características

- **Fuentes configurables** por categoría (RSS con fallback a scraping web).
- **Clustering** de noticias por similitud (embeddings locales multilingües).
- **Deduplicación cross-day**: no repite historias de días anteriores.
- **Selección editorial**: prioriza consenso multi-fuente; descarta en código
  (antes del prompt) advertorials, deals/cupones, cables de prensa, patrocinados,
  afiliados y secciones de ruido (fútbol de liga, farándula, horóscopo, opinión);
  el relleno de mínimos exige cero banderas — mejor categoría corta que basura.
- **Redacción** con LLM y **audio (TTS)** con voz femenina.
- **Backends de IA intercambiables** por variables de entorno:
  - Texto (LLM): **OpenRouter** (por defecto) o **Amazon Bedrock** (Nova).
  - Voz (TTS): **OpenRouter** (Gemini TTS, por defecto) o **ElevenLabs**.
- **Autohospedable con Docker** (ideal para un NAS) o vía GitHub Actions.

## Pipeline

```mermaid
flowchart TD
    CRON["⏰ Trigger diario"]:::trigger --> HARVEST
    HARVEST["1 · harvest<br/>RSS + scraping — ~20 fuentes"]
    CLUSTER["2 · cluster<br/>Agrupa noticias similares<br/>(embeddings locales)"]
    DEDUP["2.5 · dedup<br/>Filtra repetidas vs historial"]
    SELECT["3 · select<br/>Elige las mejores historias (LLM)"]
    REDACT["4 · redact<br/>Redacta resúmenes (LLM)"]
    WEATHER["4.5 · fetch_weather<br/>Open-Meteo (sin API key)"]
    PUBLISH["5a · publish<br/>Genera PDF (WeasyPrint)"]
    WRITE_SCRIPT["5b · write_script<br/>Guión de radio (LLM)"]
    MAKE_AUDIO["6 · make_audio<br/>Síntesis de voz (TTS)"]
    PAYLOAD(["📦 PDF + MP3"]):::payload
    EMAIL["email_deliver<br/>Gmail SMTP"]:::delivery

    HARVEST --> CLUSTER --> DEDUP --> SELECT --> REDACT --> WEATHER
    WEATHER --> PUBLISH & WRITE_SCRIPT
    WRITE_SCRIPT --> MAKE_AUDIO
    PUBLISH --> PAYLOAD
    MAKE_AUDIO --> PAYLOAD
    PAYLOAD --> EMAIL

    classDef trigger fill:#f5f0e8,stroke:#999
    classDef payload fill:#fef9c3,stroke:#ca8a04,stroke-width:1.5px
    classDef delivery fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px
```

## Variables de entorno (claves)

Copiá `.env.example` a `.env` y completá. El **setup mínimo** (todo por
OpenRouter) sólo necesita `OPENROUTER_API_KEY` + las tres de Gmail.

| Variable | ¿Requerida? | Para qué | Dónde obtenerla |
|---|---|---|---|
| `OPENROUTER_API_KEY` | Sí (setup por defecto) | LLM de texto y/o TTS vía OpenRouter | https://openrouter.ai/keys |
| `GMAIL_SENDER` | Sí | Casilla Gmail remitente | Tu dirección de Gmail |
| `GMAIL_APP_PASSWORD` | Sí | App password de Gmail (requiere 2FA) | Google Account → Seguridad → Contraseñas de aplicaciones |
| `GMAIL_RECIPIENT` | Sí | Destinatario del briefing | — |
| `LLM_BACKEND` | No | `openrouter` (default) o `bedrock` | — |
| `AWS_BEARER_TOKEN_BEDROCK` | Sólo si `LLM_BACKEND=bedrock` | API key de Amazon Bedrock (Nova) | AWS Console → Bedrock → API keys |
| `BEDROCK_REGION` | No | Región de Bedrock (default `us-east-1`) | — |
| `BEDROCK_MODELS` | No | Override de la cadena de modelos (coma-separado) | — |
| `TTS_BACKEND` | No | `openrouter` (default) o `elevenlabs` | — |
| `ELEVENLABS_API_KEY` | Sólo si `TTS_BACKEND=elevenlabs` | API key de ElevenLabs | https://elevenlabs.io → Profile → API key |
| `PAGES_PAT` | No | Publicar a GitHub Pages (hoy deshabilitado) | GitHub → Fine-grained PAT |
| `LANGCHAIN_TRACING_V2` | No | Dejar en `false` | — |

> **Nunca** commitees el `.env` (está en `.gitignore`). En Docker las claves se
> inyectan en runtime vía `env_file`, no se hornean en la imagen.

### Elegir backends

- **Todo OpenRouter (más simple):** no seteés `LLM_BACKEND` ni `TTS_BACKEND`.
  Sólo `OPENROUTER_API_KEY` + Gmail.
- **Texto con más calidad (Bedrock/Nova):** `LLM_BACKEND=bedrock` +
  `AWS_BEARER_TOKEN_BEDROCK` (+ `BEDROCK_REGION`). El TTS puede seguir en
  OpenRouter.
- **Voz con ElevenLabs:** `TTS_BACKEND=elevenlabs` + `ELEVENLABS_API_KEY`
  (la voz se configura en `config.yaml > tts.elevenlabs`).

## Autohospedaje con Docker (recomendado para NAS)

Es la forma más confiable de tener el briefing a horario (sin depender del
scheduler de GitHub Actions) y sin costo de nube.

**Requisitos:** Docker + Docker Compose. Arquitectura `amd64` recomendada
(la mayoría de los NAS x86, ej. Synology/QNAP con Intel). Reservá ~2–3 GB de RAM
para la corrida (embeddings + Chromium).

```bash
git clone https://github.com/ignacio-mts/news-briefing.git
cd news-briefing
cp .env.example .env        # completá tus claves
docker compose up -d --build
```

El contenedor queda levantado y corre el pipeline **una vez por día** a la hora
`RUN_AT_UTC` (por defecto `09:30` UTC = `06:30` en Buenos Aires). Los PDFs/MP3
generados y el historial de dedup persisten en `./workspace` del host.

- **Cambiar el horario:** editá `RUN_AT_UTC` (formato `HH:MM`, en UTC) en
  `docker-compose.yml`.
- **Correr una sola vez ahora** (por ejemplo para probar, o si preferís usar el
  scheduler del NAS): `docker compose run --rm -e RUN_ONCE=true news-briefing`.
- **Ver logs:** `docker compose logs -f`.

### En Synology / QNAP

1. Instalá **Container Manager** (Synology) o **Container Station** (QNAP).
2. Cloná/subí el repo al NAS y creá el `.env` con tus claves.
3. Desde el NAS: `docker compose up -d --build` (o importá el `docker-compose.yml`
   desde la UI). Dejá el contenedor con `restart: unless-stopped` (ya viene así).
4. Alternativa sin Compose: programá una tarea diaria en el **Task Scheduler**
   del NAS que ejecute `docker compose run --rm -e RUN_ONCE=true news-briefing`.

**Deploy en un comando:** una vez clonado el repo y creado el `.env` en el NAS,
`./scripts/deploy_nas.sh` hace `git pull` + build + `up -d` (agregá `--test`
para correr un briefing al instante). Es lo que puede ejecutar por SSH un agente
local de Cursor corriendo en tu Mac, sin que tengas que hacerlo a mano.

## Sin servidor propio: Cursor Scheduled Agent

Si no querés mantener un NAS ni GitHub Actions, podés correr el briefing todos
los días en la infraestructura de Cursor con una **Automation** (Cloud Agent
programado). Usa este mismo repo: el `.cursor/environment.json` instala las
dependencias y los **Secrets** se inyectan como variables de entorno.

Pasos (una sola vez, desde tu cuenta de Cursor):

1. Cargá las claves en **Secrets** (tipo *Runtime Secret*): `AWS_BEARER_TOKEN_BEDROCK`,
   `OPENROUTER_API_KEY`, `GMAIL_SENDER`, `GMAIL_APP_PASSWORD`, `GMAIL_RECIPIENT`.
   (Los no-secretos `LLM_BACKEND`/`BEDROCK_REGION`/`TTS_BACKEND` ya los fija el
   script runner, no hace falta cargarlos.)
2. Entrá a `cursor.com/automations` → **New automation**.
3. Trigger **Scheduled** → cron `30 9 * * *` (09:30 UTC = 06:30 AR).
   Verificá en la UI la zona horaria del cron; si no es UTC, ajustá la hora.
4. Adjuntá **este repositorio** (por defecto las automations no traen repo).
5. Prompt (deterministico):
   > Ejecutá `bash scripts/run_briefing.sh` y nada más. No modifiques código ni
   > archivos. Cuando termine, reportá el código de salida.
6. Guardá y activá.

`scripts/run_briefing.sh` fija los backends de producción (Bedrock + OpenRouter
TTS) y corre el pipeline una vez. Sirve igual para el Task Scheduler de un NAS o
cualquier cron de host.

> Consideraciones: el trigger puede arrancar con **algo de retraso** (nunca
> antes de la hora). Cada corrida **consume tokens de Cloud Agent** (facturado
> al creador o al equipo según la visibilidad). Es agéntico, no un `cron` puro,
> por eso el prompt le pide correr sólo el script.

## Ejecución local (sin Docker)

Requiere [uv](https://docs.astral.sh/uv/) y `ffmpeg` + libs de Pango instaladas.

```bash
uv sync --extra local-embeddings
uv run playwright install chromium
cp .env.example .env        # completá tus claves
uv run python getnews.py
```

Reanudar desde un directorio ya harvesteado (saltea el harvest):

```bash
uv run python getnews.py --dir workspace/raw_news/AAAAMMDD-HHMMSS
```

### Stages individuales

Cada stage es un módulo ejecutable que por defecto toma el último directorio de
`workspace/raw_news/`:

```bash
uv run -m src.stages.harvest
uv run -m src.stages.cluster
uv run -m src.stages.dedup
uv run -m src.stages.select_stories
uv run -m src.stages.redact
uv run -m src.stages.fetch_weather
uv run -m src.stages.publish        # PDF
uv run -m src.stages.write_script
uv run -m src.stages.make_audio     # MP3
uv run -m src.stages.email_deliver
```

## GitHub Actions (opcional)

El repo incluye `.github/workflows/news-briefing.yml`. El **cron diario está
desactivado** (comentado) para evitar un email duplicado cuando el briefing ya
corre en el contenedor autohospedado; queda sólo el `workflow_dispatch` manual.
Cargá las claves como *repository secrets*. Si preferís correrlo desde GitHub en
vez del NAS, reactivá el bloque `schedule` en el workflow — pero recordá que los
triggers `schedule` de GitHub pueden **atrasarse varias horas** bajo carga, así
que para horario exacto conviene el Docker autohospedado.

## Configuración (`config.yaml`)

- **Fuentes** por categoría (`categories.*.feeds`) y **orden** de categorías
  (`project.category_order`).
- **Perfil del lector** (`project.reader_profile`): se inyecta en los prompts de
  redacción y guión para calibrar qué explicar y qué dar por sabido.
- **Clima** (`weather`): ubicación/coordenadas (default Buenos Aires; fuente
  [Open-Meteo](https://open-meteo.com/), sin API key).
- **TTS** (`tts`): `backend`, voz/modelo de OpenRouter y de ElevenLabs.
- **Señales de selección** (`selection`): listas deterministas que descartan o
  marcan clusters antes del LLM — secciones de URL de ruido por clase
  (`noise_sections_extra`, evaluadas sobre todos los segmentos del path),
  lista blanca de deporte excepcional (`exceptional_sports_patterns_extra`),
  categorías exentas (`noise_exempt_categories`), deals sin `% off`
  (`deal_price_patterns_extra`), títulos de servicio, cables de prensa,
  patrocinados y divulgación de afiliados. Todo opcional; los defaults viven
  en `src/core/story_signals.py`. El relleno de mínimos (`_fill_category_mins`)
  rechaza cualquier leftover con una bandera y deja la categoría corta.

## Deduplicación cross-day

El stage `dedup` compara los clusters de hoy contra el historial
(`workspace/briefing_history.jsonl`) por similitud de embeddings y descarta lo ya
publicado en días recientes. Con Docker, ese archivo persiste en el volumen
`./workspace`, así que la dedup funciona entre corridas.

## Estructura de archivos generados

Cada corrida crea `workspace/raw_news/{timestamp}/` con:

```
clusters.json
selections.json
redactions.json
weather.json               # opcional (si Open-Meteo respondió)
radio_script.txt
briefing_{timestamp}.pdf
briefing_audio_{timestamp}.mp3
```

## Documentación adicional

- [`docs/IMPROVEMENT_REVIEW.md`](docs/IMPROVEMENT_REVIEW.md) — revisión de
  arquitectura y calidad editorial, con recomendaciones priorizadas (P0/P1/P2),
  quick wins vs apuestas grandes y no-objetivos.
- [`roadmap.md`](roadmap.md) — fuentes y features pendientes.

## Contribuir

Issues y PRs son bienvenidos. Para desarrollo, seguí "Ejecución local".

## Licencia

_Pendiente de definir._ (Sugerencia: MIT para uso/rehosteo libre.)
