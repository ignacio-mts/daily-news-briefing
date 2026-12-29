# El Estado de las Cosas — News Briefing

Resumen diario de noticias en **PDF + audio**, generado automáticamente con IA y
entregado por email cada mañana. Junta 64 fuentes (RSS + scraping), agrupa y
selecciona lo importante, redacta resúmenes sobrios (estilo *Financial Times
Daily Briefing*), arma un PDF, lo convierte en un guión de radio y lo locuta.

- **Web:** https://ignacio-mts.github.io/estado-de-las-cosas/ (ejemplo del autor; esta plantilla no publica ahí)
- **Tu propio briefing:** en 5 pasos con GitHub Actions, ver [Correr tu propio briefing en GitHub Actions](#correr-tu-propio-briefing-en-github-actions).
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
  el LLM que nombra cada cluster también devuelve su **género** (deal, review,
  howto, press_release, sponsored, sports, gossip, opinion / news, paper,
  advisory…) leído de los títulos crudos, antes de "lavar" el clickbait, y los
  géneros basura con confianza alta caen antes de la selección; el relleno de
  mínimos exige cero banderas — mejor categoría corta que basura.
- **Medición**: etiquetado ✓/✗ de lo seleccionado (`labels.jsonl` junto a cada
  corrida) y KPI de precisión por origen (LLM vs relleno) y categoría, ver
  [Etiquetar la selección](#etiquetar-la-selección-golden-set-y-precisión).
- **Redacción** con LLM y **audio (TTS)** con voz femenina.
- **Backends de IA intercambiables** por variables de entorno:
  - Texto (LLM): **OpenRouter** (por defecto) o **Amazon Bedrock** (Nova).
  - Voz (TTS): **OpenRouter** (Gemini TTS, por defecto) o **ElevenLabs**.
- **Autohospedable con Docker** (ideal para un NAS) o vía GitHub Actions.

## Pipeline

```mermaid
flowchart TD
    CRON["⏰ Trigger diario"]:::trigger --> HARVEST
    HARVEST["1 · harvest<br/>RSS + scraping — 64 fuentes"]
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
| `PAGES_PAT` | No | No lo usa el pipeline. Sólo si corrés `publish_web` a mano, junto con `PAGES_REPO` y `PAGES_BASE_URL` de **tu** sitio. Si apuntan al ejemplo del autor, el stage se niega | GitHub → Settings → Developer settings → PAT con permiso de escritura en tu repo |
| `PAGES_REPO` | No | Repo Pages propio, por ejemplo `github.com/<usuario>/<repo>.git`. Sin esto no se publica nada | — |
| `PAGES_BASE_URL` | No | URL pública de ese sitio, por ejemplo `https://<usuario>.github.io/<repo>` | — |
| `LANGCHAIN_TRACING_V2` | No | Dejar en `false` | — |
| `TYPESAFE_API_KEY` | No | Decisiones cerradas con Jev (sección, género, deal/lifestyle, duplicados ambiguos, elegibilidad de la frase). Si falta o Jev falla, el briefing sigue igual | https://typesafe.ai |
| `JEV_MODEL` | No | Default `jev-1.13.0` (pin). `jev-latest` es el alias, hoy apunta a esa versión | — |

> **Nunca** commitees el `.env` (está en `.gitignore`). En Docker las claves se
> inyectan en runtime vía `env_file`, no se hornean en la imagen.

### Elegir backends

- **Todo OpenRouter (más simple):** no seteés `LLM_BACKEND` ni `TTS_BACKEND`.
  Sólo `OPENROUTER_API_KEY` + Gmail.
- **Texto con más calidad (Bedrock/Nova):** `LLM_BACKEND=bedrock` +
  `AWS_BEARER_TOKEN_BEDROCK` (+ `BEDROCK_REGION`). El TTS puede seguir en
  OpenRouter.
- **Voz con ElevenLabs:** `TTS_BACKEND=elevenlabs` + `ELEVENLABS_API_KEY`
  (la voz se configura en `tts.elevenlabs` de la config).
- **Filtro Jev (opcional):** `TYPESAFE_API_KEY` en el mismo `.env`. Jev
  (`jev-1.13.0`, o `JEV_MODEL=jev-latest`) clasifica cada historia en una
  sección, marca deals y ruido de lifestyle, y confirma duplicados
  cross-section sólo cuando el coseno queda en una banda ambigua. La frase
  del día le pregunta si el texto se puede leer en voz alta; las fechas y
  la ventana de 60 días siguen en código. Redacción, guión y TTS no pasan
  por Jev. Sin la clave, o si la llamada falla, queda el camino actual
  (LLM + señales deterministas). Cada llamada loguea `model` y tokens
  (`[jev] model=… input_tokens=… output_tokens=…`).

### Clave de Jev en el servidor (Docker)

El contenedor lee `.env` por `env_file` (no se hornea en la imagen). En el
NAS, en el checkout del repo:

```bash
# .env  — una línea, sin comillas raras ni espacios en la clave
TYPESAFE_API_KEY=ts_...
# opcional; si no está, el código manda jev-1.13.0
# JEV_MODEL=jev-1.13.0
```

Después `./scripts/deploy_nas.sh` (o `docker compose up -d --build`). No hace
falta tocar `docker-compose.yml`. Para comprobar que entró, en un briefing
tienen que aparecer líneas `[jev] model=jev-1.13.0 …` en `docker compose logs`.
Si la variable no está, esas líneas no aparecen y el filtro es el de siempre.

## Autohospedaje con Docker (recomendado para NAS)

Es la forma más confiable de tener el briefing a horario (sin depender del
scheduler de GitHub Actions) y sin costo de nube.

**Requisitos:** Docker + Docker Compose. Arquitectura `amd64` recomendada
(la mayoría de los NAS x86, ej. Synology/QNAP con Intel). Reservá ~2–3 GB de RAM
para la corrida (embeddings + Chromium).

```bash
# Tu propia copia (fork o repo creado con "Use this template"):
git clone https://github.com/<tu-usuario>/<tu-repo>.git
cd <tu-repo>

# Para probar esta plantilla tal cual, en vez de lo de arriba:
# git clone https://github.com/ignacio-mts/daily-news-briefing.git
# cd daily-news-briefing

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

1. Cargá las claves en **Secrets** (tipo *Runtime Secret*): `OPENROUTER_API_KEY`,
   `GMAIL_SENDER`, `GMAIL_APP_PASSWORD`, `GMAIL_RECIPIENT`.
   Opcional: `TYPESAFE_API_KEY` para el filtro Jev. Sin ese secret el briefing
   corre igual, con el filtro actual.
   `scripts/run_briefing.sh` deja texto y voz en OpenRouter
   (`LLM_BACKEND=openrouter`, `TTS_BACKEND=openrouter`) si no los exportás
   antes de llamarlo. Para texto con Bedrock, exportá `LLM_BACKEND=bedrock`
   y cargá también el secret `AWS_BEARER_TOKEN_BEDROCK` (y, si hace falta,
   `BEDROCK_REGION`; el default del script es `us-east-1`).
2. Entrá a `cursor.com/automations` → **New automation**.
3. Trigger **Scheduled** → cron `30 9 * * *` (09:30 UTC = 06:30 AR).
   Verificá en la UI la zona horaria del cron; si no es UTC, ajustá la hora.
4. Adjuntá **este repositorio** (por defecto las automations no traen repo).
5. Prompt (deterministico):
   > Ejecutá `bash scripts/run_briefing.sh` y nada más. No modifiques código ni
   > archivos. Cuando termine, reportá el código de salida.
6. Guardá y activá.

`scripts/run_briefing.sh` corre el pipeline una vez con esos defaults
(OpenRouter para texto y voz). Sirve igual para el Task Scheduler de un NAS o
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

## Correr tu propio briefing en GitHub Actions

La forma más simple de tener tu briefing diario **sin servidor**: GitHub corre el
pipeline y te manda el email. En repos públicos los runners estándar de GitHub
Actions no se facturan; en repos privados cuentan contra los minutos de tu plan.
Los costos de las APIs (OpenRouter) corren por tu cuenta.

1. **Creá tu copia.** Botón **Use this template** → *Create a new repository*
   (o hacé un *fork*).
2. **Habilitá Actions.** Si hiciste *fork*, entrá a la pestaña **Actions** y
   habilitá los workflows: en un fork los workflows programados arrancan
   deshabilitados. Un repo creado con *Use this template* no necesita este paso.
3. **Cargá los 4 secrets** en *Settings → Secrets and variables → Actions → New
   repository secret*:

   | Secret | Qué es | Dónde obtenerlo |
   |---|---|---|
   | `OPENROUTER_API_KEY` | LLM de texto y voz (TTS) | https://openrouter.ai/keys |
   | `GMAIL_SENDER` | Casilla Gmail que envía el briefing | Tu dirección de Gmail |
   | `GMAIL_APP_PASSWORD` | Contraseña de aplicación de esa casilla (requiere 2FA) | Google Account → Seguridad → Contraseñas de aplicaciones |
   | `GMAIL_RECIPIENT` | Quién recibe el briefing | Tu email |

   Opcional, en la pestaña *Variables*: `LLM_BACKEND` (`bedrock`), `TTS_BACKEND`
   (`elevenlabs`) y `BEDROCK_REGION`; cada backend alternativo pide su propio
   secret (ver [Elegir backends](#elegir-backends)). Hay un `.env.example`
   mínimo con las 4 variables arriba de todo.
4. **Editá la config.** Este repo trae [`config.example.yaml`](config.example.yaml)
   como configuración (si no existe `config.yaml`, se usa ese archivo). Cambiá
   la ciudad del clima, el perfil del lector, lo que te interesa por sección y
   **podá las fuentes** que no quieras (cada línea es una fuente; menos fuentes =
   corrida más rápida y más barata). Si preferís, copiala a `config.yaml`, que
   tiene prioridad.
5. **Corrélo a mano.** *Actions → News Briefing → Run workflow*. La primera
   corrida es la más lenta (instala dependencias y el navegador de Playwright;
   después quedan en caché). Si todo sale bien, el email llega en unos minutos.

A partir de ahí corre solo todos los días (el cron está en
[`.github/workflows/news-briefing.yml`](.github/workflows/news-briefing.yml),
**siempre en UTC**: por defecto 09:17 UTC = 06:17 en Buenos Aires; cambialo a tu
horario).

**Cosas que conviene saber**

- **Los crons de GitHub Actions pueden atrasarse.** Según la documentación de
  GitHub, el evento `schedule` puede atrasarse en períodos de alta carga de
  Actions (los inicios de cada hora son horas pico) y, si la carga es lo
  bastante alta, algunos jobs en cola pueden descartarse. Por eso el cron está
  en el minuto 17 y no en punto. Para un horario exacto conviene el
  [Docker autohospedado](#autohospedaje-con-docker-recomendado-para-nas).
  Los workflows programados corren sobre el último commit de la rama por defecto.
- **Pausa a los 60 días.** En repos públicos, GitHub deshabilita
  automáticamente los workflows programados cuando pasan 60 días sin actividad
  en el repositorio. Si pasa, reactivá el workflow desde *Actions → News
  Briefing → Enable workflow*. Además, en un fork los workflows programados
  arrancan deshabilitados (paso 2). Fuentes:
  [events that trigger workflows → schedule](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)
  y [disabling and enabling a workflow](https://docs.github.com/en/actions/managing-workflow-runs-and-deployments/managing-workflow-runs/disabling-and-enabling-a-workflow).
- **Sin secrets, no falla.** Si faltan secrets requeridos, la corrida programada
  se saltea con un aviso (*notice*) y no te llega un mail de falla; la corrida
  manual avisa con una advertencia qué secrets faltan.
- **Historial de deduplicación.** Se guarda en el caché de Actions (para no
  repetir historias de días anteriores). GitHub borra los cachés que no se
  usan en 7 días, así que si el briefing se pausa más de una semana, el
  historial se pierde y puede repetir alguna historia.
- **Zona horaria.** El saludo, la fecha y las carpetas del briefing se calculan
  en hora de Buenos Aires, sin importar dónde corra; sólo el clima usa tu ciudad
  (`weather` en la config).

## Configuración (`config.example.yaml`)

El pipeline lee `config.yaml` si existe y, si no, `config.example.yaml` (una
plantilla genérica y comentada con 64 fuentes). Con la variable
`NEWS_BRIEFING_CONFIG` (o la *variable* de Actions del mismo nombre) podés
apuntar a otro archivo.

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
  patrocinados y divulgación de afiliados, y el **género del naming**
  (`genre_hard_drop`: qué géneros caen antes del prompt;
  `genre_drop_min_confidence`: confianza mínima, default `0.8` — por debajo
  sólo marca `Flags: genre=…` y bloquea el relleno). Todo opcional; los
  defaults viven en `src/core/story_signals.py`. El relleno de mínimos
  (`_fill_category_mins`) rechaza cualquier leftover con una bandera (incluido
  un género negativo con cualquier confianza) y deja la categoría corta;
  entre leftovers limpios con los mismos medios, prefiere `paper` /
  `advisory` / `investigation`.

## Etiquetar la selección (golden set y precisión)

"Sigue entrando basura" no es un número. Este flujo le pone uno: cada mañana,
3–5 minutos para marcar ✓/✗ las historias que entraron al briefing, y un
reporte que dice **precisión = ✓ / etiquetadas** y, sobre todo, **por dónde
entró la basura**: si la nominó el LLM (`llm`) o la metió el relleno de
mínimos (`fill`). Con eso se decide qué tocar (prompt/género vs. bar del
relleno) y se mide si cada cambio ayudó. Las etiquetas quedan en
`workspace/raw_news/<ts>/labels.jsonl`, una línea JSON por historia, al lado
de la corrida; cada línea guarda título crudo, URL, medios, `reason`, origen
y género, así sirve aunque después se borren los artículos.

```bash
# 1) Ver qué entró hoy (última corrida): título crudo, medios, origen, género
uv run python -m src.tools.label_selection list

# 2) Etiquetar. Interactivo: Enter = ✓ · x = ✗ (pide la clase) · x deal = ✗ deal
#    · s = saltear · q = salir. Sólo pregunta las que faltan.
uv run python -m src.tools.label_selection label

#    …o sin interacción (ideal por SSH o para un agente): ID=ok | ID=junk | ID=<clase>[:nota]
uv run python -m src.tools.label_selection label --dir 20260916-063006 \
  --set 0012=ok --set 0049=deal:promo de Wired --set 0031=press_release

# 3) Precisión de la corrida, o acumulada de todas las corridas etiquetadas
uv run python -m src.tools.label_selection report
uv run python -m src.tools.label_selection report --all        # agrega --json para scripts
```

Clases de ✗ (la misma taxonomía que usan los filtros de código): `deal`,
`affiliate_review`, `press_release`, `sponsored`, `sports_routine`, `gossip`,
`service`, `opinion`, `foreign_trivia`, `stale`, `duplicate`, más
`irrelevant` (no es basura, pero no valía el minuto del lector).

El reporte muestra precisión total, por origen (`llm` / `fill`), por categoría,
✗ por clase, y qué tan bien el género del naming (S4) coincidió con la etiqueta
humana: cuántas ✗ tenían género positivo (misses del clasificador, candidatas a
regex o prompt) y cuántas historias con género negativo entraron igual.
Objetivo inicial: ≥ 90 % (≤ 2 basuras en 24). Si la mayoría de las ✗ es
`fill`, el problema es el bar del relleno; si es `llm`, el prompt/género.

**En el NAS (Docker):** el `workspace` es un volumen del host, así que se
puede etiquetar desde afuera del contenedor con el repo clonado
(`uv run python -m src.tools.label_selection …`) o adentro con
`docker compose run --rm news-briefing uv run python -m src.tools.label_selection label`.
Desde otra máquina por SSH: `ssh <tu-servidor> 'cd <directorio-del-repo> && uv run python -m src.tools.label_selection list'`
y después `label --set …` con los IDs que se vean. También hay atajos
`make label DIR=…` y `make precision`.

## Deduplicación cross-day

El stage `dedup` compara los clusters de hoy contra el historial
(`workspace/briefing_history.jsonl`) por similitud de embeddings y descarta lo ya
publicado en días recientes. Con Docker, ese archivo persiste en el volumen
`./workspace`, así que la dedup funciona entre corridas.

Dentro de una misma corrida, el clustering es por categoría, así que el mismo
hecho puede entrar como dos clusters (por ejemplo Mundo y Ciberseguridad).
Después de la selección, `enforce_selection` compara los `topic_summary` con
el mismo coseno y se queda con una sola copia, en la sección más específica
(`project.cross_section_priority` en `config.yaml`). El coseno decide los
pares claros (por encima del umbral, o bien por debajo). Si hay
`TYPESAFE_API_KEY`, Jev confirma sólo la banda ambigua justo debajo del
umbral; un fallo de Jev deja la decisión en el coseno. Si eso deja una sección
por debajo del mínimo, se rellena con el siguiente cluster que no es el mismo
hecho; si no hay otro, la sección queda corta.

## Estructura de archivos generados

Cada corrida crea `workspace/raw_news/{timestamp}/` con:

```
clusters.json              # incluye genre / genre_confidence por cluster (S4)
selections.json
redactions.json
weather.json               # opcional (si Open-Meteo respondió)
labels.jsonl               # opcional: etiquetas ✓/✗ del lector (ver "Etiquetar la selección")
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

MIT. Copyright (c) 2026 Ignacio Mieites. El texto completo está en [`LICENSE`](LICENSE).
