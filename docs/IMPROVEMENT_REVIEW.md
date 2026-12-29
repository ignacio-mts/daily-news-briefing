# Revisión de arquitectura y calidad de producto

**Plantilla pública:** este repositorio. **Revisión original:** escrita sobre el repo de trabajo del autor (`ignacio-mts/news-briefing`, privado), `main @ d7cabaa` (post PR #18), 2026-09-16. Ese repo no hace falta para correr el briefing; los SHA citados pueden no estar en esta copia.

Este documento es una revisión de arquitectura y de calidad editorial orientada a un solo objetivo: que el briefing diario sirva mejor a su lector. No implementa nada; propone. Cada recomendación tiene problema, por qué duele al objetivo, cambio concreto, esfuerzo (S/M/L) y riesgos. Los hallazgos de código fueron verificados con *probes* reproducibles (Anexo A) contra el código real, no por lectura sola.

**Foco principal: la sección 4 (calidad de selección editorial).** Es lo que el lector marcó como lo que más le importa: siguen entrando historias poco relevantes y piezas tipo publicidad/promo. Las secciones 5 en adelante cubren el resto (cupos, duración, ops, TTS, deuda) y sólo importan acá en la medida en que cambian qué historias entran.

Convenciones de esfuerzo: **S** = un archivo o config, sin cambio de contrato entre stages · **M** = varios módulos o un stage nuevo, con tests · **L** = cambia el contrato entre stages o el prompt de selección de punta a punta.

---

## 1. Objetivo y arquitectura actual

### 1.1 El objetivo, en una frase

Un briefing radial diario de **~10 minutos** en español rioplatense para un ingeniero de software técnicamente sofisticado, que prioriza **papers científicos, ciberseguridad y sustancia tecnológica**, con menos ruido local argentino, **sin fútbol de liga** y **sin ofertas/promos de consumo**. Las categorías se mantienen separadas (`argentina` ≠ `world_news`) y cada categoría debería tener algo cuando hay clusters dignos.

Dos consecuencias de ese enunciado que atraviesan todo el documento:

1. **"10 minutos" es un presupuesto de palabras, no de historias.** Hoy el sistema controla cantidad de historias (24) y párrafos por historia (2). La duración es una consecuencia indirecta y nadie la mide.
2. **"Prioriza STEM" es una regla de asignación de cupos bajo presión.** En días gordos alguien pierde cupo; hoy pierden primero las categorías STEM (ver R1).

### 1.2 Arquitectura (dónde vive cada decisión)

```
harvest ─► cluster ─► dedup ─► select ─► redact ─► fetch_weather ─► publish (PDF)
  │           │          │        │         │                        └► write_script ─► make_audio ─► email_deliver
  │           │          │        │         └ 1 LLM call por historia (contexto: hasta 15k chars × N artículos)
  │           │          │        └ 1 LLM call global con TODOS los clusters + enforce_selection (determinista)
  │           │          └ embeddings vs briefing_history.jsonl (solo lo *seleccionado* en 14 días)
  │           └ agglomerative por categoría (MiniLM, umbral 0.40) + naming LLM por lotes de 20
  └ 64 fuentes: 52 RSS, 9 web-only (Playwright + LLM para extraer links), 3 RSS con fallback web
```

| Decisión editorial | Dónde vive | Determinista |
|---|---|---|
| Qué es basura (publinota, deals, cupones) | `story_signals.py` (regex de título/URL/sección/host) | Sí |
| Trivia doméstica extranjera | `story_signals.is_low_consequence_foreign_trivia` → `Flags: low_consequence` | Sí (anotación) |
| Ranking dentro de la categoría | Prompt de selección (`SELECTION_USER_PROMPT`) | No |
| Categoría de una historia | `selection_limits._relabel_from_harvest` (categoría del feed, mayoría) | Sí (pisa al LLM) |
| Cupos min/max, techo global, orden de recorte | `config.yaml > project` + `selection_limits.enforce_selection` | Sí |
| Relleno de mínimos | `_fill_category_mins` (leftovers por `(outlets, artículos)`) | Sí |
| Densidad (2 párrafos, 70–90 palabras) | Prompts de `llm_editor` y `radio_script_writer` + `cap_*_paragraphs` | Mixto |
| Encabezados de sección, saludo, cierre | Código (`assemble_radio_script`) | Sí |
| Duración final | Nadie | — |

**Punto clave de arquitectura:** el pipeline ya migró (bien) de "confiar en el prompt" a "el prompt propone, el código dispone" (PR #15, #17, #18). Casi todas las recomendaciones de este documento siguen esa dirección: mover decisiones al código determinista, dejarle al LLM solo lo que el código no puede juzgar (sustancia, novedad, redacción).

### 1.3 Decisiones recientes que este documento no propone revertir

- `global_max_stories: 24`; min 2 / max 4 por categoría (5 en `technology`, `ciberseguridad`, `science`).
- Máximo 2 párrafos cortos por historia (~70–90 palabras) en redacción y guión.
- Encabezados de categoría deterministas en el audio; saludo/fecha/clima/cierre propiedad del código.
- HARD REJECT de fútbol de liga, trivia doméstica extranjera y deals/promos de consumo (incluido el relleno de mínimos).
- `reader_profile` asume sofisticación técnica (sin glosas tipo "Nvidia, la empresa que…").
- Backends: Bedrock (Nova) para texto, OpenRouter (Gemini TTS, voz Aoede) para voz; Docker en un servidor propio (NAS) vía `deploy_nas.sh`.

---

## 2. Qué está funcionando bien

- **Separación de stages con estado en disco.** Cada stage lee/escribe JSON en `workspace/raw_news/<ts>/`, se puede correr solo (`uv run -m src.stages.<stage> --dir …`). Esto hizo posible el triage de los incidentes de PR #14, #15 y #18 leyendo `clusters.json`/`selections.json` reales. Es la base sobre la que se puede construir un harness de evaluación (R10).
- **`enforce_selection` como fuente de verdad post-LLM.** Dedupe por `cluster_id`, relabel por feed, cap, fill, trim: todo determinista y con tests. La decisión de "el prompt solo falló" (44 historias `argentina`) fue la correcta.
- **Señales de procedencia sin LLM.** `Outlets(N)`, secciones de URL, hosts, slugs y patrones de título de alta precisión. Cada incidente agregó un test que reproduce el harvest real (`test_enforce_min_does_not_fill_wired_rover_promo_harvest_0049`). Es la forma correcta de aprender de producción.
- **Resiliencia de proveedores.** `ProviderPool` con circuit breaker, rotación y recuperación; `recommended_max_workers` dimensiona la concurrencia a la cuota de OpenRouter (PR #5 atacó las corridas de 40–70 min que aparecían en días con throttling). TTS con fallback ElevenLabs → OpenRouter y clasificación correcta de cuota agotada.
- **Post-proceso defensivo del guión.** `_strip_leading_greeting`, `_strip_category_headers`, `_strip_outro`, `cap_category_story_paragraphs`: el guión no depende de que el LLM obedezca.
- **Ops sensata para un NAS.** Imagen `uv` con deps de sistema mínimas, `restart: unless-stopped`, `.env` fuera de la imagen y del build context, `workspace` como volumen, deploy en un comando. Notificación por email cuando falla un stage.
- **Documentación honesta.** README y docstrings dicen qué falló y por qué se decidió algo (`selection_limits.py` es un buen ejemplo).

---

## 3. Diagnóstico transversal

Cinco hallazgos explican la mayoría de los problemas de calidad y de duración. Las recomendaciones de las secciones 4 y 5 los atacan uno por uno; el diagnóstico específico de *por qué sigue entrando basura* está en 4.1.

| # | Hallazgo | Verificado |
|---|---|---|
| D1 | **El orden de recorte invierte la prioridad STEM.** `category_order` cumple dos funciones: orden hablado y prioridad de recorte (`_trim_order` recorre `reversed(category_order)`). En un día gordo el resultado es `argentina=4, world_news=4, investigacion=4, technology=4, ciberseguridad=2, science=2, business=2, actividades=2`: STEM 8/24 (33%), Argentina+Mundo+Investigación 12/24. | Probe 3, Anexo A |
| D2 | **Toda la observabilidad existente está silenciada.** `src/stages/harvest.py` hace `logging.basicConfig(level=logging.ERROR)` a nivel módulo; `getnews.py` lo importa primero. Los `logger.info`/`warning` de `selection_limits` (fill, trim), `story_signals`, `dedup`/`history` (duplicados con score) y `llm_cluster_maker` (advertorial dropped) **nunca se emiten** en la corrida real. Solo sobrevive lo que va por `console.print`, y eso muere en `docker logs`. | Probe 1 |
| D3 | **El prompt de selección penaliza estructuralmente el contenido prioritario.** "Treat single-outlet items (Outlets(1)) with strong skepticism" es correcto para `argentina`/`world_news`, pero un paper de Nature, un advisory de CISA, una exclusiva de Krebs o una investigación de ICIJ son **por naturaleza `Outlets(1)`**: son fuente primaria. Además los `interests` de `ciberseguridad` (386 chars) y `science` (430) son 4× más cortos que los de `argentina` (1759): las categorías prioritarias son las que menos criterio editorial reciben. | Lectura de código + conteo |
| D4 | **La duración no se mide ni se controla.** No hay conteo de palabras del guión, ni `ffprobe` del MP3, ni presupuesto. El techo teórico actual (24 × 90 palabras + intro/clima/encabezados ≈ 2.300 palabras) a 150–170 ppm son **13–15 minutos**, no 10. Los días típicos probablemente rondan 10–12, pero nadie lo sabe. | Aritmética sobre config |
| D5 | **La higiene de fuentes se hace río abajo con regex, cuando podría hacerse río arriba con feeds de sección.** Wired, The Verge, Nature, Yahoo Finance, Investing.com, Al Jazeera `all.xml` son *firehoses*. Cada item basura cuesta un fetch de HTML, un embedding, tokens de naming y espacio en el prompt de selección, y cada nueva variante (Rover, Visible…) exige otro regex. | Inventario, Anexo B |

Dos hallazgos de código menores pero con impacto real en el triage:

- **D6 — IDs de artículo frágiles.** `load_all_articles` asigna `temp_id` por orden de `os.walk` (no ordenado) y `weather.json` no está en `ignore_files`. Al correr `select`/`redact --dir` sobre una corrida ya terminada, `weather.json` entra como "artículo" con `temp_id=1` y **todos los `article_ids` de `clusters.json` quedan corridos en uno** (Probe 2). Es exactamente el flujo que se usa para investigar incidentes.
- **D7 — El chunker de TTS confunde papers con encabezados.** `_split_into_chunks` detecta encabezados por longitud (≤100 chars). Un paper redactado como manda la regla de densidad ("una sola oración") genera titular ≤100 + cuerpo ≤100 → ambos se tratan como encabezados: llamada TTS propia cada uno y 500 ms de silencio detrás (Probe 4). Más llamadas, ritmo raro justo en el contenido prioritario.

---

## 4. Calidad de selección editorial (foco principal)

Pregunta que responde esta sección: **¿por qué siguen entrando historias irrelevantes o con olor a publicidad, y qué mecanismos concretos suben la precisión de la selección?** Las recomendaciones se numeran `S1…S15` para no pisar las `R` de la sección 5; donde una `R` ya existía y era de selección, acá se amplía y en la sección 5 queda un puntero.

### 4.1 Cómo se decide hoy qué entra (el embudo real)

```
artículos (64 feeds, ~24 h)
  └► clusters por categoría (embeddings) ─► naming LLM: 1 oración "sin clickbait" por cluster
        └► story_signals: hard-drop SOLO si TODOS los artículos son advertorial/deal (regex de título/URL/sección/host/slug); el fill usa la versión estricta any_advertorial (PR #18)
              └► prompt de selección: 1 línea por cluster = ClusterID | Outlets(N) | Sections | Flags | Topic (esa oración)
                    └► LLM nomina hasta 24, con `reason` (sin score)
                          └► enforce_selection: relabel por feed ─► cap ─► FILL mins con leftovers (sin bar positivo) ─► trim
```

Quién decide qué, hoy:

| Clase de ruido | Señal determinista hoy | Lo que ve el LLM | Quién carga con el rechazo |
|---|---|---|---|
| Deals con `% off`, cupones, promo codes, Wirecutter, `/good-deals/` | Sí (PR #9, #18) | — (ya descartado) | Código |
| Deals sin `%` ("drops to lowest price", "on sale for $199", "12 cuotas sin interés") | **No** | Una oración, posiblemente ya "lavada" | 100% prompt |
| Reviews / guías de compra con afiliados, CNBC Select, HackerNoon patrocinado | **No** (salvo título con "buying guide"/"wirecutter") | Una oración | 100% prompt |
| Comunicados de prensa (PRNewswire / GlobeNewswire / Business Wire vía Yahoo Finance) | **No** | Una oración que suena a noticia | 100% prompt |
| Fútbol de liga, deportes de rutina | **No** | Una oración | 100% prompt |
| Farándula, reality, horóscopo, recetas | **No** | Una oración | 100% prompt |
| Periodismo de servicio ("cuándo cobro", "todo lo que tenés que saber", "explained") | **No** | Una oración | 100% prompt |
| Opinión / columnas (`/commentisfree/`, `/opinion/`) | **No** | Una oración | 100% prompt |
| Sueldo de funcionario extranjero | Sí (`Flags: low_consequence`, PR #14) | Bandera | Prompt con ayuda |
| Rondas seed de startups irrelevantes | **No**, y `interests` las *invita* ("M&A o funding de startups… aunque la empresa sea de consumo") | Una oración | Nadie |

**Probe 5 (Anexo A):** de 16 casos realistas de basura (títulos y URLs plausibles de las fuentes configuradas), **15 llegan al selector sin ninguna bandera**. Y las secciones de URL que delatan al ruido ya se extraen (`deportes`, `football`, `teleshow`, `horoscopo`, `commentisfree`, `select`) pero no están en ninguna lista: el dato está, la regla no.

Diagnóstico específico:

- **E1 — El prompt carga con casi todo el rechazo, y el prompt es la herramienta menos confiable del pipeline.** Ya se demostró dos veces (44×`argentina`, Rover) que las reglas en prosa no alcanzan; la respuesta fue mover cupos y deals a código. Deportes, farándula, servicio, opinión, wires y afiliados siguen en prosa.
- **E2 — El LLM decide con una oración escrita por otro LLM al que se le pidió "quitar el clickbait".** `topic_summary` neutraliza justo las marcas de género que el selector necesita: de "Get 20% off Rover" un naming razonable produce algo como "Rover expands its 2026 referral program with new discounts for pet owners", y esa oración no dispara ninguna bandera (Probe 5, ruta *topic-only*). En la línea del cluster no van títulos crudos, ni fecha, ni tipo de fuente, ni cantidad de artículos.
- **E3 — No existe ningún score de relevancia.** `SelectedStory` tiene `cluster_id`, `category`, `reason`. Las únicas palancas son cupos (min/max/global). El prompt dice "target at least {min}" y "do not pad with junk": dos instrucciones en tensión que el modelo resuelve llenando. Una categoría con una historia excelente y tres mediocres entrega cuatro.
- **E4 — El relleno de mínimos no tiene bar positivo.** `cluster_is_worthy_fill` sólo excluye advertorial/`low_consequence`; el score `(outlets, artículos)` en categorías single-source (ciencia, ciber, investigación) degenera en "el primero de la lista".
- **E5 — Consenso mal contado y penalización a la fuente primaria.** `Outlets(N)` se cuenta dentro de la categoría (BBC + Clarín + CNBC sobre el mismo hecho = tres clusters de `Outlets(1)`), y el prompt trata `Outlets(1)` con "strong skepticism", que es exactamente lo que son un paper, un advisory de CISA o una exclusiva de Krebs.
- **E6 — No hay medición.** Sin golden set ni KPI de precisión, cada incidente es una anécdota y cada cambio de prompt se valida con el briefing de mañana.
- **E7 — Algunas fuentes son ruido por construcción.** Infobae/Clarín/Página/12 entran por *homepage* (Playwright + LLM), que incluye show y deportes; Yahoo Finance RSS mezcla wires de prensa; HackerNoon publica posts patrocinados; The Verge/Wired van por feed general.

### 4.2 Recomendaciones de selección

#### P0 — Suben precisión de inmediato, esfuerzo bajo, medibles

##### S1 · Golden set diario + KPI de precisión (antes de tocar nada más)

- **Esfuerzo:** S (herramienta) + hábito de 3–5 min/día
- **Problema:** E6. No hay número. "Sigue entrando basura" es cierto pero no cuantificado ni clasificado; sin eso no se puede saber si S2–S6 mejoran o empeoran.
- **Por qué duele:** cada cambio de prompt hoy es un experimento en producción con n=1 (el briefing de mañana). Y las causas se mezclan: ¿entró por el LLM, por el fill, por lavado del naming, por un feed?
- **Cambio propuesto:**
  1. `scripts/label_selection.py <ts>` (corre contra el servidor vía SSH, o directamente en el servidor): lista las N historias seleccionadas del día con título crudo, fuente(s), URL, `reason` y **origen** (`llm` / `fill`), y pide por cada una `✓` o `✗ <clase>` con la taxonomía de S2 (`deal`, `affiliate`, `press_release`, `sports`, `gossip`, `service`, `opinion`, `foreign_trivia`, `irrelevant`, `duplicate`, `stale`). Escribe `tests/fixtures/harvests/<ts>/labels.yaml` junto con `clusters.json` y `articles_meta.json` (título/URL/fuente/summary corto; sin `content_full`).
  2. KPI: **precisión = ✓ / seleccionadas**, por día y por categoría, con desglose por clase de ✗ y por origen. Objetivo inicial: ≥ 90% (≤ 2 basuras de 24). Segundo KPI: **basura por origen** (si el fill aporta la mayoría de ✗, S3 es la prioridad; si es el LLM, S4/S6).
  3. `scripts/eval_selection.py` corre la parte determinista (signals, drops, fill, trim) sobre los fixtures y reporta cuántas ✗ etiquetadas *habrían* sido descartadas por código con cada cambio propuesto. Con `--llm` repite la selección real para medir el prompt.
  4. Workflow de `pytest` en PRs (hoy no existe) que incluye los fixtures como tests de regresión, en lugar de dicts inline como el de PR #18.
- **Riesgos:** etiquetas subjetivas: que las ponga el lector, pocas por día. Los fixtures contienen `summary` de terceros: cortos y en repo privado.
- **Referencias:** `selections.json` (`reason` ya distingue "Category min fill"), `tests/test_story_selection.py::test_enforce_min_does_not_fill_wired_rover_promo_harvest_0049` (el molde de test que se generaliza).

##### S2 · Una taxonomía de rechazo, y secciones de ruido descartadas por código

- **Esfuerzo:** S
- **Problema:** E1 + Probe 5. Las secciones de URL de los medios argentinos y anglos son limpias y estables (`/deportes/`, `/teleshow/`, `/show/`, `/espectaculos/`, `/fama/`, `/horoscopo/`, `/recetas/`, `/lifestyle/`, `/commentisfree/`, `/opinion/`, `/football/`, `/sport/`, `cnbc.com/select/`), `url_section` ya las extrae, y hoy sólo se usan las de advertorial. Además `url_section` devuelve sólo el **primer** segmento: `perfil.com/noticias/deportes/…` da `noticias`.
- **Por qué duele:** es el ruido argentino y deportivo que el lector pidió eliminar, y hoy depende de que el LLM lo infiera de una oración. Con sección, el descarte es determinista, gratis y previo al prompt (menos tokens, menos distracción).
- **Cambio propuesto:**
  1. Una **taxonomía única** de rechazo en `story_signals.py` (constantes + docstring): `deal`, `affiliate_review`, `press_release`, `sponsored`, `sports_routine`, `gossip`, `service`, `opinion`, `foreign_trivia`, `stale`, `duplicate`. La misma lista se usa en: secciones (acá), género del naming (S4), prompt de selección (S9), crítico (S6) y etiquetas del golden set (S1). Hoy el fútbol está escrito tres veces en el prompt y de forma distinta en cada `interests`.
  2. `DEFAULT_NOISE_SECTIONS` por clase, evaluadas sobre **todos** los segmentos del path (no sólo el primero) y con reglas por host donde hace falta (`cnbc.com` + `select`; `hackernoon.com` + marcador de patrocinio). Hard-drop de `sports_routine`, `gossip`, `service` (horóscopo/recetas), `opinion`, `affiliate`; anotación (`Flags:`) para el resto.
  3. **Lista blanca para deporte excepcional** antes del hard-drop: título/summary con `Mundial|World Cup|final de la (Libertadores|Champions)|Selección argentina|Juegos Olímpicos|Grand Slam|campeonato del mundo`. Si no matchea, cae. Es la única forma de cumplir "cero fútbol de liga" sin depender del prompt.
  4. Cada descarte queda en `run_report` con su clase (R2), para que S1 pueda medir falsos positivos.
- **Riesgos:** un medio que use `/deportes/` para un hito real (final de Libertadores) pasa por la lista blanca; una nota de política en `/lifestyle/` (raro) se pierde. Ambos medibles con S1. `opinion` puede contener análisis útil: por diseño el producto pide hechos, no opinión.
- **Referencias:** `story_signals.url_section`, `DEFAULT_ADVERTORIAL_SECTIONS`, `is_advertorial`; Probe 5 (columna `section`).

##### S3 · No rellenar mínimos con leftovers flojos: mejor categoría corta que basura

- **Esfuerzo:** S (bar) → M (bench)
- **Problema:** E3 + E4. El fill es el camino por el que entró Rover (PR #18) y, por construcción, es el de menor calidad: elige entre lo que el LLM **no** eligió, sin criterio positivo.
- **Por qué duele:** el piso 2 existe para que cada categoría tenga sustancia; hoy garantiza cantidad, no sustancia. En ciencia y ciber (single-source) el relleno es aleatorio.
- **Cambio propuesto:**
  1. *Hoy (S):* bar positivo en `cluster_is_worthy_fill`: entra sólo si `source_count ≥ 2` **o** la fuente es `tier: primary` (S11) **o** el género del naming es `paper|advisory|investigation` (S4). Si no hay candidatos, la categoría queda con 1 (o 0) y se loguea `fill_skipped: no worthy leftovers`. Esto es literal: mejor corta que basura.
  2. *Después (M):* el selector devuelve, en la misma llamada, un `bench` por categoría (hasta 2 suplentes rankeados que juzgó dignos pero no entraron al cupo). `_fill_category_mins` rellena **sólo desde el bench**; el score determinista queda como último recurso y con el bar del punto 1.
  3. Ajustar el prompt: reemplazar "Target at least {min} per category when worthy clusters exist" por "the minimum is a floor the code applies only to stories you rate ≥ threshold; never lower your bar to reach it" (ver S8 para el score).
- **Riesgos:** algunas mañanas `science` o `investigacion` salen con una historia. Es la decisión de producto pedida; se mide con S1 cuántas veces pasa y si S10 (fuentes) lo compensa.
- **Referencias:** `selection_limits.cluster_is_worthy_fill`, `_fill_category_mins`, `SELECTION_USER_PROMPT` ("Target at least {min_per_category}").

##### S4 · Clasificar el género en la misma llamada de naming (antes de que se lave)

- **Esfuerzo:** S–M · **Costo LLM:** ~0 (misma llamada, un campo más)
- **Problema:** E2. `_get_batch_cluster_summaries` es el **único** punto del pipeline donde un LLM ve los títulos y resúmenes crudos de cada cluster, y se le pide justamente que borre las marcas de género. Después, nadie las recupera.
- **Por qué duele:** un deal, una review, un tutorial o una crónica de partido se convierten en "noticia" al pasar por el naming, y el selector no tiene cómo saberlo. Es el mecanismo por el que PR #18 tuvo que agregar más regex: el regex intenta detectar lo que el naming ya sabía.
- **Cambio propuesto:**
  1. `ClusterSummaryItem` suma `genre: Literal["news", "paper", "advisory", "investigation", "analysis", "opinion", "deal", "review", "howto", "press_release", "sponsored", "sports", "gossip", "event", "other"]` (la taxonomía de S2 más los géneros positivos) y opcionalmente `consumer_promo: bool`.
  2. Prompt del naming: "Also classify the genre. A deal/coupon/price-drop/promo-code post is `deal` even if phrased as news; a product test or 'best X' list is `review`; a wire-service corporate announcement is `press_release`; a league match report or transfer rumor is `sports`."
  3. `iter_selection_cluster_lines`: hard-drop `deal|review|howto|sponsored|gossip|press_release` (con `press_release` exceptuado cuando `Outlets ≥ 2` de medios no-wire), hard-drop `sports` salvo lista blanca de S2, anotación `Flags: genre=opinion|analysis` para el resto. `paper|advisory|investigation` habilitan el bar de S3 y la exención de S11.
  4. El género persiste en `clusters.json`, así S1 puede medir la precisión del clasificador (género vs etiqueta humana).
- **Riesgos:** Nova Lite/Qwen pueden confundir `analysis` con `opinion`; por eso esas dos sólo anotan. Un `deal` mal clasificado como `news` pasa (igual que hoy); uno bueno clasificado como `deal` se pierde: medir con S1. Si un lote de naming falla, el fallback a título deja `genre=other` (comportamiento actual).
- **Referencias:** `llm_cluster_maker._get_batch_cluster_summaries`, `ClusterSummaryItem`, `iter_selection_cluster_lines`.

##### S5 · Detección de advertorial/deal/afiliados más allá de Rover

- **Esfuerzo:** S
- **Problema:** Probe 5: los deals sin `%`, los afiliados, los wires de prensa y los patrocinados pasan. `is_advertorial` mira título, `summary[:240]`, sección, host y slug; **no** mira `content_full` ni `author`, que es donde viven las señales más precisas.
- **Por qué duele:** es exactamente la clase "advertisement" que el lector sigue viendo. Cada variante nueva hoy exige un PR con un regex de título.
- **Cambio propuesto (todo alta precisión, todo con test de falso positivo):**
  1. **Títulos de deal sin porcentaje** (EN): `\b(drops?|dropped|falls?|fell|down) to \$`, `\bat (an? )?(all-time|record|new) low\b`, `\blowest price\b`, `\bon sale\b`, `\bfor (just|only) \$\d`, `\bnow \$\d+`, `\bpre-?orders? (are )?(open|live)\b`, `\bbundle\b` + `\$`, `\bgets? a (rare|big|massive) discount\b`, `\bbest .{0,30}\b(you can buy|to buy|under \$)`. (ES): `cuotas sin inter[ée]s`, `\bhot sale\b`, `\brebaja(s)?\b`, `\bliquidaci[oó]n\b`, `promo(ci[oó]n)? bancaria`, `beneficios? con tarjeta`, `\bm[aá]s barat[oa]s?\b` + `\$`. El "$X off" ya existe; esto cierra la familia. Excluir contextos macro ("tasa", "bono", "acción/acciones", "dólar") como ya se hace con "tasa de descuento".
  2. **Divulgación de afiliados en `content_full`** (primeros y últimos 600 chars): "may earn a commission", "affiliate commission", "we may earn", "independently selected", "ganamos una comisión", "enlaces de afiliados". Como **bandera** (`Flags: affiliate_disclosure`), no drop: The Verge la pone también en notas normales con links a productos. Drop cuando afiliado **y** (precio en título **o** género `review|deal` de S4).
  3. **Wires de prensa en `content_full[:500]`**: `/PRNewswire/`, `GLOBE NEWSWIRE`, `BUSINESS WIRE`, `ACCESSWIRE`, `Newsfile Corp`, `EIN Presswire`, `(Marketwired)` → `press_release`, hard-drop en `business`/`technology` salvo `Outlets ≥ 2` no-wire. Yahoo Finance RSS es el vector principal.
  4. **Patrocinados por marcador editorial**: HackerNoon "Business Blogging Program" / "This story was distributed as a release"; Fortune "Paid content" / "Brand Studio"; Quartz "Sponsor content"; `author` con `Sponsored|Brand Studio|Partner|Commerce|Deals Team` → `sponsored`, hard-drop.
  5. **Hosts/paths comerciales**: `cnbc.com/select/`, `engadget.com/deals/`, `theverge.com/good-deals/` (sección ya cubierta), `wired.com/gallery/` (galerías de gear), `wired.com/story/best-`/`…-deals?-`, `techradar`/`tomsguide`/`cnet.com/deals` si alguna vez entran vía HN.
  6. **Periodismo de servicio por título** (los dos casos de Probe 5 tienen sección neutra: `economia`, `apple`): (ES) `^cu[aá]ndo (cobro|se paga|cierra|abre)`, `calendario de pagos?`, `todo lo que (ten[eé]s|hay) que saber`, `paso a paso`, `^c[oó]mo (hacer|sacar|tramitar|inscribirse|anotarse|consultar)`, `^qu[eé] (se sabe|pasa si)`, `^d[oó]nde (votar|consultar)`, `gu[ií]a (para|completa)`, `claves para`; (EN) `everything you need to know`, `what (you need )?to know`, `\bexplained$`, `^here'?s (how|what|why)`, `^how to\b`, `^\d+ (things|ways|tips|reasons)`. Como `Flags: service`; hard-drop cuando además es `Outlets(1)`. Los `interests` ya lo rechazan en prosa; esto lo hace determinista.
  7. Un test paramétrico con los 16 casos de Probe 5 más un set de **controles positivos** (Nvidia/OpenAI "strikes a deal", Fed "tasa de descuento", "Uber acquires Rover $2.3B", "Microsoft cuts 6,000 jobs", "Cómo el BCRA financió el déficit" como título de análisis legítimo) para que ninguna regla nueva mate noticias reales.
- **Riesgos:** falsos positivos en M&A con "deal" (ya mitigado: no se usa "deal" a secas) y en notas de precios de macro ("el dólar cayó a $1.200" → excluir por contexto). La divulgación de afiliados sola **no** descarta. Todo medible con S1.
- **Referencias:** `story_signals.DEFAULT_ADVERTORIAL_TITLE_PATTERNS`, `_DEAL_URL_PATH_RE`, `_DEAL_HOST_HINTS`, `is_advertorial`; Probe 5.

##### S6 · Segunda opinión barata: un "crítico" sobre las 24 elegidas

- **Esfuerzo:** M · **Costo LLM:** una llamada corta (~24 items × título + lead)
- **Problema:** E1/E2. El selector rankea cientos de oraciones de un solo tirón; su precisión en el margen (la historia 20 de 24) es baja, y ve el resumen lavado. Nadie revisa lo elegido con más contexto antes de redactar.
- **Por qué duele:** juzgar 24 candidatas con título crudo y primer párrafo es una tarea en la que un LLM es muy confiable; rankear 500 one-liners no lo es. Hoy se usa el LLM para lo difícil y no para lo fácil.
- **Cambio propuesto:**
  1. Nuevo paso dentro de `select` (después de `enforce_selection`, antes de escribir `selections.json`): una llamada con, por historia, `cluster_id`, categoría asignada, títulos crudos de hasta 3 artículos, primeros 400 chars del `content_full` más largo, URL(s), `Outlets(N)`, `genre` y `Flags`. Rúbrica = la taxonomía de S2 + el `reader_profile` + los `interests` de su categoría. Salida por historia: `verdict: keep|reject`, `class`, `confidence 0–1`, `one_line_reason`.
  2. `reject` con `confidence ≥ 0.7` → sale, y se reemplaza desde el `bench` (S3) si hay; si no, la categoría queda corta. Los veredictos se persisten en `selections.json` (`critic:`) para S1 y para el `run_report`.
  3. El crítico también puede marcar `duplicate_of: <cluster_id>` para el caso cross-categoría (E5), como red hasta que exista el enlace de S11.
- **Riesgos:** sobre-rechazo (un modelo estricto vacía `actividades`): umbral de confianza y tope de rechazos por categoría (máx. 2) al principio; medir con S1. Latencia: una llamada, en paralelo con nada; ~10–20 s.
- **Referencias:** `select_stories.run_select`, `llm_cluster_maker.select_top_stories`.

#### P1 — Cambian cómo se rankea (después de tener S1 para medir)

##### S7 · Enriquecer la línea del cluster y ordenar los candidatos por promesa

- **Esfuerzo:** S–M
- **Problema:** E2. La línea del prompt es `Outlets | Sections | Flags | Topic`. Falta: un título crudo (evidencia sin lavar), edad (`Age: 5h`), `genre`/`tier`/`kind`, `n_articles`. Y los clusters van en orden de `clusters.json` (orden de `os.walk`), no de mérito: el LLM atiende mejor al principio del prompt.
- **Cambio propuesto:** agregar `Title:` (primer título crudo, ≤120 chars), `Age:` (horas desde el `published_date` más reciente del cluster), `Genre:`/`Tier:` (S4/S11), `Articles: n`. Ordenar por un **pre-score determinista** (`primary` > `Outlets` > `kind` > frescura > similitud de embedding con `interests.include` de la categoría, con el MiniLM ya cargado) y, opcionalmente, acotar a los **top 40 por categoría** para que el prompt sea más corto y más concentrado. El pre-score se persiste y se usa como desempate en cap/trim.
- **Riesgos:** el `Title:` crudo es clickbait por definición; el LLM ya está instruido para juzgar hechos. El tope de 40 puede tirar algo raro-pero-valioso: medir con S1 (recall sobre el `bench` etiquetado).
- **Referencias:** `iter_selection_cluster_lines`, `harvest_utils.is_recent` (la fecha existe en el artículo; no llega a la selección).

##### S8 · Score de relevancia explícito con anclas, y umbral en vez de cupo

- **Esfuerzo:** M
- **Problema:** E3. Sin score, el único control es cuántas entran. El lector pidió "scoring alineado al reader_profile, no sólo cupos".
- **Cambio propuesto:**
  1. `SelectedStory.score: int (1–10)` con **anclas** en el prompt: 10 = "cambia algo para este lector o para Argentina/el mundo hoy"; 8 = "hecho sustantivo con consecuencia clara"; 6 = "informativo, sin consecuencia"; 4 = "curiosidad / seguimiento menor"; ≤3 = ruido. Y `matched_interest: str` (cita la frase del `interests` que justifica).
  2. `enforce_selection`: entra sólo `score ≥ 7`; el piso por categoría se aplica **sólo** entre historias ≥ 7 (S3); `bench` = 6–7; el trim global usa `score` como primer criterio y `trim_priority` (R1) como desempate. El score persiste en `selections.json`.
  3. Con dos semanas de S1, calibrar el umbral (si las ✗ se concentran en 7, subir a 8) y, después, conectar con el presupuesto de palabras (R6): ordenar por score y cortar por palabras.
- **Riesgos:** inflación del score (todo 8–9). Mitigación: anclas concretas, pedir que **como máximo 5** historias del día tengan ≥ 9, y comparar la distribución contra las etiquetas. Cambio de schema en `selections.json`: tests de compatibilidad.
- **Referencias:** `SelectedStory`, `SelectionOutput`, `selection_limits.enforce_selection`.

##### S9 · Interests que no inviten ruido, y una sola fuente de verdad para el rechazo

- **Esfuerzo:** S (config) — decisiones de producto marcadas
- **Problema:** E7 y D3. `technology` prioriza "M&A o funding de startups/empresas tech (aunque la empresa sea de consumo)": eso es una invitación a la ronda seed de TechCrunch. La misma categoría lista "criptomonedas, realidad aumentada, impresión 3D, nanotecnología" como intereses positivos amplios. `ciberseguridad` y `science` (las prioridades) tienen los `interests` más cortos del archivo. El fútbol está escrito tres veces.
- **Cambio propuesto:**
  1. `technology`: "funding sólo si ≥ USD 100M, o si la empresa/tecnología es de referencia; rondas seed/A rutinarias son ruido" *(decisión de producto)*; crypto sólo regulación, hacks mayores o adopción institucional *(decisión)*; sacar "impresión 3D/realidad aumentada" del listado positivo o dejarlas como "sólo avances sustantivos".
  2. `ciberseguridad` y `science`: reescribir al nivel de `argentina` (qué es alto impacto: KEV/explotación activa, brechas > 1M o infraestructura crítica, atribución estatal, regulación de privacidad global; qué journals y qué tipos de paper; qué rechazar: vendor marketing, tips, CVE sin explotación, resúmenes semanales, correcciones/comentarios/editoriales).
  3. `project.global_reject` (la taxonomía de S2 en prosa corta) renderizada una sola vez en el prompt; los `interests` por categoría quedan sólo con lo positivo y las excepciones. Menos texto, menos contradicción, más fácil de testear.
- **Riesgos:** cada endurecimiento puede vaciar `technology` en días flojos; con S3 eso es aceptable y visible. Es un cambio de prompt: validar con `eval_selection.py --llm` sobre fixtures antes de desplegar.
- **Referencias:** `config.yaml > categories.technology.interests` (línea "M&A o funding"), `SELECTION_USER_PROMPT` (fútbol repetido).

##### S10 · Higiene de fuentes orientada a precisión (menos ruido que juzgar)

- **Esfuerzo:** S (config) + S (dos claves en `fetch_source`)
- **Problema:** E7. El mejor filtro es no traer la basura. Infobae/Clarín/Página/12 entran por homepage (show, deportes, horóscopo incluidos); Wired/Verge por feed general; Yahoo Finance trae wires; HackerNoon trae patrocinados; Visual Capitalist trae infografías evergreen; HackerNews trae rants sin señal de consenso.
- **Cambio propuesto:**
  1. **Argentina por sección**: reemplazar homepages por RSS de política/economía donde existan *(verificar URLs)*: Clarín `rss/politica/`, `rss/economia/`; La Nación por categoría (`arc/outboundfeeds/rss/category/politica/`); Infobae `feeds/rss/politica/`, `feeds/rss/economia/`; TN `rss/politica.xml`, `rss/economia.xml`; Página/12 `rss/secciones/el-pais/notas`, `rss/secciones/economia/notas`. Efecto: el ruido de show/deportes desaparece antes de gastar Chromium, embeddings y tokens.
  2. **Tech por sección**: Wired `feed/category/security/latest/rss`, `feed/category/science/latest/rss`, `feed/tag/ai/latest/rss`; The Verge hubs de tech/AI *(verificar)*; **quitar HackerNoon**; HackerNews vía Algolia (`hn.algolia.com/api/v1/search?tags=front_page`) con `points` como señal de consenso comunitario (≥ 150) y exclusión de `Ask HN`/`Tell HN`.
  3. **Business**: quitar o reducir Yahoo Finance / Investing.com / MarketWatch (wires y stock tips); `business` tiene 7 fuentes para 4 cupos.
  4. **Ciencia**: PubMed/Nature con `exclude_title_patterns` para `Correction|Erratum|Comment|Retraction|Editorial|Daily briefing`; HF Papers por API JSON con `upvotes`.
  5. Claves por feed: `max_items`, `exclude_title_patterns`, `exclude_url_patterns`, `tier`, `kind` (S11). Todas opcionales.
- **Riesgos:** URLs de feeds cambian; verificar con `check_feeds.py` (R7) y monitorear (R7). Menos cobertura transversal en Argentina (una nota de sociedad con impacto nacional puede no estar en política/economía): medir con S1.
- **Referencias:** `config.yaml > categories.*.feeds`, `harvest_utils.fetch_source`, `web_harvester.harvest_web_source`; Anexo B.

##### S11 · Fuente primaria como señal, y consenso contado bien

- **Esfuerzo:** S (tiers) + M (enlace cross-categoría)
- **Problema:** E5. El prompt desconfía de `Outlets(1)`; papers, advisories, exclusivas e investigaciones son `Outlets(1)`. Y el consenso real de una gran historia queda repartido en 2–3 clusters de categorías distintas, cada uno con `Outlets(1–2)`.
- **Cambio propuesto:**
  1. `tier: primary|wire|secondary` y `kind: paper|advisory|investigation|news` por feed → `Flags: primary_source; kind=paper` en la línea del cluster; regla en el prompt: "`primary_source` exempts from Outlets(1) skepticism — judge on substance and novelty". El fill (S3) y el pre-score (S7) los usan.
  2. **Enlace cross-categoría** post-cluster: similitud entre `topic_summary` de categorías distintas ≥ 0.80 → `linked_clusters`; `Outlets(N)` suma medios de los enlazados; la línea muestra `also_in: world_news`; `enforce_selection` garantiza que de un grupo enlazado entra **una** historia, en la categoría de mayor afinidad con los `interests` (o donde el LLM la puso si es una de las enlazadas). Elimina el duplicado "la misma noticia en Argentina y en Mundo", que el lector percibe como relleno.
- **Riesgos:** exención mal acotada → PR single-source en tech: la exención es por `tier` declarado feed a feed. Umbral 0.80 a calibrar con fixtures (S1); enlazar, no fusionar.
- **Referencias:** `story_signals.cluster_signals`, `llm_cluster_maker._cluster_articles_local_embeddings` (clustering por categoría a propósito), `SELECTION_USER_PROMPT` ("Multi-source consensus…").

##### S12 · Selección por categoría (prompt corto, reglas de esa categoría)

- **Esfuerzo:** M–L
- **Problema:** una llamada con todos los clusters del día y ~7,6k chars de reglas para 8 dominios; y como `_relabel_from_harvest` pisa la categoría del LLM, todas las reglas de "assign a category… do not collapse into argentina" son peso muerto.
- **Cambio propuesto:** una llamada **por categoría** en paralelo (sus `interests` + `global_reject` + sus clusters top-40 de S7), que devuelve ranking con `score` (S8) y `bench` (S3). `enforce_selection` sigue siendo el árbitro global (cupos, `trim_priority`, presupuesto). Sacar del prompt la asignación de categoría. El crítico (S6) queda como paso global.
- **Riesgos:** se pierde la vista global anti-duplicados → requiere S11.2 antes o junto. Más llamadas pero mucho más chicas (menos tokens totales).
- **Referencias:** `select_top_stories`, `_relabel_from_harvest`.

#### P2 — Aprendizaje y refinamientos

##### S13 · Ejemplares de rechazo por embedding (el sistema aprende el gusto del lector)

- **Esfuerzo:** M
- **Problema:** hoy el gusto del lector entra al sistema sólo por ediciones de prompt/regex, una por incidente.
- **Cambio propuesto:** las ✗ de S1 (título + `topic_summary`) se guardan con su embedding en `workspace/reject_exemplars.jsonl`. En selección, un cluster con similitud ≥ 0.80 a un ejemplar recibe `Flags: resembles_rejected (<clase>, <fecha>)`; ≥ 0.90 se descarta antes del prompt. Con el MiniLM ya cargado, el costo es nulo. Es el mismo mecanismo que `dedup`, apuntado a lo que **no** se quiere. Los ✓ pueden usarse igual como "se parece a lo que sí te gustó" en el pre-score (S7).
- **Riesgos:** sobre-generalización (rechazar toda nota de Singapur por el sueldo del PM): umbral alto y ventana de 60–90 días; la bandera es anotación salvo ≥ 0.90.

##### S14 · Dedup cross-day que anota en vez de descartar

Ver R13. Afecta selección: hoy un desarrollo importante de una historia en curso puede ser suprimido por parecerse al `topic_summary` de ayer; y lo no seleccionado no se recuerda.

##### S15 · Re-etiquetado semántico acotado

- **Esfuerzo:** S
- **Problema:** una nota de La Nación sobre Ucrania queda en `argentina` por feed y compite por el cupo argentino contra macro/política. Con S11.2 el cluster de BBC absorbe el consenso y el duplicado no entra dos veces, pero el cluster argentino sigue mal ubicado.
- **Cambio propuesto:** permitir que el LLM (o el género/kind) re-etiquete **sólo** entre `argentina` ↔ `world_news` ↔ `business` cuando el cluster está enlazado a otro de esa categoría o cuando `interests` de `argentina` no aplican (no hay actor/consecuencia argentina detectable). Todo lo demás sigue siendo por feed, que es lo que arregló el colapso a `argentina`.
- **Riesgos:** reabrir la puerta al colapso; por eso acotado a tres categorías y condicionado al enlace.

### 4.3 Qué esperar de cada palanca (orden sugerido dentro de selección)

| Orden | Rec | Qué mueve | Cómo se verifica |
|---|---|---|---|
| 1 | S1 | Un número de precisión por día y por origen (llm/fill) | Dos semanas de etiquetas → baseline |
| 2 | S2 + S5 | Deportes, farándula, servicio, opinión, afiliados, wires y deals sin `%` dejan de llegar al prompt | `eval_selection.py` sobre fixtures: cuántas ✗ históricas habrían caído |
| 3 | S3 | El fill deja de ser la puerta de atrás | ✗ con origen `fill` → 0 |
| 4 | S4 | El lavado del naming deja de esconder el género | Precisión de `genre` vs etiquetas |
| 5 | S6 | Última red antes de redactar | ✗ por `llm` baja; rechazos del crítico auditados |
| 6 | S7 + S8 + S9 | El ranking deja de depender sólo de cupos | Distribución de `score` vs ✓/✗ |
| 7 | S10 + S11 | Menos ruido de entrada; papers/advisories dejan de estar penalizados; sin duplicados cross-categoría | Conteo por fuente; ✗ `duplicate` → 0 |
| 8 | S12, S13, S15 | Arquitectura y aprendizaje | Con S1 maduro |

---

## 5. Otras recomendaciones priorizadas (cupos, duración, ops, TTS, deuda)

### P0 — Atacan directamente el objetivo, esfuerzo bajo

#### R1 · Desacoplar prioridad de recorte del orden hablado, y darle piso real a STEM

- **Prioridad:** P0 · **Esfuerzo:** S (config) / S+ (clave nueva)
- **Problema:** D1. `category_order` es a la vez orden de locución y prioridad de recorte. En días gordos STEM queda en el piso (2) mientras `argentina`/`world_news`/`investigacion` conservan 4.
- **Por qué duele:** es la inversa literal de "priorizá papers, ciberseguridad y tecnología". Y es silencioso: el briefing sale "completo" (todas las categorías con ≥2), así que nadie nota que el cupo se fue a Argentina.
- **Cambio propuesto (dos niveles, el segundo es el bueno):**
  1. *Solo config, hoy mismo:* `min_stories_per_category_overrides: {technology: 3, ciberseguridad: 3, science: 3}` (ya soportado por `load_selection_limits`), `max_stories_per_category: 3`, `max_stories_per_category_overrides: {technology: 5, ciberseguridad: 5, science: 5, actividades: 2}`. Resultado en día gordo: `argentina=3, world_news=3, investigacion=3, technology=5, ciberseguridad=3, science=3, business=2, actividades=2` → STEM 11/24 (45%).
  2. *Clave nueva `project.trim_priority`* (lista; primero = se recorta primero), usada por `_trim_order` en lugar de `reversed(category_order)`; `category_order` queda solo como orden hablado. Con `trim_priority: [actividades, business, argentina, world_news, investigacion, technology, ciberseguridad, science]` y los caps de hoy: STEM 14/24 (58%) y Argentina/Mundo en el piso de 2 los días gordos.
- **Riesgos:** en días gordos Argentina y Mundo bajan a 2–3 historias. Es la decisión de producto pedida, pero conviene que sea explícita en config y no un efecto secundario. Mitigación: piso 2 se mantiene siempre; la opción 1 es reversible en un commit.
- **Referencias:** `src/core/selection_limits.py::_trim_order`, `config.yaml > project`, Probe 3.

#### R2 · Encender el logging y persistir un `run_report.json` por corrida

- **Prioridad:** P0 · **Esfuerzo:** S (logging) + M (report)
- **Problema:** D2. Las decisiones editoriales ya están logueadas en el código (qué cluster rellenó qué categoría, qué se recortó, qué se descartó como advertorial, qué dedup pegó con qué historia previa y con qué score) pero se descartan. `docker logs` es efímero y rota.
- **Por qué duele:** cada incidente (Singapur, 44×argentina, Rover) se investigó a mano abriendo JSONs en el NAS. "¿Por qué entró esta historia?" debería responderse en 10 segundos. Sin esto, tampoco se puede medir el efecto de ninguna otra recomendación.
- **Cambio propuesto:**
  1. Sacar el `basicConfig(level=ERROR)` de `harvest.py`; configurar logging **una sola vez** en `getnews.py` y en el `__main__` de cada stage: `news_briefing` a `INFO`, handler de consola + `FileHandler` a `<run_dir>/run.log`. Silenciar `trafilatura`/`httpx` por nombre, no bajando el root.
  2. Un `run_report.json` en el run dir con: harvest por fuente (n artículos, error, ms), clusters por categoría, dedup (n removidos + pares con score), selección (n candidatos, n advertorial dropped, n `low_consequence`, elegidos con origen `llm|fill` y `reason`, recortados con motivo), palabras del guión por categoría, duración del MP3 (`ffprobe`), tokens por stage si el backend los reporta (`AIMessage.usage_metadata`), tiempo por stage.
  3. Un bloque corto en el **cuerpo del email** con el resumen (n historias por categoría, duración, fuentes caídas). Hoy el cuerpo es una línea fija.
- **Riesgos:** ninguno funcional. Cuidar que el report no incluya `content_full` ni secretos.
- **Referencias:** `src/stages/harvest.py:20`, `getnews.py`, `src/stages/email_deliver.py`, Probe 1.

#### R3 · Fuente primaria como señal explícita; interests reales para ciber y ciencia

→ **Absorbida por la sección 4:** tiers/kind y exención de `Outlets(1)` en **S11**; reescritura de `interests` de ciber/ciencia y poda de "funding/crypto" en **S9**. Prioridad P0 se mantiene.

#### R4 · Higiene de fuentes río arriba: feeds de sección, `max_items` y excludes por feed

→ **Absorbida por la sección 4:** **S10** (Argentina por sección en vez de homepage, Wired/Verge por sección, quitar HackerNoon y wires de Yahoo Finance, HN vía Algolia con `points`, HF Papers por API JSON, claves `max_items`/`exclude_*` por feed). El costo operativo (menos Chromium, menos tokens) es el efecto secundario; el objetivo es precisión. Prioridad P0 se mantiene. Inventario de URLs en Anexo B.

#### R5 · `timeout` alrededor de la corrida en el NAS y latido de vida

- **Prioridad:** P0 (timeout) / P1 (heartbeat) · **Esfuerzo:** S
- **Problema:** `scripts/entrypoint.sh` corre `uv run python getnews.py` sin `timeout`. El loop es secuencial: si una corrida cuelga (Chromium sin cerrar, socket TTS sin respuesta fuera del `signal.alarm` de `make_audio`, SMTP colgado), **no hay corrida al día siguiente ni notificación**. `restart: unless-stopped` no ayuda: el proceso está vivo. Y si el container muere (reboot del NAS con Docker sin autostart, disco lleno), nada avisa: la ausencia del email es la única señal.
- **Por qué duele:** el producto es un hábito diario; un silencio de 3 días sin explicación es la peor experiencia posible y hoy es plausible.
- **Cambio propuesto:**
  1. `timeout -k 60 5400 uv run python getnews.py` en `run_pipeline` (90 min, igual que el `timeout-minutes` de Actions) y enviar `send_failure_notification("Timeout", …)` si sale por 124.
  2. Dead-man's switch: al final de una corrida exitosa, `curl` a un check de healthchecks.io (gratis) o escribir `workspace/last_success.json`; si no llega el ping en 26 h, avisa por email/Telegram. Alternativa sin servicio externo: un segundo servicio en compose que compara `last_success.json` con la fecha y manda el email.
  3. `HEALTHCHECK` en el Dockerfile que falle si `last_success.json` tiene más de 30 h, para que se vea en `docker ps`.
- **Riesgos:** ninguno. Elegir un timeout holgado: en días con throttling la corrida llegó a 70 min (PR #5).
- **Referencias:** `scripts/entrypoint.sh`, `getnews.py::fail`, `src/stages/make_audio.py` (único stage con timeout).

### P1 — Mejoras estructurales de calidad y previsibilidad

#### R6 · Presupuesto de palabras: medir la duración y luego controlarla

- **Prioridad:** P1 · **Esfuerzo:** S (medir) + M (controlar)
- **Problema:** D4. El sistema controla proxies (24 historias, 2 párrafos) y asume ~80 palabras/historia. Nada garantiza el total, y `cap_story_paragraphs` recorta párrafos, no palabras: un "párrafo" de 130 palabras pasa.
- **Por qué duele:** es el único objetivo cuantitativo del producto y no tiene métrica. Un día de 14 minutos y uno de 8 se ven idénticos en config.
- **Cambio propuesto:**
  1. *Medir (S):* tras `write_script`, contar palabras totales y por categoría/historia; tras `make_audio`, `ffprobe -show_entries format=duration`. Ambos al `run_report.json` (R2) y al asunto o cuerpo del email ("10:42 · 22 historias"). Con dos semanas de datos se calibra el ratio real palabras→segundos de la voz Aoede.
  2. *Controlar (M):* `project.target_words: 1500` y `max_words: 1700`. Estimar a la salida de `select` (n × 85 + overhead fijo) y, si excede, recortar historias **antes de redactar** usando `trim_priority` (R1): ahorra las llamadas LLM de redact/script de lo que se va a tirar. Como red final, si el guión real supera `max_words`, recortar la última historia de la categoría de menor prioridad y loguearlo.
  3. Guardia por palabras además de por párrafos en `cap_story_paragraphs` (historias >110 palabras se loguean; opcional re-prompt "acortá a 80 palabras").
- **Riesgos:** recortar por presupuesto puede dejar una categoría en 1 en días muy densos; regla: el presupuesto nunca baja un piso, solo recorta excedente (misma semántica que `_trim_global`). El ratio ppm se calibra con datos reales, no con 150 fijo.
- **Referencias:** `radio_script_writer.cap_story_paragraphs`, `selection_limits._trim_global`, `audio_maker.generate_audio`.

#### R7 · Monitoreo de salud de fuentes

- **Prioridad:** P1 · **Esfuerzo:** S–M
- **Problema:** el harvest imprime una tabla de errores por corrida y la olvida. Un feed que cambió de URL, un sitio que empezó a bloquear `curl_cffi`, o un feed vacío durante una semana no generan ninguna alerta; el efecto es que una categoría se "adelgaza" sin que nadie lo vea (y el relleno de mínimos lo tapa).
- **Cambio propuesto:** persistir por corrida el conteo por fuente (parte de R2), acumular en `workspace/source_health.jsonl`, y en el email marcar fuentes con 0 artículos ≥3 corridas seguidas o con error 3 días seguidos. Opcional: un `scripts/check_feeds.py` que valida todos los RSS de `config.yaml` (útil como test de CI semanal y para verificar el Anexo B).
- **Riesgos:** ninguno.

#### R8 · Relleno de mínimos con criterio: el banco de suplentes del LLM

→ **Absorbida por S3** (bar positivo inmediato + bench). Sube a P0: el fill es la puerta de atrás por la que entró Rover.

#### R9 · Selección por categoría y duplicados cross-categoría

→ **Absorbida por S12** (por categoría) y **S11.2** (enlace cross-categoría y consenso sumado). Prioridad P1 se mantiene.

#### R10 · Harness de evaluación con fixtures de harvests reales + CI de tests

→ **Absorbida por S1** (golden set diario + KPI de precisión + `eval_selection.py` + CI de `pytest`). Sube a P0: es lo primero, porque sin número no se puede saber si el resto funciona. Detalles operativos que siguen vigentes: fixtures en `tests/fixtures/harvests/<ts>/` con `articles_meta.json` sin `content_full`; empezar por `20260909-063020`, `20260910-063016`, `20260916-063006`; mover `tests/test_tts_providers.py` y `tests/test_web_harvest.py` (scripts de red que `pytest` intenta colectar) a `scripts/diag/` o marcarlos `network`.

#### R11 · IDs de artículo estables y resume sin sorpresas

- **Prioridad:** P1 · **Esfuerzo:** S
- **Problema:** D6. `temp_id` depende del orden de `os.walk` y `weather.json` no está excluido, así que el resume corre los IDs (Probe 2).
- **Cambio propuesto:** `load_all_articles` recorre **solo** los subdirectorios de categoría (ignora cualquier archivo en la raíz del run dir), ordena rutas (`sorted`) para determinismo, y el stage `cluster` escribe `articles_index.json` (`temp_id → path relativo`) que `select`/`redact` usan como fuente de verdad. Un test que crea `weather.json`/`run_report.json` en la raíz y verifica que los IDs no cambian.
- **Riesgos:** ninguno; `clusters.json` viejos siguen funcionando si el índice no existe (fallback al comportamiento actual).

#### R12 · Presupuesto de contexto en `redact` e instrumentación de tokens

- **Prioridad:** P1 · **Esfuerzo:** S
- **Problema:** `LLMEditor.write_story` mete hasta 15.000 chars **por artículo** sin tope total. Un cluster de 6 medios son ~90k chars (~22k tokens) para producir 80 palabras. Es el mayor gasto LLM de la corrida y empeora la síntesis (el modelo se pierde en el medio).
- **Cambio propuesto:** tope total por historia (~24k chars), elegir artículos por diversidad de medio (uno por outlet primero, luego los más largos), y `content_full` recortado a 6–8k por artículo. Capturar `usage_metadata` de cada respuesta LangChain en el `run_report` para saber costo real por stage y por día (hoy es una estimación). Con eso se decide con datos si `cluster naming` puede ir a Nova Lite y `select`/`redact`/`script` quedan en Pro.
- **Riesgos:** perder detalle de un artículo largo; 6–8k chars cubren el lede y el desarrollo de casi cualquier nota.

#### R13 · Dedup cross-day: anotar en vez de descartar

- **Prioridad:** P1 (bajo) · **Esfuerzo:** M
- **Problema:** `dedup` elimina cualquier cluster con similitud ≥ 0.75 contra lo **seleccionado** en 14 días. Un desarrollo importante de una historia en curso (día 2 de una crisis, fallo definitivo tras la cautelar) puede tener un `topic_summary` casi idéntico al de ayer y ser suprimido. Al revés, lo que no se seleccionó no se recuerda, así que un evergreen de la home de Infobae vuelve a aparecer cada día (S10.1 elimina las homepages; además, extraer la fecha real en el fallback web con `trafilatura.bare_extraction(...).date` y aplicar `is_recent` en vez de estampar `now`). Y los logs de dedup están silenciados (D2).
- **Cambio propuesto:** por encima de 0.90, descartar como hoy; entre 0.75 y 0.90, **anotar** la línea del prompt (`Flags: covered 2026-09-14 "…"`) y dejar que el selector decida si hay novedad sustantiva. Registrar todas las decisiones de dedup en `run_report`. Extraer fecha real en el fallback web (`trafilatura.bare_extraction(...).date`) y aplicar `is_recent` en vez de estampar `now`.
- **Riesgos:** más repeticiones si el LLM es laxo; la banda 0.75–0.90 se calibra con el harness de R10.

### P2 — Deuda, endurecimiento y pulido

#### R14 · Chunking de TTS por estructura, no por longitud

- **Esfuerzo:** S · **Problema:** D7 (Probe 4). Papers de una oración se fragmentan en pseudo-encabezados con silencios de 500 ms.
- **Cambio:** `assemble_radio_script` ya sabe qué párrafos son encabezados e intro/clima/cierre; que devuelva también una lista de bloques tipados (`header|intro|weather|story|outro`) o marque encabezados con un sentinela que el chunker lea y luego quite. `_split_into_chunks` agrupa por tipo, sin heurística de 100 chars. Verificar con un guión real de `workspace/`.
- **Riesgos:** ninguno; tests de `test_audio_chunks.py` se adaptan.

#### R15 · `interests` estructurados y una lista global de rechazo

- **Esfuerzo:** M · **Problema:** cada `interests` es una línea de hasta 1.759 chars con reglas positivas y negativas mezcladas; el fútbol, los deals y el periodismo de servicio se repiten en 3–4 categorías; los tests verifican substrings.
- **Cambio:** `interests: {include: [...], reject: [...]}` + `project.global_reject: [...]` (fútbol de liga, deals, servicio, opinión, farándula) renderizados al prompt por código. Los tests pasan a verificar estructura. Hacerlo **después** de R10 para comparar el prompt renderizado contra el actual.

#### R16 · Endurecer el contenedor y adelgazar la imagen

- **Esfuerzo:** S–M · **Problema:** el contenedor corre como root (no hay `USER`), ejecuta Chromium contra sitios arbitrarios en el mismo proceso que tiene todas las claves en el entorno, y sin límite de memoria (Chromium + embeddings en un NAS). Dependencias declaradas pero no usadas en `src/`: `tavily-python`, `librosa` (arrastra numba/llvmlite), `google-generativeai`, `google-genai`, `langchain-google-genai`, `markdown`. `.env.example` lista `TAVILY_API_KEY` sin uso (`PAGES_PAT` sí lo usa `publish_web`, hoy deshabilitado).
- **Cambio:** `USER app` no-root con `workspace` chown'eado; `mem_limit`/`deploy.resources` en compose; `cap_drop: [ALL]`; `read_only: true` con `tmpfs` para `/tmp` y el volumen de `workspace`; quitar deps no usadas y regenerar `uv.lock`; limpiar `.env.example`. Opcional: `security_opt: no-new-privileges`.
- **Riesgos:** Playwright necesita `/dev/shm` razonable (`shm_size: 1g`) y permisos en `PLAYWRIGHT_BROWSERS_PATH`; probar con `--test` en el servidor.

#### R17 · Secretos y superficie de datos

- **Esfuerzo:** S · **Estado:** correcto para un NAS personal: `.env` en `.gitignore` y `.dockerignore`, inyección por `env_file`, README explícito. Mejoras menores: cuenta Gmail remitente dedicada (el app password da acceso total a la casilla); el email de falla incluye `str(e)` crudo (hoy no filtra nada sensible, pero conviene truncar y escapar); `deploy_nas.sh` hace `git pull --ff-only origin main` y buildea lo que haya: aceptable porque todo entra por PR, pero vale documentar que `main` es producción.

#### R18 · Roles de modelo y costo

- **Esfuerzo:** S (después de R12) · Sin instrumentación, el costo diario es una estimación: orden de magnitud de centavos a ~1 USD por corrida en Nova Pro más el TTS. Los candidatos a modelo barato son `cluster naming` (bajo riesgo, muchos tokens) y `link extraction` del fallback web (que además debería desaparecer en gran parte con S10: Argentina por RSS de sección, HF Papers por API). No mover `select`, `redact` ni `write_script` a modelos más chicos sin harness.

#### R19 · `actividades`: cupo según día

- **Esfuerzo:** S · Hoy `actividades` ocupa 2 lugares de 24 todos los días, incluso lunes. Decisión de producto: `min_overrides: {actividades: 0}` de lunes a miércoles y piso 2 jueves/viernes (una clave `schedule` por categoría, o un override simple por weekday en `load_selection_limits`). Libera 2 cupos para STEM cuatro días por semana.

#### R20 · Rot de docs y herramientas

- **Esfuerzo:** S · `Makefile` apunta a módulos inexistentes (`src.harvest`, `src.cluster`); `roadmap.md` dice umbral de dedup 0.85 (código: 0.75) y describe TTS/redact viejos; README dice "~20 fuentes" (son 64); `pipeline.mmd` no tiene `dedup` ni `fetch_weather`; `datetime.utcnow()` deprecado en `dedup.py`/`history.py`; `redact.py` instancia un `LLMClusterMaker` (y su pool) solo para usar `get_articles_for_cluster`; `SignalConfig(config.get("selection", {}))` lee una clave `selection` que `config.yaml` no documenta.

---

## 6. Quick wins vs apuestas grandes

**Quick wins de selección (cada uno cabe en un PR chico, medible con S1):**

| Item | Qué | Efecto esperado |
|---|---|---|
| S2.2–2.3 | `NOISE_SECTIONS` sobre todos los segmentos del path + lista blanca de deporte excepcional | Deportes, farándula, horóscopo, opinión, CNBC Select dejan de llegar al prompt (6 de los 16 casos de Probe 5 caen sólo por sección; con S5 se cubren otros 8) |
| S3.1 | Bar positivo en `cluster_is_worthy_fill` (`Outlets ≥ 2` o fuente primaria o género paper/advisory) | El fill deja de ser la puerta de atrás; mejor categoría corta que basura |
| S5.1 + 5.3 | Regex de deal sin `%` (EN/ES) + wires de prensa en `content_full[:500]` | Cierra la familia de "advertisement" que sigue apareciendo |
| S4 | Campo `genre` en el naming (misma llamada) | El género se captura antes del lavado; hard-drop de `deal/review/howto/sponsored/gossip` |
| S9.1 | Podar "funding de startups"/crypto/AR/3D de `technology` | Menos rondas seed y notas de nicho |
| S10.1 | Argentina por RSS de política/economía en vez de homepage | El ruido local desaparece antes de gastar Chromium y tokens |
| S1.1 | `label_selection.py` + `labels.yaml` diario | Un número de precisión y el desglose por origen (llm/fill) |

**Quick wins del resto:**

| Item | Qué | Efecto esperado |
|---|---|---|
| R1.1 | Overrides de min/max en `config.yaml` | STEM de 8/24 a 11/24 en días gordos, hoy |
| R2.1 | Logging a INFO + `run.log` por corrida | Triage de incidentes en segundos |
| S10.4 | HF Papers vía API JSON | −1 Chromium, −1 LLM call, +señal `upvotes` |
| R5.1 | `timeout` en `entrypoint.sh` | Un cuelgue no mata los días siguientes |
| R6.1 | Palabras + `ffprobe` al report y al email | Primera métrica real de "10 minutos" |
| R11 | Ignorar raíz + `sorted` en `load_all_articles` | Resume/triage confiable |
| R12 | Tope total de contexto en `redact` | Menor gasto LLM del pipeline |
| R14 | Chunking por estructura | Papers sin silencios raros |
| S1.4 | Workflow de `pytest` en PRs | Los 56 tests corren solos |

**Apuestas grandes (cambian cómo se decide; requieren S1 antes para medir):**

- **S6 Crítico sobre las 24 elegidas** (usar el LLM para lo que hace bien: juzgar pocas candidatas con contexto).
- **S8 Score de relevancia con anclas y umbral** (el ranking deja de depender sólo de cupos; habilita el presupuesto de palabras R6.2).
- **S12 + S11.2 Selección por categoría + enlace cross-categoría** (menos tokens, mejor atención, consenso bien contado, sin duplicados entre secciones).
- **S13 Ejemplares de rechazo** (el sistema aprende del ✗ diario sin editar prompts).
- **R6.2 Presupuesto de palabras** como restricción de primera clase.
- **R15 Interests estructurados** (mantenibilidad del criterio editorial).

---

## 7. No-objetivos: qué no cambiar

- **No revertir** los cupos (24 / 2–4 / 5 STEM), los 2 párrafos, los encabezados deterministas ni los HARD REJECT de fútbol, trivia extranjera y deals. Este documento propone *reasignar* cupos bajo presión y *mover el rechazo a código*, no aflojar filtros.
- **No bajar el piso a 0 "para que no entre basura".** El piso no es el problema; el fill sin bar lo es (S3). Una categoría corta es aceptable; una categoría vacía por defecto rompe la promesa de "cada categoría tiene algo cuando hay clusters dignos".
- **No fusionar** `argentina` con `world_news` ni hacer clustering cross-categoría destructivo. S11 propone *enlazar* clusters y decidir en código, no fusionarlos.
- **No cambiar el clustering a la estrategia `llm`.** Embeddings locales + naming por lotes es más barato y determinista; la mejora de calidad va por señales, género y selección, no por re-clusterizar con LLM.
- **No reemplazar la arquitectura de stages por un framework de orquestación** (LangGraph, Prefect, etc.). Los stages con JSON en disco son la razón por la que se puede debuggear y evaluar offline.
- **No agregar fuentes nuevas de otra naturaleza** (newsletters por IMAP, Notion, Calendar, redes sociales del `roadmap.md`) antes de tener S1 y R2: cada fuente nueva es ruido nuevo sin forma de medirlo.
- **No perseguir la basura con más regex globales de título como estrategia principal.** Los regex son la red de seguridad; la primera línea es no traerla (S10), la segunda descartarla por sección/género/wire (S2, S4, S5), la tercera el crítico (S6).
- **No agregar otra llamada LLM grande.** El crítico (S6) es una llamada chica sobre 24 items; el género (S4) va en una llamada que ya existe.
- **No cambiar de backends ni de voz** como parte de este trabajo. Bedrock/Nova para texto y Gemini TTS Aoede por OpenRouter están funcionando; los cambios de modelo se evalúan con S1 y R12, no antes.
- **No mover la ejecución fuera del NAS.** Docker en el servidor propio con `deploy_nas.sh` es el camino; Actions y Automations quedan como respaldo documentado.
- **No tocar `reader_profile`.** Está bien calibrado; lo que falta es que `ciberseguridad` y `science` tengan `interests` a la altura (S9.2).

---

## 8. Orden de ejecución sugerido (por dependencias, no por calendario)

1. **Medir antes de mover:** S1 (golden set + KPI de precisión) y R2 (logging + report). Sin esto, el resto se evalúa a ciegas. Dos semanas de etiquetas dan el baseline y el desglose llm/fill.
2. **Descarte determinista barato:** S2 (secciones de ruido + taxonomía), S5 (deals sin `%`, afiliados, wires, patrocinados), S3.1 (bar del fill). Todo sin tocar prompts; verificable offline contra los fixtures de S1.
3. **Menos ruido de entrada:** S10 (Argentina por sección, Wired/Verge por sección, quitar HackerNoon/wires, HN con `points`, HF API).
4. **Género antes del lavado:** S4. Cambia el schema del naming; medir precisión del clasificador con S1.
5. **Reasignar cupos:** R1 (config primero; `trim_priority` después).
6. **Segunda opinión:** S6 (crítico) con tope de rechazos y auditoría en `selections.json`.
7. **Ranking:** S7 (línea enriquecida + orden por promesa), S8 (score con anclas), S9 (interests), S11 (tiers + enlace cross-categoría), S3.2 (bench).
8. **Fiabilidad NAS:** R5 (`timeout`, heartbeat). Corto e independiente; puede ir en cualquier momento.
9. **Arquitectura:** S12 (por categoría) y R6.2 (presupuesto de palabras), con S1 maduro.
10. **Aprendizaje y deuda:** S13, S15, R11–R14, R16–R20 según convenga.

---

## Anexo A — Evidencia (probes reproducibles)

Todos corridos sobre `main @ d7cabaa` con el código real del repo (sin mocks de la lógica evaluada). Los scripts viven fuera del repo; se transcriben aquí para que sean reproducibles.

**Baseline:** `uv run --with pytest pytest tests/ -q --ignore=tests/test_tts_providers.py` → `56 passed`.

**Probe 1 — logging silenciado (D2).** Importar `src.stages.harvest` (como hace `getnews.py`) y emitir `info`/`warning` en `news_briefing` con un handler a `DEBUG`:

```
root level = ERROR | news_briefing effective = ERROR
INFO/WARNING emitted? -> NOTHING (silenced)
```

**Probe 2 — `temp_id` corrido en resume (D6).** Tres artículos en `technology/the_verge/`; luego crear `clusters.json`, `selections.json` y `weather.json` en la raíz (estado normal tras una corrida) y volver a llamar `load_all_articles`:

```
first run  : {'b': 1, 'a': 2, 'c': 3}
resume run : {'<weather.json>': 1, 'b': 2, 'a': 3, 'c': 4} | n articles: 4
```

(Nótese también el orden `b, a, c`: `os.walk` no ordena.)

**Probe 3 — distribución en día gordo (D1).** 8 clusters dignos por categoría (64) pasados por `enforce_selection` con `load_selection_limits(config.yaml)`:

```
CURRENT config (trim follows category_order from the end): total=24  STEM=8/24 (33%)
   argentina=4  world_news=4  investigacion=4  technology=4  ciberseguridad=2  science=2  business=2  actividades=2
OPTION A (config only: STEM min 3, non-STEM max 3, actividades max 2): total=24  STEM=11/24 (45%)
   argentina=3  world_news=3  investigacion=3  technology=5  ciberseguridad=3  science=3  business=2  actividades=2
OPTION B (today's caps + explicit trim_priority, STEM trimmed last): total=24  STEM=14/24 (58%)
   argentina=2  world_news=2  investigacion=2  technology=4  ciberseguridad=5  science=5  business=2  actividades=2
```

**Probe 4 — chunker de TTS con papers de una oración (D7).** Guión armado con `assemble_radio_script` (una historia normal de ciberseguridad y dos papers en el formato que exige `_STORY_DENSITY_RULES`), pasado por `AudioMaker._split_into_chunks`:

```
02 [HEADER-like (gets 500ms gap, own TTS call)] 'Ciberseguridad.'
03 [story/intro/outro] 'Ransomware en hospitales de Europa.\n\nSegún Bleeping Computer y The Hac'…
04 [HEADER-like (gets 500ms gap, own TTS call)] 'Ciencia.'
05 [HEADER-like (gets 500ms gap, own TTS call)] 'Nuevo material superconductor.'
06 [HEADER-like (gets 500ms gap, own TTS call)] 'Según Nature, un equipo del MIT reporta superconductividad a menos tre'…
07 [HEADER-like (gets 500ms gap, own TTS call)] 'Terapia génica para hemofilia.'
08 [HEADER-like (gets 500ms gap, own TTS call)] 'Según NEJM, un ensayo fase tres muestra remisión sostenida a cinco año'…
```

**Probe 5 — cobertura de las señales deterministas sobre basura realista (E1, E2).** 16 casos con título, URL y summary plausibles de las fuentes configuradas, más 2 controles que sí deben caer (deal con `% off`, sueldo de PM extranjero), pasados por `is_advertorial` + `is_low_consequence_foreign_trivia` con `SignalConfig()` por defecto:

```
class                              section     advertorial low_conseq  -> status
deal (Verge-style, no % off)       tech        False       False      -> PASSES TO LLM UNFLAGGED
deal (price drop)                  tech        True        False      -> FLAGGED (title matches /\$\s*\d+(?:\.\d+)?\s+off\b/)
deal (on sale)                     tech        False       False      -> PASSES TO LLM UNFLAGGED
deal (ES cuotas)                   tecno       False       False      -> PASSES TO LLM UNFLAGGED
affiliate review                   story       False       False      -> PASSES TO LLM UNFLAGGED
CNBC Select (affiliate)            select      False       False      -> PASSES TO LLM UNFLAGGED
press-release wire (Yahoo)         news        False       False      -> PASSES TO LLM UNFLAGGED
sponsored (HackerNoon)             <slug>      False       False      -> PASSES TO LLM UNFLAGGED
league football (AR)               deportes    False       False      -> PASSES TO LLM UNFLAGGED
league football (EU)               football    False       False      -> PASSES TO LLM UNFLAGGED
gossip                             teleshow    False       False      -> PASSES TO LLM UNFLAGGED
service journalism                 economia    False       False      -> PASSES TO LLM UNFLAGGED
service journalism (EN)            apple       False       False      -> PASSES TO LLM UNFLAGGED
opinion                            commentisfree False     False      -> PASSES TO LLM UNFLAGGED
horoscope                          horoscopo   False       False      -> PASSES TO LLM UNFLAGGED
seed round (interests say funding OK) <slug>   False       False      -> PASSES TO LLM UNFLAGGED
CONTROL deal % off                 tech        True        False      -> FLAGGED
CONTROL foreign pay                news        False       True       -> FLAGGED

15/16 realistic junk classes reach the selector with NO deterministic flag.

Topic-only path (naming laundering):
  UNFLAGGED 'Rover expands its 2026 referral program with new discounts for pet owners'
  UNFLAGGED "Sony's flagship headphones reach a new low price on Amazon"
  UNFLAGGED 'Wired reviews the top robot vacuums available this year'
```

Lectura: la columna `section` muestra que `url_section` **ya extrae** `deportes`, `football`, `teleshow`, `horoscopo`, `commentisfree`, `select`; ninguna está en una lista de bloqueo (S2). Los deals sin `%`, el wire de prensa y el patrocinado necesitan reglas de título/contenido (S5). Los tres resúmenes "lavados" muestran por qué el género hay que capturarlo en el naming (S4) y no reconstruirlo después con regex.

**Conteos usados en D3/D5:** 64 feeds (12 `argentina`, 9 `world_news`, 4 `investigacion`, 10 `technology`, 6 `ciberseguridad`, 11 `science`, 5 `actividades`, 7 `business`); 9 web-only (Infobae, Página/12, Clarín, AP News, Rest of World, HuggingFace Papers, Scientific American, EurekAlert!, Reuters Business); `interests` en chars: argentina 1759, world_news 1596, technology 1275, business 1041, actividades 689, investigacion 443, science 430, ciberseguridad 386; suma de caps 35 vs `global_max` 24; prompt de selección (system + user) 7.643 chars sin contar clusters ni interests.

---

## Anexo B — Inventario de fuentes y notas de higiene

Las URLs marcadas *(verificar)* son candidatas razonables que hay que confirmar con `scripts/check_feeds.py` (R7) antes de tocar `config.yaml`; los proveedores cambian rutas sin aviso.

| Categoría | Fuente | Hoy | Nota / propuesta |
|---|---|---|---|
| technology | Wired | feed general | Deals y cultura. Usar `feed/category/security/latest/rss`, `feed/category/science/latest/rss`, `feed/tag/ai/latest/rss` *(verificar)*; `exclude_url_patterns: [promo-code, coupon, deals]` |
| technology | The Verge | `rss/index.xml` | Good Deals, entretenimiento. Hubs de tech/AI *(verificar)*; `exclude_url_patterns: [/good-deals/, /deals/]` |
| technology | HackerNews | RSS top 30 | Mucho debate/Show HN/Ask HN. `exclude_title_patterns: ["^Ask HN:", "^Tell HN:"]`; considerar `max_items: 30` |
| technology | HuggingFace Papers | web-only (Playwright+LLM) | Reemplazar por `https://huggingface.co/api/daily_papers` (JSON, `upvotes`) |
| technology | Rest of World | web-only | Tiene RSS `restofworld.org/feed/latest/` *(verificar)* |
| science | Nature | `nature.rss` | Careers, editoriales, Daily briefing. Usar feed de research/subjects *(verificar)*; excluir títulos que empiecen con "Daily briefing", "Correction", "Author Correction", "Publisher Correction" o "Retraction" |
| science | The Lancet / NEJM (PubMed) | RSS PubMed | Muchos comentarios/correcciones. `exclude_title_patterns: ["^Correction", "^Erratum", "^Comment", "^Retraction", "^Editorial"]`; `kind: paper, tier: primary` |
| science | Scientific American / EurekAlert! | web-only | Ambos tienen RSS *(verificar rutas actuales)*; EurekAlert por tema |
| ciberseguridad | CISA Alerts | RSS | Sumar KEV JSON (`known_exploited_vulnerabilities.json`) como señal `exploited_in_the_wild` para CVEs; `kind: advisory, tier: primary` |
| ciberseguridad | Krebs, Schneier, Troy Hunt | RSS | `tier: primary`. Considerar 1–2 fuentes más de hard news (The Record, SecurityWeek) *(decisión editorial)* |
| world_news | Al Jazeera | `all.xml` | Trae deportes/features. Feed `news` *(verificar)* |
| world_news | Visual Capitalist | RSS | Infografías evergreen; poco "acontecimiento". Candidata a salir o a `max_items: 5` |
| business | Yahoo Finance, Investing.com, MarketWatch | RSS | Stock tips y tickers, ya rechazados por interests: se pagan igual. Podar a 1 o quitar; `business` tiene 7 fuentes para max 4 |
| business | Reuters Business | web-only | Sin RSS oficial; queda web-only |
| argentina | Infobae, Clarín, Página/12 | web-only | Clarín `rss/lo-ultimo/`, Página/12 `rss/portada` *(verificar)*; Infobae sin RSS público confiable |
| argentina | TN | RSS + web | OK |
| actividades | Pitchfork, Stereogum | RSS | Casi todo releases sin tour (rechazado por interests). `max_items: 10` o excluir títulos que empiecen con "Listen", "Watch", "Stream" o "Hear" |

Claves por feed propuestas (R3, R4): `tier`, `kind`, `max_items`, `exclude_title_patterns`, `exclude_url_patterns`. Todas opcionales y con default = comportamiento actual.
