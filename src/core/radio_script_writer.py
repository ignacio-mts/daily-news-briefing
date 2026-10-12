import re
import calendar
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any, Iterable, Sequence, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.core.daily_quote import DailyQuote, is_quote_intro, quote_paragraphs
from src.core.provider_pool import build_provider_pool, recommended_max_workers
from src.core.weather import WeatherForecast, format_for_script

logger = logging.getLogger("news_briefing")

_OUTRO = "Este fue el Estado de las cosas, hasta la próxima edición."

# Hard cap: long story blocks degrade TTS and blow the short-format briefing.
# Target spoken length per story: ~70–90 words (oral headline + one development graf).
MAX_PARAGRAPHS_PER_STORY = 2

# Shared density / style rules. Do not loosen the 2–3 sentence / paper /
# actividades constraints — they are the product voice of the briefing.
# The 2-paragraph / ~70–90 word ceiling is a HARD limit (prompt + post-process).
_STORY_DENSITY_RULES = """\
- Antes de cada noticia, poné una línea titular oral corta que anticipe el tema — máximo ocho palabras, como si fuera el zócalo de un noticiero. Ejemplos: "Inflación de febrero." / "Milei en Madrid." / "Nvidia apuesta a la IA abierta." Esa línea va sola, seguida de una pausa implícita (punto y aparte), y después el desarrollo.
- Justo después del titular oral y antes del desarrollo, atribuí la fuente con una frase corta que mencione los medios que reportaron la noticia. Usá fórmulas variadas para no repetir siempre la misma: "Según Infobae y Página 12,", "Reportan Clarín y La Nación,", "Lo informan TN, Ámbito y Perfil,", "De acuerdo a Reuters,". Si hay un solo medio, citalo igual ("Según Infobae,"). Si hay más de tres medios, mencioná los dos o tres más relevantes y cerrá con "entre otros". Esta atribución va integrada con la oración del desarrollo, no en una línea aparte.
- Sin filler ("acá te contamos", "seguí con nosotros", "como siempre"): cada oración tiene que aportar información.
- {reader_profile_rule}
- HARD LIMIT de extensión por noticia: 2 párrafos cortos como mucho (incluido el titular oral), equivalente a unas 70–90 palabras. Sin descripciones largas y sin un tercer párrafo. Dos razones: formato corto del briefing (~10 minutos) y la voz TTS se degrada en audios largos. El primer párrafo es el titular oral; el segundo junta atribución, hecho central, contexto no obvio y consecuencia en dos a tres oraciones. Tratá a todas las historias con la misma profundidad — si pasaron el filtro de selección, merecen el mismo espacio. Excepciones por tipo de contenido (no por importancia):
  * **Papers científicos** (de fuentes como Nature, The Lancet, NEJM, HuggingFace Papers, Nature Medicine): una sola oración con título, autor o institución principal y el aporte central. No desarrolles.
  * **Recomendaciones de actividades** (de fuentes como MalevaMag, Time Out, Indie Hoy): dos oraciones que mencionen el evento, lugar y fecha si está disponible. Sumá siempre la fuente.
- Voseo natural pero sobrio. El tono es el de un corresponsal, no el de un animador.
- Convertí números y siglas en formas hablables ("el tres coma nueve por ciento", "la inteligencia artificial").
- No incluyas indicaciones de dirección, corchetes ni anotaciones."""

_SYSTEM_PROMPT = """Sos el conductor del resumen diario de noticias. El estilo es el del Financial Times Daily Briefing: directo, denso en información, sin relleno.

Reglas estrictas:
- El saludo, la fecha, la hora, el clima, los encabezados de categoría, la frase del día y el cierre se agregan en código. NO escribas ningún saludo ("buenos días", "buen día", "buenas tardes", "buenas noches", "hola"), ni la fecha ("Hoy es lunes/martes/..."), ni la hora, ni un bloque de clima, ni el nombre de la categoría, ni una frase del día o cita de cierre, ni la oración de cierre. Empezá directo por las noticias.
- NO inventes encabezados de sección ("Argentina.", "Mundo.", "Tecnología.", etc.): el código los inserta. Escribí SOLO los bloques de noticias de esta categoría.
""" + _STORY_DENSITY_RULES

_USER_TEMPLATE = """Convertí estas noticias en un guión de audio conciso en español rioplatense. Solo las noticias, sin nombre de categoría.

HARD LIMIT: cada noticia = 2 párrafos cortos como mucho (titular oral + un párrafo de desarrollo, ~70–90 palabras). Sin descripciones largas. El audio TTS se degrada si el bloque es largo.

{news_content}

Guión listo para locutar, sin anotaciones."""

_WEATHER_SYSTEM = """Sos el conductor del resumen diario de noticias. Escribí SOLO el bloque corto del clima, en dos o tres oraciones máximo, sonando natural (por ejemplo: 'En Buenos Aires, la jornada arranca con X grados y se espera una máxima de Y, con cielo Z. Para los próximos días...'). Mencioná la máxima, la mínima y la condición de hoy, y resumí brevemente qué se espera mañana y los días siguientes. Usá grados Celsius (no Fahrenheit).
No escribas saludo, fecha ("Hoy es..."), hora, noticias, frase del día ni cierre. Voseo natural pero sobrio."""

_WEATHER_USER = """Datos del clima:

{weather_block}

Bloque de clima listo para locutar, sin anotaciones."""

_DAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_MONTHS_ES = [
    "", "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
]

# Spanish number words 0–59, used to spell out hours/minutes so the LLM/TTS
# never has to interpret raw digits like "10:06" (which can be misread as
# "dieciséis" / 16).
_NUMBERS_ES = {
    0: "cero", 1: "una", 2: "dos", 3: "tres", 4: "cuatro", 5: "cinco",
    6: "seis", 7: "siete", 8: "ocho", 9: "nueve", 10: "diez", 11: "once",
    12: "doce", 13: "trece", 14: "catorce", 15: "quince", 16: "dieciséis",
    17: "diecisiete", 18: "dieciocho", 19: "diecinueve", 20: "veinte",
    21: "veintiuno", 22: "veintidós", 23: "veintitrés", 24: "veinticuatro",
    25: "veinticinco", 26: "veintiséis", 27: "veintisiete", 28: "veintiocho",
    29: "veintinueve", 30: "treinta",
}


def _spell_minutes(minute: int) -> str:
    if minute in _NUMBERS_ES:
        return _NUMBERS_ES[minute]
    if 31 <= minute <= 59:
        tens = (minute // 10) * 10
        units = minute % 10
        tens_word = {30: "treinta", 40: "cuarenta", 50: "cincuenta"}[tens]
        if units == 0:
            return tens_word
        return f"{tens_word} y {_NUMBERS_ES[units]}"
    return str(minute)


def _build_intro_line(folder_name: str) -> str:
    """Parses a folder name like '20260313-103500' into a spoken intro line.

    The time is spelled out in Spanish words to avoid TTS/LLM misreadings
    of digit pairs (e.g. "10:06" being misread as 16).
    """
    year   = int(folder_name[0:4])
    month  = int(folder_name[4:6])
    day    = int(folder_name[6:8])
    hour   = int(folder_name[9:11])
    minute = int(folder_name[11:13])

    # This is a morning briefing: the GitHub cron generates it at ~05:07 ART
    # (08:07 UTC), and it's meant to be read first thing in the day. The
    # greeting is derived from the briefing's own ART timestamp (the folder
    # name is always stamped in America/Argentina/Buenos_Aires by harvest), so
    # it does NOT depend on wherever the pipeline happens to run. Treat the
    # whole pre-noon window (incl. the early-morning generation hour) as
    # "Buenos días" so a 05:xx run never greets with "Buenas noches".
    if hour < 12:
        saludo = "Buenos días"
    elif hour < 20:
        saludo = "Buenas tardes"
    else:
        saludo = "Buenas noches"

    day_name   = _DAYS_ES[calendar.weekday(year, month, day)]
    month_name = _MONTHS_ES[month]

    # 12-hour conversion for natural Spanish ("la una", "las dos", ..., "las doce")
    display_hour = hour % 12
    if display_hour == 0:
        display_hour = 12
    hour_word = _NUMBERS_ES[display_hour]
    article = "la" if display_hour == 1 else "las"

    if minute == 0:
        time_phrase = f"{article} {hour_word} en punto"
    else:
        time_phrase = f"{article} {hour_word} y {_spell_minutes(minute)}"

    return (
        f"{saludo}. Hoy es {day_name} {day} de {month_name} de {year}, "
        f"son {time_phrase} y estas son las últimas noticias."
    )


# Spoken show-open the LLM still invents even when the prompt forbids it.
# Keep this broader than the canonical "Buenos días" — production scripts have
# opened with "Buen día" / "Hoy es..." after the deterministic intro.
_WEEKDAY_GREETING = r"lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo"
_SALUDO = (
    r"(?:buen(?:os)?\s+d[ií]as?|buenas\s+(?:tardes|noches)|hola|bienvenid[oa]s?)"
    r"(?:\s+(?:a\s+tod[oa]s(?:\s+y\s+tod[oa]s)?|nacho))?"
    r"(?:\s*,\s*nacho)?"
)
_LEADING_PUNCT = r"[\s¡¿\"'«#*_]*"

# Full clone of the code-owned intro, cut only in the first paragraph so a
# later "últimas noticias" in a story cannot swallow the whole script.
_FULL_INTRO_CLONE_RE = re.compile(
    rf"^{_LEADING_PUNCT}{_SALUDO}[.!]?\s+Hoy\s+es\b[^\n]*?[uú]ltimas\s+noticias[.!]?\s*",
    re.IGNORECASE,
)

# One leading greeting / date / clock / show-open sentence (or prefix).
_LEADING_GREETING_RE = re.compile(
    rf"""
    ^{_LEADING_PUNCT}
    (?:
        {_SALUDO}
        |
        hoy\s+es\s+(?:{_WEEKDAY_GREETING}|\d+)\b[^\n.]*
        |
        son\s+las?\s+\w+[^\n.]*
        |
        (?:y\s+)?estas\s+son\s+las\s+[uú]ltimas\s+noticias
        |
        este\s+es\s+el\s+estado\s+de\s+las\s+cosas[^\n.]*
    )
    [!,.…]*
    \s*
    """,
    re.IGNORECASE | re.VERBOSE,
)


def starts_with_greeting(text: str) -> bool:
    """True if `text` opens with a saludo / spoken date / show-open."""
    s = (text or "").lstrip()
    if not s:
        return False
    return bool(_FULL_INTRO_CLONE_RE.match(s) or _LEADING_GREETING_RE.match(s))


def _strip_leading_greeting(script: str) -> str:
    """Drop every leading saludo/fecha/hora the LLM emitted.

    The intro (saludo + fecha + hora) is owned by code and prepended later.
    Strip consecutive greeting sentences — not just the first — so
    "Buen día. Hoy es viernes. En Buenos Aires..." loses both openers and
    keeps the weather. Stop at the first non-greeting sentence so real copy
    (clima, titular) is preserved.
    """
    s = (script or "").lstrip()
    if not s:
        return ""

    first_para, sep, rest = s.partition("\n\n")
    m = _FULL_INTRO_CLONE_RE.match(first_para)
    if m:
        leftover = first_para[m.end():].lstrip()
        s = leftover + ((sep + rest) if leftover else ("\n\n" + rest if rest else ""))
        s = s.lstrip()

    # Keep cutting greeting prefixes until the remainder is real content.
    guard = 0
    while s and guard < 8:
        m = _LEADING_GREETING_RE.match(s)
        if not m or m.end() == 0:
            break
        s = s[m.end():].lstrip(" \t")
        s = s.lstrip("\n")
        guard += 1
    return s


def _looks_like_section_header(para: str) -> bool:
    """Standalone category announcement, not a greeting or oral headline story."""
    s = (para or "").strip()
    if not s or "\n" in s or len(s) > 40:
        return False
    if starts_with_greeting(s):
        return False
    return bool(re.fullmatch(r"[\wÁÉÍÓÚÑáéíóúñ ]+\.", s))


def _drop_duplicate_show_open(script: str, intro_line: str) -> str:
    """Keep the deterministic intro; strip any extra greeting after it.

    Walks paragraphs after the code-owned show-open. Category headers are
    left in place. Pure greeting paragraphs are dropped; mixed paragraphs
    lose only the leading saludo/fecha.
    """
    intro = (intro_line or "").strip()
    if not intro:
        return script
    paras = split_paragraphs(script)
    if not paras:
        return script

    if paras[0] == intro:
        out = [intro]
        start = 1
    else:
        out = []
        start = 0

    stripping = True
    for para in paras[start:]:
        if not stripping:
            out.append(para)
            continue
        if para == _OUTRO:
            out.append(para)
            stripping = False
            continue
        if _looks_like_section_header(para):
            out.append(para)
            continue
        cleaned = _strip_leading_greeting(para)
        if cleaned:
            out.append(cleaned)
            stripping = False
    if not out:
        return intro
    return "\n\n".join(out)


def _spoken_category_header(display_name: str) -> str:
    """Short standalone spoken header, e.g. 'Argentina.' / 'Mundo.'"""
    name = (display_name or "").strip().rstrip(".")
    if not name:
        return ""
    return f"{name}."


def _display_name_for(category: str, display: Dict[str, str] | None) -> str:
    display = display or {}
    if category in display and display[category]:
        return str(display[category]).strip()
    return category.replace("_", " ").title()


def _ordered_category_keys(
    redactions_data: Dict[str, List[Dict[str, Any]]],
    category_order: Sequence[str] | None,
) -> List[str]:
    """Return category keys in `category_order`, then any leftovers."""
    order = list(category_order or [])
    seen: set[str] = set()
    keys: List[str] = []
    for key in order:
        if key in redactions_data:
            keys.append(key)
            seen.add(key)
    for key in redactions_data:
        if key not in seen:
            keys.append(key)
    return keys


def _strip_outro(script: str) -> str:
    """Drop a trailing canonical closing line if the LLM emitted one."""
    return re.sub(
        r"\s*Este fue el Estado de las cosas, hasta la próxima edición\.?\s*$",
        "",
        script.strip(),
        flags=re.IGNORECASE,
    ).strip()


_INVENTED_QUOTE_INTRO_RE = re.compile(
    r"^\s*para cerrar,?\s+la frase del d[ií]a\s*:?\s*",
    re.IGNORECASE,
)


def _strip_invented_daily_quote(script: str) -> str:
    """Drop a trailing frase del día the model invented.

    The closing quote is owned by code and comes from the curated catalog.
    Only a block that *opens* with the intro is removed, so a story that
    merely mentions the words stays.
    """
    paras = split_paragraphs(script)
    changed = True
    while paras and changed:
        changed = False
        if is_quote_intro(paras[-1]):
            paras.pop()
            changed = True
            continue
        without_intro = _INVENTED_QUOTE_INTRO_RE.sub("", paras[-1]).strip()
        if without_intro != paras[-1].strip() and (
            not without_intro or without_intro.startswith(("«", '"', "“"))
        ):
            paras.pop()
            changed = True
            continue
        # Intro on its own line, then the invented quotation.
        if len(paras) >= 2 and is_quote_intro(paras[-2]):
            del paras[-2:]
            changed = True
    return "\n\n".join(paras)


def _strip_category_headers(script: str, display_names: Iterable[str]) -> str:
    """Remove standalone spoken category headers the LLM may have invented."""
    names = []
    for raw in display_names:
        name = (raw or "").strip().rstrip(".")
        if name:
            names.append(re.escape(name))
    if not names:
        return script
    pattern = re.compile(
        rf"^(?:{'|'.join(names)})\.\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    cleaned = pattern.sub("", script)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


_ATTRIBUTION_STARTS = (
    "según ",
    "reportan ",
    "lo informan ",
    "de acuerdo ",
    "informa ",
)


def split_paragraphs(text: str) -> List[str]:
    """Split script copy on blank lines, dropping empty blocks."""
    return [p.strip() for p in re.split(r"\n\n+", (text or "").strip()) if p.strip()]


def count_paragraphs(text: str) -> int:
    """Count non-empty paragraphs separated by blank lines."""
    return len(split_paragraphs(text))


def _starts_with_attribution(para: str) -> bool:
    return (para or "").strip().lower().startswith(_ATTRIBUTION_STARTS)


def _is_oral_headline(para: str) -> bool:
    """True for a short standalone oral headline (≤8 words), not an attribution line."""
    s = (para or "").strip()
    if not s or "\n" in s:
        return False
    if _starts_with_attribution(s):
        return False
    words = s.split()
    return len(words) <= 8 and len(s) <= 100


def _is_story_start(para: str, next_para: str | None) -> bool:
    """A new story is a short titular immediately followed by a source attribution.

    Short body sentences ("El Gobierno evalúa la respuesta.") must not start a
    new story, or extra paragraphs would survive the 2-paragraph cap.
    """
    if not _is_oral_headline(para):
        return False
    # A trailing short line is leftover body, not a new story. A real story
    # opener is a titular immediately followed by a source attribution.
    if next_para is None:
        return False
    return _starts_with_attribution(next_para)


def cap_story_paragraphs(
    text: str,
    max_paragraphs: int = MAX_PARAGRAPHS_PER_STORY,
) -> str:
    """Truncate a single story block to at most `max_paragraphs` paragraphs."""
    paras = split_paragraphs(text)
    if not paras:
        return ""
    return "\n\n".join(paras[:max_paragraphs])


def iter_story_paragraph_groups(body: str) -> List[List[str]]:
    """Group a category body into stories (titular + attribution starts a story)."""
    paras = split_paragraphs(body)
    if not paras:
        return []
    starts = [
        i
        for i, para in enumerate(paras)
        if _is_story_start(para, paras[i + 1] if i + 1 < len(paras) else None)
    ]
    if not starts:
        return [paras]
    groups: List[List[str]] = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(paras)
        groups.append(paras[start:end])
    if starts[0] > 0:
        groups[0] = paras[: starts[0]] + groups[0]
    return groups


def cap_category_story_paragraphs(
    body: str,
    max_paragraphs: int = MAX_PARAGRAPHS_PER_STORY,
) -> str:
    """Cap each detected story in a category block to `max_paragraphs`.

    Stories are split on short oral headlines (the format the writer prompt
    requires). If no headlines are found, leave the block intact rather than
    treating the whole category as one story and dropping later items.
    """
    groups = iter_story_paragraph_groups(body)
    if not groups:
        return ""
    only_group = groups[0]
    if len(groups) == 1 and not (only_group and _is_oral_headline(only_group[0])):
        return "\n\n".join(split_paragraphs(body))
    capped: List[str] = []
    for group in groups:
        capped.extend(group[:max_paragraphs])
    return "\n\n".join(capped)


def _format_items_for_prompt(items: List[Dict[str, Any]]) -> str:
    news_parts: List[str] = []
    for i, item in enumerate(items, 1):
        news_parts.append(f"{i}. {item.get('title', '').strip()}")
        sources = item.get("sources") or []
        if sources:
            news_parts.append(f"Fuentes: {', '.join(sources)}")
        summary = item.get("summary", "").strip()
        if summary:
            news_parts.append(summary)
        news_parts.append("")
    return "\n".join(news_parts).strip()


def assemble_radio_script(
    intro_line: str,
    weather_copy: str,
    category_blocks: Sequence[Tuple[str, str]],
    outro: str = _OUTRO,
    daily_quote: DailyQuote | None = None,
) -> str:
    """Build the final spoken script with deterministic section headers.

    Each non-empty category becomes a short standalone header line
    (`Argentina.`) followed by that category's story copy. Intro, weather,
    the frase del día and the outro are owned by code. The quote sits after
    every news section and before the single sign-off.
    """
    intro = (intro_line or "").strip()
    weather = (weather_copy or "").strip()
    # The show-open is owned by code. If it exists, strip any saludo/fecha the
    # LLM still put at the start of weather or the first story block.
    if intro:
        weather = _strip_leading_greeting(weather)
        category_blocks = [
            (name, _strip_leading_greeting(body or ""))
            for name, body in category_blocks
        ]

    parts: List[str] = []
    if intro:
        parts.append(intro)
    if weather:
        parts.append(weather)
    for display_name, body in category_blocks:
        body = (body or "").strip()
        if not body:
            continue
        header = _spoken_category_header(display_name)
        if header:
            parts.append(header)
        parts.append(body)
    if daily_quote is not None:
        parts.extend(quote_paragraphs(daily_quote))
    parts.append(outro)
    script = "\n\n".join(parts)
    if intro:
        script = _drop_duplicate_show_open(script, intro)
    return script


def _clean_llm_copy(text: str, display_names: Iterable[str]) -> str:
    cleaned = _strip_leading_greeting(text or "")
    cleaned = _strip_category_headers(cleaned, display_names)
    cleaned = _strip_outro(cleaned)
    return _strip_invented_daily_quote(cleaned)


class RadioScriptWriter:
    """
    Uses an LLM to rewrite structured briefing items into a natural,
    conversational radio script in Español Rioplatense.
    """

    def __init__(self, model_name: str = "gemini-flash-latest", pool=None):
        # Routes through OpenRouter chain: Qwen3 → DeepSeek → Gemini Flash → GPT-4o-mini.
        # `pool` is injectable so unit tests can skip real provider setup.
        self._pool = pool if pool is not None else build_provider_pool(temperature=0.7)

    def _invoke_text(self, prompt: ChatPromptTemplate, invoke_input: dict, error_prefix: str) -> str:
        return self._pool.invoke(
            lambda p: (prompt | p.llm | StrOutputParser()).invoke(invoke_input),
            error_prefix=error_prefix,
        )

    def _write_weather(self, weather: WeatherForecast) -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system", _WEATHER_SYSTEM),
            ("user", _WEATHER_USER),
        ])
        raw = self._invoke_text(
            prompt,
            {"weather_block": format_for_script(weather)},
            error_prefix="Radio script weather: ",
        )
        return raw.strip()

    def _write_category_stories(
        self,
        items: List[Dict[str, Any]],
        reader_profile_rule: str,
    ) -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system", _SYSTEM_PROMPT),
            ("user", _USER_TEMPLATE),
        ])
        raw = self._invoke_text(
            prompt,
            {
                "news_content": _format_items_for_prompt(items),
                "reader_profile_rule": reader_profile_rule,
            },
            error_prefix="Radio script: ",
        )
        return raw.strip()

    def write_script(
        self,
        redactions_data: Dict[str, List[Dict[str, Any]]],
        category_display_names: Dict[str, str] = None,
        folder_name: str = None,
        weather: WeatherForecast | None = None,
        reader_profile: str = "",
        category_order: Sequence[str] | None = None,
        daily_quote: DailyQuote | None = None,
    ) -> str:
        """
        Takes the redactions dict (category -> list of BriefingItem dicts)
        and returns a natural radio script string ready for TTS.
        folder_name: timestamp folder like '20260313-103500', used for the intro line.
        weather: optional forecast prepended right after the greeting.
        category_order: explicit section order (from project.category_order).
        """
        display = category_display_names or {}
        intro_line = _build_intro_line(folder_name) if folder_name else ""
        display_names = [
            _display_name_for(cat, display)
            for cat in _ordered_category_keys(redactions_data, category_order)
        ]

        if reader_profile and reader_profile.strip():
            reader_profile_rule = (
                "Escribí para este oyente concreto — calibrá qué dar por sabido y qué "
                f"explicar: {reader_profile.strip()}"
            )
        else:
            reader_profile_rule = "Escribí para un oyente informado, sin explicar lo obvio."

        ordered_keys = _ordered_category_keys(redactions_data, category_order)
        jobs: List[Tuple[str, str, List[Dict[str, Any]]]] = []
        # ("weather", "", []) or ("category", key, items)
        if weather is not None:
            jobs.append(("weather", "", []))
        for key in ordered_keys:
            items = redactions_data.get(key) or []
            if items:
                jobs.append(("category", key, items))

        weather_copy = ""
        stories_by_cat: Dict[str, str] = {}

        def _run_job(job):
            kind, key, items = job
            if kind == "weather":
                return kind, key, self._write_weather(weather)
            return kind, key, self._write_category_stories(items, reader_profile_rule)

        n_cats = sum(1 for kind, _, _ in jobs if kind == "category")
        logger.info(
            f"Generating radio script ({n_cats} categor"
            f"{'y' if n_cats == 1 else 'ies'}"
            f"{' + weather' if weather is not None else ''}) with LLM..."
        )

        if not jobs:
            script = assemble_radio_script(intro_line, "", [], daily_quote=daily_quote)
            logger.info(f"Radio script generated ({len(script)} chars)")
            return script

        workers = recommended_max_workers(default=4, cap=8)
        workers = min(workers, len(jobs))
        if workers <= 1:
            results = [_run_job(job) for job in jobs]
        else:
            results = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {executor.submit(_run_job, job): job for job in jobs}
                for future in as_completed(futures):
                    results.append(future.result())

        for kind, key, text in results:
            cleaned = _clean_llm_copy(text, display_names)
            if kind == "weather":
                weather_copy = cleaned
            else:
                stories_by_cat[key] = cap_category_story_paragraphs(cleaned)

        category_blocks: List[Tuple[str, str]] = []
        for key in ordered_keys:
            body = stories_by_cat.get(key, "").strip()
            if not body:
                continue
            category_blocks.append((_display_name_for(key, display), body))

        script = assemble_radio_script(
            intro_line, weather_copy, category_blocks, daily_quote=daily_quote
        )

        logger.info(f"Radio script generated ({len(script)} chars)")
        return script
