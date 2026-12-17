"""Unit tests for deterministic radio-script category headers."""

from src.core.config_file import resolve_config_path
from unittest.mock import MagicMock

import yaml

from src.core.audio_maker import AudioMaker
from src.core.llm_editor import EDITOR_SUMMARY_RULE, EDITOR_SYSTEM_PROMPT, BriefingItem
from src.core.radio_script_writer import (
    MAX_PARAGRAPHS_PER_STORY,
    _OUTRO,
    _STORY_DENSITY_RULES,
    _SYSTEM_PROMPT,
    _USER_TEMPLATE,
    RadioScriptWriter,
    _build_intro_line,
    _drop_duplicate_show_open,
    _ordered_category_keys,
    _spoken_category_header,
    _strip_category_headers,
    _strip_leading_greeting,
    assemble_radio_script,
    cap_category_story_paragraphs,
    cap_story_paragraphs,
    count_paragraphs,
    starts_with_greeting,
)
from src.core.weather import DayForecast, WeatherForecast


DISPLAY = {
    "argentina": "Argentina",
    "world_news": "Mundo",
    "investigacion": "Investigación",
    "technology": "Tecnología",
    "ciberseguridad": "Ciberseguridad",
    "science": "Ciencia",
    "business": "Negocios",
    "actividades": "Actividades",
}

CATEGORY_ORDER = [
    "argentina",
    "world_news",
    "investigacion",
    "technology",
    "ciberseguridad",
    "science",
    "business",
    "actividades",
]


def _item(title: str, summary: str, sources=None) -> dict:
    return {
        "title": title,
        "summary": summary,
        "sources": sources or ["Infobae"],
        "urls": ["https://example.com"],
    }


def _flat_llm_copy(_fn=None, error_prefix=""):
    """Simulate an LLM that writes story copy and skips section headers."""
    return (
        "Inflación de febrero.\n\n"
        "Según Infobae, el índice trepó al tres coma nueve por ciento. "
        "El Gobierno evalúa la respuesta."
    )


class _FlatPool:
    def invoke(self, fn, error_prefix=""):
        return _flat_llm_copy(fn, error_prefix)


def _standalone_headers(script: str) -> list[str]:
    """Return short standalone header lines (paragraphs ≤100 chars, single line)."""
    paras = [p.strip() for p in script.split("\n\n") if p.strip()]
    return [p for p in paras if len(p) <= 100 and "\n" not in p and p.endswith(".")]


def test_assemble_injects_headers_in_category_order():
    script = assemble_radio_script(
        "Buenos días. Hoy es viernes.",
        "En Buenos Aires, máxima de dieciocho.",
        [
            ("Argentina", "Inflación de febrero.\n\nSegún Infobae, el índice trepó."),
            ("Mundo", "Tregua en Kiev.\n\nDe acuerdo a Reuters, las partes firmaron."),
        ],
    )
    paras = [p.strip() for p in script.split("\n\n") if p.strip()]
    headers = [p for p in paras if p in {"Argentina.", "Mundo."}]
    assert paras[0].startswith("Buenos días")
    assert "máxima" in paras[1]
    assert headers == ["Argentina.", "Mundo."]
    assert paras[paras.index("Argentina.") + 1].startswith("Inflación")
    assert paras[paras.index("Mundo.") + 1].startswith("Tregua")
    assert paras[-1] == _OUTRO


def test_write_script_injects_headers_even_if_llm_returns_flat_text(monkeypatch):
    monkeypatch.setattr(
        "src.core.radio_script_writer.recommended_max_workers",
        lambda default=4, cap=8: 1,
    )
    redactions = {
        # Deliberately out of category_order to prove we sort explicitly.
        "world_news": [_item("Tregua en Kiev", "Las partes firmaron un alto el fuego.")],
        "argentina": [_item("Inflación de febrero", "El índice trepó al 3,9%.")],
        "science": [],  # empty → no header
    }
    writer = RadioScriptWriter(pool=_FlatPool())
    script = writer.write_script(
        redactions,
        category_display_names=DISPLAY,
        folder_name="20260313-103500",
        category_order=CATEGORY_ORDER,
    )

    paras = [p.strip() for p in script.split("\n\n") if p.strip()]
    headers = [p for p in paras if p in {"Argentina.", "Mundo.", "Ciencia.", "Tecnología."}]
    assert headers == ["Argentina.", "Mundo."], script
    assert paras[0].startswith("Buenos días")
    assert paras[-1] == _OUTRO
    # Headers are short standalone lines (helps TTS _split_into_chunks).
    assert all(len(h) <= 100 and "\n" not in h for h in headers)


def test_write_script_strips_duplicate_llm_headers(monkeypatch):
    monkeypatch.setattr(
        "src.core.radio_script_writer.recommended_max_workers",
        lambda default=4, cap=8: 1,
    )
    class _HeaderPool:
        def invoke(self, fn, error_prefix=""):
            return "Argentina.\n\nInflación de febrero.\n\nSegún Infobae, el índice trepó."

    writer = RadioScriptWriter(pool=_HeaderPool())
    script = writer.write_script(
        {"argentina": [_item("Inflación de febrero", "El índice trepó.")]},
        category_display_names=DISPLAY,
        folder_name="20260313-103500",
        category_order=CATEGORY_ORDER,
    )
    # Exactly one spoken "Argentina." header, injected by code.
    assert script.count("Argentina.") == 1
    paras = [p.strip() for p in script.split("\n\n") if p.strip()]
    assert paras[1] == "Argentina."


def test_ordered_category_keys_follow_config_order():
    data = {"science": [], "argentina": [1], "world_news": [1]}
    assert _ordered_category_keys(data, CATEGORY_ORDER) == [
        "argentina",
        "world_news",
        "science",
    ]


def test_spoken_header_is_short_standalone_line():
    assert _spoken_category_header("Argentina") == "Argentina."
    assert _spoken_category_header("Mundo.") == "Mundo."
    assert _spoken_category_header("Investigación") == "Investigación."


def test_strip_category_headers_removes_known_display_names():
    raw = "Argentina.\n\nInflación de febrero.\n\nMundo.\n\nTregua en Kiev."
    cleaned = _strip_category_headers(raw, DISPLAY.values())
    assert "Argentina." not in cleaned
    assert "Mundo." not in cleaned
    assert "Inflación de febrero." in cleaned
    assert "Tregua en Kiev." in cleaned


def test_density_rules_unchanged():
    """The 2–3 sentence / paper / actividades rules must stay in the prompt."""
    assert "dos a tres oraciones" in _STORY_DENSITY_RULES
    assert "Papers científicos" in _STORY_DENSITY_RULES
    assert "Recomendaciones de actividades" in _STORY_DENSITY_RULES
    assert "una sola oración" in _STORY_DENSITY_RULES
    assert "dos oraciones que mencionen el evento" in _STORY_DENSITY_RULES
    # Hard cap: 2 short paragraphs / ~70–90 words per story (prompt + post-process).
    assert "2 párrafos cortos como mucho" in _STORY_DENSITY_RULES
    assert "2 párrafos cortos como mucho" in _SYSTEM_PROMPT
    assert "2 párrafos cortos como mucho" in _USER_TEMPLATE
    assert "70–90" in _STORY_DENSITY_RULES
    assert "70–90" in _USER_TEMPLATE
    assert "Sin descripciones largas" in _STORY_DENSITY_RULES
    assert "Sin descripciones largas" in _USER_TEMPLATE
    assert MAX_PARAGRAPHS_PER_STORY == 2
    # Model is told not to invent section headers — code injects them.
    assert "NO inventes encabezados de sección" in _SYSTEM_PROMPT
    # Prompt must forbid the variants that still leaked into the spoken open.
    assert "buen día" in _SYSTEM_PROMPT
    assert "Hoy es" in _SYSTEM_PROMPT


def test_count_paragraphs_and_cap_story_helper():
    short = "Titular.\n\nSegún Infobae, pasó esto.\n\nLa consecuencia es X."
    assert count_paragraphs(short) == 3
    assert count_paragraphs("") == 0
    assert count_paragraphs("un solo párrafo") == 1

    long_story = (
        "Titular oral.\n\n"
        "Según Infobae, el hecho central.\n\n"
        "El contexto no obvio.\n\n"
        "Un cuarto párrafo que sobra.\n\n"
        "Un quinto párrafo todavía más largo."
    )
    assert count_paragraphs(long_story) == 5
    capped = cap_story_paragraphs(long_story)
    assert count_paragraphs(capped) == 2
    assert count_paragraphs(capped) <= MAX_PARAGRAPHS_PER_STORY
    assert "contexto no obvio" not in capped
    assert "cuarto párrafo" not in capped
    assert "quinto párrafo" not in capped
    assert capped.startswith("Titular oral.")
    assert "hecho central" in capped


def test_cap_category_keeps_later_stories_and_trims_overlong():
    body = (
        "Inflación de febrero.\n\n"
        "Según Infobae, el índice trepó.\n\n"
        "El Gobierno evalúa la respuesta.\n\n"
        "Un cuarto párrafo de relleno que debe cortarse.\n\n"
        "Tregua en Kiev.\n\n"
        "De acuerdo a Reuters, las partes firmaron."
    )
    capped = cap_category_story_paragraphs(body)
    assert "cuarto párrafo" not in capped
    assert "El Gobierno evalúa" not in capped
    assert "Tregua en Kiev." in capped
    assert "De acuerdo a Reuters" in capped
    # Each story ≤2 paragraphs: 2 (first) + 2 (second).
    assert count_paragraphs(capped) == 4
    first, _, rest = capped.partition("Tregua en Kiev.")
    assert count_paragraphs(first) <= 2
    assert count_paragraphs("Tregua en Kiev." + rest) <= 2


def test_cap_category_does_not_drop_headline_free_items():
    """Without oral headlines, do not treat the whole category as one story."""
    body = (
        "Según Infobae, la inflación trepó al tres coma nueve.\n\n"
        "De acuerdo a Reuters, las partes firmaron un alto el fuego.\n\n"
        "Lo informan The Verge, Nvidia anunció un nuevo acelerador.\n\n"
        "Reportan Nature, el paper describe una nueva técnica.\n\n"
        "Según Time Out, hay un recital el viernes en Niceto."
    )
    assert cap_category_story_paragraphs(body) == body


def test_write_script_caps_overlong_story_to_two_paragraphs(monkeypatch):
    monkeypatch.setattr(
        "src.core.radio_script_writer.recommended_max_workers",
        lambda default=4, cap=8: 1,
    )

    class _LongPool:
        def invoke(self, fn, error_prefix=""):
            return (
                "Inflación de febrero.\n\n"
                "Según Infobae, el índice trepó al tres coma nueve por ciento.\n\n"
                "El Gobierno evalúa la respuesta ante el mercado.\n\n"
                "Los analistas discuten un cuarto párrafo que no debería quedar.\n\n"
                "Ni un quinto párrafo de relleno histórico."
            )

    writer = RadioScriptWriter(pool=_LongPool())
    script = writer.write_script(
        {"argentina": [_item("Inflación de febrero", "El índice trepó.")]},
        category_display_names=DISPLAY,
        folder_name="20260313-103500",
        category_order=CATEGORY_ORDER,
    )
    after_header = script.split("Argentina.", 1)[1]
    story = after_header.split(_OUTRO, 1)[0]
    assert count_paragraphs(story) <= 2, script
    assert "cuarto párrafo" not in script
    assert "quinto párrafo" not in script
    assert "Gobierno evalúa" not in script


def test_editor_prompts_enforce_two_short_paragraphs():
    assert "2 párrafos cortos como mucho" in EDITOR_SUMMARY_RULE
    assert "{summary_rule}" in EDITOR_SYSTEM_PROMPT
    assert "2 párrafos cortos como mucho" in BriefingItem.model_fields["summary"].description


def test_select_forwards_per_category_min_max_and_global_cap(tmp_path, monkeypatch):
    with open(resolve_config_path(), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    assert config["project"]["global_max_stories"] == 24
    assert config["project"]["max_stories_per_category"] == 4
    assert config["project"]["min_stories_per_category"] == 2
    assert config["project"]["max_stories_per_category_overrides"]["technology"] == 5

    import src.stages.select_stories as select_mod

    captured = {}

    class _Curator:
        def select_top_stories(self, clusters, max_stories, *args, **kwargs):
            captured["max_stories"] = max_stories
            captured["limits"] = kwargs.get("limits")
            return []

    monkeypatch.setattr(select_mod, "load_config", lambda: config)
    monkeypatch.setattr(select_mod, "load_all_articles", lambda _dir: [])
    monkeypatch.setattr(select_mod, "LLMClusterMaker", lambda: _Curator())
    monkeypatch.setattr(select_mod, "get_latest_harvest_dir", lambda: str(tmp_path))

    clusters_path = tmp_path / "clusters.json"
    clusters_path.write_text("[]")
    select_mod.run_select(str(tmp_path))
    assert captured["limits"] is not None
    assert captured["limits"].max_per_category == 4
    assert captured["limits"].min_per_category == 2
    assert captured["limits"].global_max == 24
    # max_stories is the prompt ceiling (min of per-cat sum and global_max).
    assert captured["max_stories"] == 24
    assert captured["max_stories"] == captured["limits"].prompt_ceiling()


def test_select_top_stories_hard_caps_per_category():
    """The selection stage enforces max_stories_per_category in code."""
    from src.core.llm_cluster_maker import LLMClusterMaker, NewsCluster, SelectedStory
    from src.core.selection_limits import SelectionLimits

    class _Overselect:
        selected_stories = [
            SelectedStory(cluster_id=f"{i:04d}", category="argentina", reason="x")
            for i in range(50)
        ]

    maker = LLMClusterMaker.__new__(LLMClusterMaker)
    maker._pool = MagicMock()
    maker._pool.invoke.return_value = _Overselect()
    maker.embeddings_model = None

    clusters = [
        NewsCluster(id=f"{i:04d}", topic_summary="tema", article_ids=[i])
        for i in range(50)
    ]
    selected = maker.select_top_stories(
        clusters,
        max_stories=80,
        interests_map={"argentina": "economía"},
        limits=SelectionLimits(max_per_category=4, min_per_category=2, global_max=24),
    )
    assert len(selected) <= 4
    assert all(s.category == "argentina" for s in selected)


def test_split_into_chunks_keeps_category_headers_separate():
    script = assemble_radio_script(
        "Buenos días. Hoy es viernes trece de marzo de dos mil veintiséis, son las diez y treinta y cinco y estas son las últimas noticias.",
        "En Buenos Aires, la jornada arranca con doce grados y se espera una máxima de dieciocho.",
        [
            (
                "Argentina",
                "Inflación de febrero.\n\nSegún Infobae, el índice trepó al tres coma nueve por ciento. El Gobierno evalúa la respuesta.",
            ),
            (
                "Mundo",
                "Tregua en Kiev.\n\nDe acuerdo a Reuters, las partes firmaron un alto el fuego. Los mercados reaccionaron al alza.",
            ),
        ],
    )
    chunks = AudioMaker._split_into_chunks(script)
    assert "Argentina." in chunks
    assert "Mundo." in chunks
    # Header chunks are their own short items, not glued to the following story.
    ar_idx = chunks.index("Argentina.")
    mu_idx = chunks.index("Mundo.")
    assert ar_idx < mu_idx
    assert chunks[ar_idx] == "Argentina."
    assert chunks[mu_idx] == "Mundo."
    assert "Inflación" not in chunks[ar_idx]
    assert "Tregua" not in chunks[mu_idx]


def _assert_single_show_open(script: str, intro: str) -> None:
    """Spoken script has exactly the deterministic intro as its only greeting."""
    paras = [p.strip() for p in script.split("\n\n") if p.strip()]
    assert paras[0] == intro, paras[0]
    assert script.count(intro) == 1
    for para in paras[1:]:
        assert not starts_with_greeting(para), para


def test_strip_leading_greeting_variants():
    weather = "En Buenos Aires, la jornada arranca con doce grados."
    story = "Inflación de febrero.\n\nSegún Infobae, el índice trepó."

    assert _strip_leading_greeting(weather) == weather
    assert _strip_leading_greeting(story) == story
    assert _strip_leading_greeting("") == ""

    # Singular "Buen día" — the variant that still leaked after PR #7.
    assert _strip_leading_greeting(f"Buen día. {weather}") == weather
    assert _strip_leading_greeting(f"Buen día. Hoy es viernes. {weather}") == weather
    assert _strip_leading_greeting(
        "Buen día. Hoy es viernes trece de marzo.\n\n" + weather
    ) == weather

    # Date-only opener without a saludo.
    assert _strip_leading_greeting(f"Hoy es jueves diecisiete de septiembre. {story}") == story
    assert _strip_leading_greeting("Hoy es viernes.\n\n" + story) == story

    # Canonical clone of the code-owned intro.
    clone = (
        "Buenos días. Hoy es viernes trece de marzo de dos mil veintiséis, "
        "son las diez y treinta y cinco y estas son las últimas noticias."
    )
    assert _strip_leading_greeting(f"{clone}\n\n{weather}") == weather
    assert _strip_leading_greeting(f"{clone} {weather}") == weather

    # Punctuation / vocative / inverted exclamation.
    assert _strip_leading_greeting(f"¡Buenos días! {weather}") == weather
    assert _strip_leading_greeting(f"Buenos días, Nacho. {weather}") == weather
    assert _strip_leading_greeting(f"Hola. {story}") == story
    assert _strip_leading_greeting(f"Buenas tardes. {weather}") == weather

    # Weather that mentions "hoy" without being a date greeting stays intact.
    cloudy = "Hoy es un día nublado en Buenos Aires, con máxima de dieciocho."
    assert _strip_leading_greeting(cloudy) == cloudy
    assert not starts_with_greeting(cloudy)
    assert starts_with_greeting("Buen día. Hoy es viernes.")
    assert starts_with_greeting("Hoy es jueves.")
    assert not starts_with_greeting(weather)


def test_assemble_strips_llm_greeting_when_deterministic_intro_exists():
    intro = _build_intro_line("20260313-103500")
    assert intro.startswith("Buenos días")
    assert "Hoy es viernes" in intro

    script = assemble_radio_script(
        intro,
        "Buen día. Hoy es viernes trece de marzo. En Buenos Aires, máxima de dieciocho.",
        [
            (
                "Argentina",
                "Buenos días.\n\nInflación de febrero.\n\nSegún Infobae, el índice trepó.",
            ),
        ],
    )
    _assert_single_show_open(script, intro)
    assert "En Buenos Aires, máxima de dieciocho." in script
    assert "Inflación de febrero." in script
    assert script.count("Buenos días") == 1
    assert "Buen día" not in script
    # Date greeting appears only inside the deterministic intro.
    assert script.lower().count("hoy es") == 1


def test_assemble_strips_greeting_after_category_header():
    intro = _build_intro_line("20260313-103500")
    script = assemble_radio_script(
        intro,
        "",
        [
            (
                "Argentina",
                "Hoy es viernes. Inflación de febrero.\n\nSegún Infobae, el índice trepó.",
            ),
        ],
    )
    _assert_single_show_open(script, intro)
    paras = [p.strip() for p in script.split("\n\n") if p.strip()]
    assert paras[1] == "Argentina."
    assert paras[2].startswith("Inflación de febrero.")


def test_drop_duplicate_show_open_keeps_weather_and_headers():
    intro = _build_intro_line("20260313-103500")
    raw = "\n\n".join(
        [
            intro,
            "Buen día. Hoy es viernes.",
            "En Buenos Aires, máxima de dieciocho.",
            "Argentina.",
            "Inflación de febrero.",
            "Según Infobae, el índice trepó.",
            _OUTRO,
        ]
    )
    cleaned = _drop_duplicate_show_open(raw, intro)
    _assert_single_show_open(cleaned, intro)
    assert "En Buenos Aires, máxima de dieciocho." in cleaned
    assert "Argentina." in cleaned


def test_write_script_keeps_one_greeting_when_llm_reopens(monkeypatch):
    monkeypatch.setattr(
        "src.core.radio_script_writer.recommended_max_workers",
        lambda default=4, cap=8: 1,
    )

    class _DoubleOpenPool:
        def invoke(self, fn, error_prefix=""):
            if "weather" in error_prefix.lower():
                return (
                    "Buen día. Hoy es viernes trece de marzo de dos mil veintiséis. "
                    "En Buenos Aires, la jornada arranca con doce grados y se espera "
                    "una máxima de dieciocho."
                )
            return (
                "Buenos días. Hoy es viernes.\n\n"
                "Inflación de febrero.\n\n"
                "Según Infobae, el índice trepó al tres coma nueve por ciento."
            )

    weather = WeatherForecast(
        location_name="Buenos Aires",
        today=DayForecast(
            date="2026-03-13",
            temp_max=18.0,
            temp_min=12.0,
            precip_prob=10,
            condition="nublado",
        ),
        upcoming=[],
    )
    writer = RadioScriptWriter(pool=_DoubleOpenPool())
    script = writer.write_script(
        {"argentina": [_item("Inflación de febrero", "El índice trepó.")]},
        category_display_names=DISPLAY,
        folder_name="20260313-103500",
        weather=weather,
        category_order=CATEGORY_ORDER,
    )
    intro = _build_intro_line("20260313-103500")
    _assert_single_show_open(script, intro)
    assert "En Buenos Aires, la jornada arranca" in script
    assert "Inflación de febrero." in script
    assert script.count("Buenos días") == 1
    assert "Buen día" not in script


def test_assemble_places_frase_del_dia_after_news_and_before_signoff():
    from src.core.daily_quote import QUOTE_INTRO, DailyQuote

    quote = DailyQuote(
        "descartes-pienso",
        "Pienso, luego existo.",
        "René Descartes",
        "Discurso del método, IV",
    )
    intro = _build_intro_line("20260313-103500")
    script = assemble_radio_script(
        intro,
        "En Buenos Aires, máxima de dieciocho.",
        [
            ("Argentina", "Inflación de febrero.\n\nSegún Infobae, el índice trepó."),
            ("Mundo", "Tregua en Kiev.\n\nDe acuerdo a Reuters, las partes firmaron."),
        ],
        daily_quote=quote,
    )
    paras = [p.strip() for p in script.split("\n\n") if p.strip()]
    closing = "Y para terminar, una frase de René Descartes: «Pienso, luego existo.»"
    _assert_single_show_open(script, intro)
    assert script.count(_OUTRO) == 1
    assert paras[-1] == _OUTRO
    assert paras[-2] == closing
    assert QUOTE_INTRO not in script
    assert "Discurso del método" not in script
    assert paras.index("Según Infobae, el índice trepó.") < paras.index(closing)
    assert paras.index("De acuerdo a Reuters, las partes firmaron.") < paras.index(closing)
    assert paras.index(closing) < paras.index(_OUTRO)


def test_write_script_replaces_invented_quote_with_catalog_line(monkeypatch):
    from src.core.daily_quote import QUOTE_INTRO, DailyQuote

    monkeypatch.setattr(
        "src.core.radio_script_writer.recommended_max_workers",
        lambda default=4, cap=8: 1,
    )

    class _InventedQuotePool:
        def invoke(self, fn, error_prefix=""):
            return (
                "Inflación de febrero.\n\n"
                "Según Infobae, el índice trepó.\n\n"
                "Para cerrar, la frase del día:\n\n"
                "«Cita inventada por el modelo.» Nadie."
            )

    quote = DailyQuote(
        "descartes-pienso",
        "Pienso, luego existo.",
        "René Descartes",
        "Discurso del método, IV",
    )
    writer = RadioScriptWriter(pool=_InventedQuotePool())
    script = writer.write_script(
        {"argentina": [_item("Inflación de febrero", "El índice trepó.")]},
        category_display_names=DISPLAY,
        folder_name="20260313-103500",
        category_order=CATEGORY_ORDER,
        daily_quote=quote,
    )
    intro = _build_intro_line("20260313-103500")
    _assert_single_show_open(script, intro)
    assert script.count(_OUTRO) == 1
    assert QUOTE_INTRO not in script
    assert "Cita inventada" not in script
    assert "Y para terminar, una frase de René Descartes: «Pienso, luego existo.»" in script
    assert script.strip().endswith(_OUTRO)


def test_prompt_forbids_a_model_written_frase_del_dia():
    assert "frase del día" in _SYSTEM_PROMPT
    assert "ni una frase del día" in _SYSTEM_PROMPT
