"""Unit tests for deterministic radio-script category headers."""

from unittest.mock import MagicMock

import yaml

from src.core.audio_maker import AudioMaker
from src.core.radio_script_writer import (
    _OUTRO,
    _STORY_DENSITY_RULES,
    _SYSTEM_PROMPT,
    RadioScriptWriter,
    _ordered_category_keys,
    _spoken_category_header,
    _strip_category_headers,
    assemble_radio_script,
)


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
    # Model is told not to invent section headers — code injects them.
    assert "NO inventes encabezados de sección" in _SYSTEM_PROMPT


def test_select_forwards_per_category_min_max_not_global_cap(tmp_path, monkeypatch):
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    assert "global_max_stories" not in config["project"]
    assert config["project"]["max_stories_per_category"] == 10
    assert config["project"]["min_stories_per_category"] == 3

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
    assert captured["limits"].max_per_category == 10
    assert captured["limits"].min_per_category == 3
    # max_stories is only a loose prompt ceiling (cats × max), not an enforced trim.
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
        limits=SelectionLimits(max_per_category=10, min_per_category=3),
    )
    assert len(selected) <= 10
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
