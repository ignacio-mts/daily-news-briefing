"""Frase del día: curated catalog, 60-day reuse window, script and PDF close."""

import json
import threading
from datetime import date, timedelta

import pytest
from jinja2 import BaseLoader, Environment

from src.core.daily_quote import (
    QUOTE_INTRO,
    QUOTE_REUSE_WINDOW_DAYS,
    QUOTES,
    DailyQuote,
    format_closing_quote_fallback,
    is_quote_intro,
    is_standalone_quote_lead_in,
    quote_for_briefing,
    quote_is_moderation_sensitive,
    quote_paragraphs,
    reword_closing_quote,
    select_daily_quote,
    spoken_quote,
    text_has_moderation_stem,
)
from src.core.pdf_maker import BRIEFING_TEMPLATE
from src.core.radio_script_writer import _OUTRO, _build_intro_line, assemble_radio_script


def test_catalog_is_curated_attributed_and_covers_the_window():
    ids = [quote.id for quote in QUOTES]
    texts = [quote.text for quote in QUOTES]
    assert len(QUOTES) >= QUOTE_REUSE_WINDOW_DAYS + 1
    assert len(ids) == len(set(ids))
    assert len(texts) == len(set(texts))
    for quote in QUOTES:
        assert quote.text.strip()
        assert quote.author.strip()
        assert quote.source.strip()
        assert not quote.text.startswith("«")
        # Spoken copy is the line and the author, never the bibliographic note.
        spoken = spoken_quote(quote)
        assert quote.author in spoken
        assert quote.text in spoken
        assert quote.source not in spoken


def test_spoken_intro_is_the_closing_line():
    # The old lead-in stays recognizable so a model-written close can be stripped,
    # but it is no longer a spoken paragraph of its own.
    assert QUOTE_INTRO == "Para cerrar, la frase del día:"
    quote = next(q for q in QUOTES if q.id == "descartes-pienso")
    assert spoken_quote(quote) == "«Pienso, luego existo.» René Descartes."
    closing = "Y para terminar, una frase de René Descartes: «Pienso, luego existo.»"
    assert quote_paragraphs(quote) == [closing]
    assert is_quote_intro(closing)
    assert not is_standalone_quote_lead_in(closing)
    assert is_standalone_quote_lead_in(QUOTE_INTRO)
    epicteto = next(q for q in QUOTES if q.id == "epicteto-enquiridion-juicios")
    line = quote_paragraphs(epicteto)[0]
    assert line.startswith("Y para terminar, una frase de Epicteto:")
    assert f"«{epicteto.text}»" in line
    assert "Para cerrar" not in line
    fallback = reword_closing_quote(line)
    assert fallback == format_closing_quote_fallback(epicteto.author, f"«{epicteto.text}»")
    assert f"«{epicteto.text}»" in fallback
    assert fallback != line
    assert "Para cerrar" not in fallback


def test_select_skips_quotes_used_inside_the_window_and_replays_the_same_day():
    quotes = [
        DailyQuote("old", "Vieja.", "Una", "fuente"),
        DailyQuote("recent", "Reciente.", "Otra", "fuente"),
        DailyQuote("fresh", "Nueva.", "Tercera", "fuente"),
    ]
    on = date(2026, 6, 1)
    history = [
        {"date": (on - timedelta(days=61)).isoformat(), "id": "old"},
        {"date": (on - timedelta(days=60)).isoformat(), "id": "recent"},
    ]
    # 61 days ago is eligible again and is first in the catalog.
    assert select_daily_quote(on, history, quotes=quotes).id == "old"
    # Exactly 60 days ago is still inside the window.
    assert select_daily_quote(
        on,
        [{"date": (on - timedelta(days=60)).isoformat(), "id": "old"}],
        quotes=quotes,
    ).id == "recent"

    # A second run the same morning keeps the quote already recorded.
    assert select_daily_quote(
        on,
        [{"date": on.isoformat(), "id": "fresh"}],
        quotes=quotes,
    ).id == "fresh"


def test_exhausted_window_reuses_the_oldest():
    quotes = [
        DailyQuote("a", "Uno.", "A", "s"),
        DailyQuote("b", "Dos.", "B", "s"),
    ]
    on = date(2026, 3, 13)
    history = [
        {"date": "2026-03-01", "id": "a"},
        {"date": "2026-03-10", "id": "b"},
    ]
    assert select_daily_quote(on, history, quotes=quotes).id == "a"


def test_sixty_following_days_do_not_repeat_then_the_oldest_returns():
    start = date(2026, 1, 1)
    history: list[dict] = []
    seen: list[str] = []
    for offset in range(QUOTE_REUSE_WINDOW_DAYS + 1):
        on = start + timedelta(days=offset)
        quote = select_daily_quote(on, history)
        assert quote.id not in seen
        seen.append(quote.id)
        history.append({"date": on.isoformat(), "id": quote.id})
    again = select_daily_quote(start + timedelta(days=QUOTE_REUSE_WINDOW_DAYS + 1), history)
    assert again.id == seen[0]


def test_quote_history_is_idempotent_per_day_and_prunes(tmp_path):
    path = tmp_path / "quote_history.jsonl"
    quotes = QUOTES[:3]
    first = quote_for_briefing("20260101-080000", path=str(path), quotes=quotes, window_days=60)
    second = quote_for_briefing("20260101-180000", path=str(path), quotes=quotes, window_days=60)
    assert second.id == first.id
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"date": "2026-01-01", "id": first.id}

    later = quote_for_briefing("20260102-080000", path=str(path), quotes=quotes, window_days=60)
    assert later.id != first.id
    stored = [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [entry["date"] for entry in stored] == ["2026-01-01", "2026-01-02"]

    # An entry older than the window is dropped the next time we save.
    path.write_text(
        "\n".join(
            [
                json.dumps({"date": "2025-01-01", "id": quotes[2].id}),
                json.dumps({"date": "2026-01-02", "id": later.id}),
                "not json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    again = quote_for_briefing("20260102-090000", path=str(path), quotes=quotes, window_days=60)
    assert again.id == later.id
    kept = [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert kept == [{"date": "2026-01-02", "id": later.id}]


def test_parallel_runs_record_a_single_quote_for_the_day(tmp_path):
    path = tmp_path / "quote_history.jsonl"
    found: list[str] = []

    def _pick():
        found.append(quote_for_briefing("20260313-103500", path=str(path)).id)

    threads = [threading.Thread(target=_pick) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(set(found)) == 1
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1


# Spoken lines OpenRouter TTS has rejected, or that use the same stems
# (vida/vivir, matar, …). They stay in the catalog; selection must skip them.
_MODERATION_BLOCKED_IDS = {
    "socrates-apologia-vida",
    "marco-aurelio-diez-mil",
    "nietzsche-fuerte",
    "garcia-marquez-recuerda",
    "einstein-bicicleta",
    "darwin-amor",
    "keller-aventura",
    "thoreau-bosques",
}


@pytest.mark.parametrize(
    "text",
    [
        "vida",
        "Una vida sin examen no merece ser vivida.",
        "vivir",
        "murió",
        "la muerte",
        "morir",
        "matar",
        "no me mata",
        "suicidio",
        "sangre",
    ],
)
def test_moderation_stems_match_the_words_tts_rejects(text):
    assert text_has_moderation_stem(text)


@pytest.mark.parametrize(
    "text",
    [
        "Pienso, luego existo.",
        "Hay que olvidar la ofensa.",
        "La matemática no miente.",
        "No es que tengamos poco tiempo, sino que perdemos mucho.",
    ],
)
def test_moderation_stems_ignore_substrings_and_bibliographic_titles(text):
    # "olvidar" contains "vida"; "matemática" starts like "mate", not "mata".
    assert not text_has_moderation_stem(text)


def test_selection_skips_moderation_sensitive_quotes():
    blocked = {quote.id for quote in QUOTES if quote_is_moderation_sensitive(quote)}
    assert blocked == _MODERATION_BLOCKED_IDS
    selectable = [quote for quote in QUOTES if quote.id not in blocked]
    assert len(selectable) >= QUOTE_REUSE_WINDOW_DAYS + 1

    seneca = next(quote for quote in QUOTES if quote.id == "seneca-brevedad")
    assert "vida" in seneca.source.lower()
    assert seneca.id not in blocked

    on = date(2026, 10, 13)
    # The line that failed TTS that morning is not aired, even when history
    # already recorded it for the same day.
    assert select_daily_quote(on, []).id != "socrates-apologia-vida"
    replay = select_daily_quote(
        on,
        [{"date": "2026-10-13", "id": "socrates-apologia-vida"}],
    )
    assert replay.id != "socrates-apologia-vida"
    assert not quote_is_moderation_sensitive(replay)


def test_same_day_history_of_a_blocked_quote_is_replaced(tmp_path):
    path = tmp_path / "quote_history.jsonl"
    path.write_text(
        json.dumps({"date": "2026-10-13", "id": "socrates-apologia-vida"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    chosen = quote_for_briefing("20261013-090000", path=str(path))
    assert not quote_is_moderation_sensitive(chosen)
    stored = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert stored == [{"date": "2026-10-13", "id": chosen.id}]


def test_select_raises_when_every_quote_is_sensitive():
    quotes = [DailyQuote("only", "La vida es sangre.", "Nadie", "fuente")]
    with pytest.raises(ValueError):
        select_daily_quote(date(2026, 10, 13), [], quotes=quotes)


def test_pdf_template_closes_with_frase_del_dia_after_the_news():
    quote = next(q for q in QUOTES if q.id == "machado-camino")
    env = Environment(loader=BaseLoader())
    html = env.from_string(BRIEFING_TEMPLATE).render(
        date_str="Viernes 13 de marzo de 2026 · 10:35",
        footer_date="13 de marzo de 2026",
        content={
            "argentina": [
                {
                    "title": "Inflación de febrero",
                    "summary": "El índice trepó.",
                    "sources": ["Infobae"],
                    "urls": ["https://example.com"],
                }
            ]
        },
        category_names={"argentina": "Argentina"},
        logo_data_uri=None,
        weather=None,
        daily_quote=quote,
    )
    assert "Frase del día" in html
    assert quote.text in html
    assert quote.author in html
    assert html.rfind("Frase del día") > html.rfind("Inflación de febrero")
    without = env.from_string(BRIEFING_TEMPLATE).render(
        date_str="Viernes 13 de marzo de 2026 · 10:35",
        footer_date="13 de marzo de 2026",
        content={},
        category_names={},
        logo_data_uri=None,
        weather=None,
        daily_quote=None,
    )
    assert "Frase del día" not in without


def test_write_script_stage_puts_quote_in_the_script(tmp_path, monkeypatch):
    target = tmp_path / "20260313-103500"
    target.mkdir()
    (target / "redactions.json").write_text("{}", encoding="utf-8")
    history = tmp_path / "quote_history.jsonl"
    monkeypatch.setattr("src.stages.write_script.QUOTE_HISTORY_PATH", str(history))

    class _Writer:
        def write_script(self, redactions_data, category_display_names, **kwargs):
            return assemble_radio_script(
                _build_intro_line("20260313-103500"),
                "",
                [],
                daily_quote=kwargs.get("daily_quote"),
            )

    monkeypatch.setattr("src.stages.write_script.RadioScriptWriter", _Writer)
    from src.stages.write_script import run_write_script

    path = run_write_script(str(target))
    assert path
    script = (target / "radio_script.txt").read_text(encoding="utf-8")
    assert "Y para terminar, una frase de" in script
    assert "«" in script
    assert QUOTE_INTRO not in script
    assert script.count(_OUTRO) == 1
    assert script.strip().endswith(_OUTRO)
    assert script.index("Y para terminar") < script.index(_OUTRO)
    assert len([ln for ln in history.read_text(encoding="utf-8").splitlines() if ln.strip()]) == 1


def test_publish_stage_passes_the_same_days_quote(tmp_path, monkeypatch):
    target = tmp_path / "20260313-103500"
    target.mkdir()
    (target / "redactions.json").write_text("{}", encoding="utf-8")
    history = tmp_path / "quote_history.jsonl"
    # Same day as a script run: publish must reuse that quote, not take the next one.
    history.write_text(
        json.dumps({"date": "2026-03-13", "id": "descartes-pienso"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("src.stages.publish.QUOTE_HISTORY_PATH", str(history))
    captured: dict = {}

    class _PDF:
        def generate_pdf(self, content_map, output_path, **kwargs):
            captured.update(kwargs)
            with open(output_path, "w", encoding="utf-8") as handle:
                handle.write("pdf")
            return True

    monkeypatch.setattr("src.stages.publish.PDFMaker", _PDF)
    from src.stages.publish import run_publish

    path = run_publish(str(target))
    assert path
    assert captured["daily_quote"].id == "descartes-pienso"
    assert captured["daily_quote"].text == "Pienso, luego existo."
    lines = [ln for ln in history.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
