"""S1 from docs/IMPROVEMENT_REVIEW.md: golden-set labels next to a run dir and
the precision KPI (overall, per origin llm/fill, per category, per ✗ class,
genre agreement)."""

import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from src.core.story_signals import REJECT_CLASSES
from src.tools import label_selection as ls


# ---------------------------------------------------------------------------
# Fixture: a finished run dir with the real on-disk layout
# ---------------------------------------------------------------------------


def _write_article(run: Path, category: str, source: str, title: str, url: str) -> None:
    d = run / category / source.lower().replace(" ", "_")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{title[:40]}.json").write_text(
        json.dumps({"category": category, "source": source, "title": title, "url": url, "summary": "", "content_full": "x"}),
        encoding="utf-8",
    )


def _make_run(base: Path, ts: str) -> Path:
    run = base / ts
    _write_article(run, "argentina", "TN", "Milei veta la ley de financiamiento universitario", "https://tn.com.ar/politica/2026/09/16/veto/")
    _write_article(run, "argentina", "La Nacion", "El Gobierno vetó la ley de financiamiento", "https://www.lanacion.com.ar/politica/veto-nid1/")
    _write_article(run, "technology", "Wired", "Rover's 2026 program for pet owners", "https://www.wired.com/story/rover-program/")
    _write_article(run, "technology", "The Verge", "Nvidia announces Rubin GPU", "https://www.theverge.com/ai/24/nvidia-rubin")
    _write_article(run, "science", "Nature", "Room-temperature superconductor confirmed", "https://www.nature.com/articles/d41586-026-00001")
    _write_article(run, "business", "Yahoo Finance", "Acme Robotics Announces Strategic Partnership", "https://finance.yahoo.com/news/acme.html")
    # Finished runs carry weather.json at the root (D6): must not shift ids.
    (run / "weather.json").write_text(json.dumps({"temp": 20}))
    (run / "radio_script.txt").write_text("…")

    from src.core.llm_cluster_maker import load_all_articles

    by_title = {a["title"]: a["temp_id"] for a in load_all_articles(str(run))}
    clusters = [
        {"id": "0001", "topic_summary": "El Gobierno veta la ley de financiamiento universitario",
         "article_ids": [by_title["Milei veta la ley de financiamiento universitario"], by_title["El Gobierno vetó la ley de financiamiento"]],
         "genre": "news", "genre_confidence": 0.9},
        {"id": "0002", "topic_summary": "Rover expands its 2026 program with new perks for pet owners",
         "article_ids": [by_title["Rover's 2026 program for pet owners"]], "genre": "deal", "genre_confidence": 0.6},
        {"id": "0003", "topic_summary": "Nvidia presenta la GPU Rubin", "article_ids": [by_title["Nvidia announces Rubin GPU"]],
         "genre": "news", "genre_confidence": 0.9},
        {"id": "0004", "topic_summary": "Nature: superconductor a temperatura ambiente",
         "article_ids": [by_title["Room-temperature superconductor confirmed"]], "genre": "paper", "genre_confidence": 0.95},
        # Legacy cluster without genre fields.
        {"id": "0005", "topic_summary": "Acme y Globex anuncian una alianza estratégica",
         "article_ids": [by_title["Acme Robotics Announces Strategic Partnership"]]},
        {"id": "0006", "topic_summary": "Not selected", "article_ids": []},
    ]
    (run / "clusters.json").write_text(json.dumps(clusters, ensure_ascii=False), encoding="utf-8")
    selections = [
        {"cluster_id": "0001", "category": "argentina", "reason": "Major national policy decision."},
        {"cluster_id": "0003", "category": "technology", "reason": "Substantive hardware announcement."},
        {"cluster_id": "0002", "category": "technology", "reason": "Category min fill (technology): leftover harvest-feed cluster."},
        {"cluster_id": "0004", "category": "science", "reason": "Nature paper with broad impact."},
        {"cluster_id": "0005", "category": "business", "reason": "Fallback"},
    ]
    (run / "selections.json").write_text(json.dumps(selections, ensure_ascii=False), encoding="utf-8")
    return run


@pytest.fixture
def runs_base(tmp_path: Path) -> Path:
    base = tmp_path / "raw_news"
    _make_run(base, "20260915-063001")
    _make_run(base, "20260916-063006")
    return base


@pytest.fixture
def run_dir(runs_base: Path) -> Path:
    return runs_base / "20260916-063006"


def _console() -> Console:
    # Own sink so `--json` output on real stdout stays clean for capsys.
    return Console(record=True, width=100, force_terminal=False, color_system=None, file=io.StringIO())


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_label_classes_extend_shared_taxonomy():
    assert ls.LABEL_CLASSES[: len(REJECT_CLASSES)] == tuple(REJECT_CLASSES)
    assert ls.LABEL_CLASSES[-1] == "irrelevant"
    assert len(set(ls.LABEL_CLASSES)) == len(ls.LABEL_CLASSES)


def test_origin_of_uses_enforce_selection_reason_conventions():
    assert ls.origin_of({"reason": "Category min fill (technology): leftover harvest-feed cluster."}) == "fill"
    assert ls.origin_of({"reason": "Fallback"}) == "fallback"
    assert ls.origin_of({"reason": "matches interest X"}) == "llm"
    assert ls.origin_of({"reason": ""}) == "llm"
    from src.core.llm_cluster_maker import SelectedStory

    assert ls.origin_of(SelectedStory(cluster_id="1", category="x", reason="Category min fill (x): …")) == "fill"


def test_resolve_run_dir_accepts_path_timestamp_or_latest(runs_base: Path):
    latest = runs_base / "20260916-063006"
    assert ls.resolve_run_dir(None, str(runs_base)) == latest
    assert ls.resolve_run_dir("20260915-063001", str(runs_base)) == runs_base / "20260915-063001"
    assert ls.resolve_run_dir(str(latest), str(runs_base)) == latest
    with pytest.raises(FileNotFoundError):
        ls.resolve_run_dir("20990101-000000", str(runs_base))
    with pytest.raises(FileNotFoundError):
        ls.resolve_run_dir(None, str(runs_base / "nope"))


def test_load_story_rows_joins_selection_clusters_articles_and_genre(run_dir: Path):
    rows = ls.load_story_rows(run_dir)
    assert [r.cluster_id for r in rows] == ["0001", "0003", "0002", "0004", "0005"]
    assert [r.index for r in rows] == [1, 2, 3, 4, 5]
    first = rows[0]
    assert first.category == "argentina" and first.origin == "llm"
    assert first.sources == ["TN", "La Nacion"] and len(first.titles) == 2
    assert first.title == "Milei veta la ley de financiamiento universitario"
    assert first.url.startswith("https://tn.com.ar/")
    assert first.genre == "news" and first.genre_confidence == pytest.approx(0.9)
    fill = rows[2]
    assert fill.origin == "fill" and fill.genre == "deal" and fill.sources == ["Wired"]
    assert rows[3].genre == "paper"
    legacy = rows[4]
    assert legacy.origin == "fallback" and legacy.genre == "other" and legacy.genre_confidence == 0.0
    assert legacy.title == "Acme Robotics Announces Strategic Partnership"


def test_load_story_rows_without_articles_falls_back_to_topic(tmp_path: Path):
    run = tmp_path / "20260916-000000"
    run.mkdir()
    (run / "clusters.json").write_text(json.dumps([{"id": "0001", "topic_summary": "Tema", "article_ids": [1, 2]}]))
    (run / "selections.json").write_text(json.dumps([{"cluster_id": "0001", "category": "x", "reason": "r"}]))
    rows = ls.load_story_rows(run)
    assert rows[0].title == "Tema" and rows[0].url == "" and rows[0].sources == [] and rows[0].article_count == 2
    with pytest.raises(FileNotFoundError):
        ls.load_story_rows(tmp_path)


def test_make_label_validates_and_embeds_evidence(run_dir: Path):
    row = ls.load_story_rows(run_dir)[2]
    lab = ls.make_label(row, "20260916-063006", "junk", "deal", note="promo", labeled_at="2026-09-16T10:00:00+00:00")
    assert lab == {
        "run": "20260916-063006",
        "cluster_id": "0002",
        "category": "technology",
        "origin": "fill",
        "verdict": "junk",
        "reject_class": "deal",
        "note": "promo",
        "genre": "deal",
        "genre_confidence": 0.6,
        "topic": "Rover expands its 2026 program with new perks for pet owners",
        "title": "Rover's 2026 program for pet owners",
        "url": "https://www.wired.com/story/rover-program/",
        "sources": ["Wired"],
        "labeled_at": "2026-09-16T10:00:00+00:00",
    }
    ok = ls.make_label(row, "r", "ok", "deal")  # class is dropped for ✓
    assert ok["verdict"] == "ok" and ok["reject_class"] is None
    assert ls.make_label(row, "r", "junk")["reject_class"] == "irrelevant"
    assert ls.make_label(row, "r", "ok")["labeled_at"]
    with pytest.raises(ValueError):
        ls.make_label(row, "r", "maybe")
    with pytest.raises(ValueError):
        ls.make_label(row, "r", "junk", "banana")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("0049=ok", ("0049", "ok", None, "")),
        ("0049=y", ("0049", "ok", None, "")),
        ("0049=junk", ("0049", "junk", "irrelevant", "")),
        ("0049=x", ("0049", "junk", "irrelevant", "")),
        ("0049=deal", ("0049", "junk", "deal", "")),
        ("0049=DEAL", ("0049", "junk", "deal", "")),
        ("0049=press_release:cable de Yahoo", ("0049", "junk", "press_release", "cable de Yahoo")),
        (" 0049 = irrelevant : nota ", ("0049", "junk", "irrelevant", "nota")),
    ],
)
def test_parse_set_arg(text, expected):
    assert ls.parse_set_arg(text) == expected


@pytest.mark.parametrize("text", ["0049", "=ok", "0049=banana", "0049="])
def test_parse_set_arg_rejects_garbage(text):
    with pytest.raises(ValueError):
        ls.parse_set_arg(text)


def test_labels_roundtrip_last_wins_and_skips_malformed(run_dir: Path):
    rows = ls.load_story_rows(run_dir)
    assert ls.load_labels(run_dir) == {}
    path = ls.append_labels(run_dir, [ls.make_label(rows[0], "r", "ok"), ls.make_label(rows[1], "r", "junk", "deal")])
    assert path == run_dir / "labels.jsonl"
    ls.append_labels(run_dir, [ls.make_label(rows[1], "r", "ok")])  # re-label
    with open(path, "a") as f:
        f.write("not json\n\n")
    labels = ls.load_labels(run_dir)
    assert set(labels) == {"0001", "0003"}
    assert labels["0003"]["verdict"] == "ok"
    # Three valid lines on disk (append-only audit trail), two effective labels.
    assert sum(1 for line in path.read_text().splitlines() if line.startswith("{")) == 3
    # The labels file never shifts article ids (it is not a *.json article).
    from src.core.llm_cluster_maker import load_all_articles

    assert [r.title for r in ls.load_story_rows(run_dir)] == [r.title for r in rows]
    assert all(not a.get("verdict") for a in load_all_articles(str(run_dir)))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _labels(run_dir: Path):
    rows = {r.cluster_id: r for r in ls.load_story_rows(run_dir)}
    rid = ls.run_id_of(run_dir)
    return [
        ls.make_label(rows["0001"], rid, "ok"),
        ls.make_label(rows["0003"], rid, "ok"),
        ls.make_label(rows["0002"], rid, "junk", "deal"),  # fill, genre=deal → agreement
        ls.make_label(rows["0004"], rid, "ok"),
        ls.make_label(rows["0005"], rid, "junk", "press_release"),  # genre=other → miss
    ]


def test_compute_report_precision_by_origin_category_class_and_genre(run_dir: Path):
    rep = ls.compute_report(_labels(run_dir), total_selected=5)
    assert (rep["labeled"], rep["ok"], rep["junk"], rep["unlabeled"]) == (5, 3, 2, 0)
    assert rep["precision"] == pytest.approx(0.6)
    assert rep["by_origin"]["fill"] == {"labeled": 1, "ok": 0, "junk": 1, "precision": 0.0}
    assert rep["by_origin"]["llm"] == {"labeled": 3, "ok": 3, "junk": 0, "precision": 1.0}
    assert rep["by_origin"]["fallback"]["junk"] == 1
    assert rep["by_category"]["technology"] == {"labeled": 2, "ok": 1, "junk": 1, "precision": 0.5}
    assert rep["by_category"]["argentina"]["precision"] == 1.0
    assert rep["junk_by_class"] == {"deal": 1, "press_release": 1}
    assert rep["junk_by_origin_class"] == {"fallback": {"press_release": 1}, "fill": {"deal": 1}}
    g = rep["genre"]
    assert g["negative_genre_selected"] == 1 and g["negative_genre_junk"] == 1
    assert g["negative_genre_precision"] == 1.0
    assert g["junk_missed_by_genre"] == 1 and g["junk_recall"] == pytest.approx(0.5)
    assert g["junk_agreement"] == {"same_class": 1, "genre_positive": 1}
    assert [m["cluster_id"] for m in g["missed"]] == ["0005"]
    assert g["missed"][0]["title"].startswith("Acme Robotics")


def test_compute_report_handles_no_labels_and_negative_genre_labeled_ok(run_dir: Path):
    empty = ls.compute_report([], total_selected=5)
    assert empty["precision"] is None and empty["labeled"] == 0 and empty["unlabeled"] == 5
    assert empty["genre"]["negative_genre_precision"] is None
    rows = {r.cluster_id: r for r in ls.load_story_rows(run_dir)}
    rep = ls.compute_report([ls.make_label(rows["0002"], "r", "ok")])
    assert rep["precision"] == 1.0
    assert rep["genre"]["negative_genre_selected"] == 1 and rep["genre"]["negative_genre_junk"] == 0
    assert rep["genre"]["negative_genre_precision"] == 0.0
    assert rep["genre"]["junk_recall"] is None
    # A junk label whose genre is negative but a different class.
    rep = ls.compute_report([ls.make_label(rows["0002"], "r", "junk", "sponsored")])
    assert rep["genre"]["junk_agreement"] == {"other_negative_class": 1}
    assert rep["genre"]["junk_missed_by_genre"] == 0


def test_report_for_runs_aggregates_across_days(runs_base: Path):
    a = runs_base / "20260915-063001"
    b = runs_base / "20260916-063006"
    ls.append_labels(a, _labels(a))
    rows_b = {r.cluster_id: r for r in ls.load_story_rows(b)}
    ls.append_labels(b, [ls.make_label(rows_b["0001"], "b", "ok"), ls.make_label(rows_b["0002"], "b", "junk", "deal")])
    assert ls.iter_runs_with_labels(str(runs_base)) == [a, b]
    rep = ls.report_for_runs([a, b])
    assert rep["total_selected"] == 10 and rep["labeled"] == 7
    assert rep["ok"] == 4 and rep["junk"] == 3
    assert rep["by_origin"]["fill"] == {"labeled": 2, "ok": 0, "junk": 2, "precision": 0.0}
    assert set(rep["runs"]) == {"20260915-063001", "20260916-063006"}
    assert rep["runs"]["20260916-063006"]["labeled"] == 2
    assert ls.iter_runs_with_labels(str(runs_base / "missing")) == []


def test_render_report_and_rows_do_not_crash(run_dir: Path):
    console = _console()
    rows = ls.load_story_rows(run_dir)
    ls.render_rows(rows, {"0002": _labels(run_dir)[2]}, console, "r")
    ls.render_report(ls.compute_report(_labels(run_dir), 5), console)
    ls.render_report(ls.compute_report([], 5), console)
    rep = ls.report_for_runs([run_dir, run_dir])
    ls.render_report(rep, console)
    text = console.export_text()
    assert "Rover's 2026 program for pet owners" in text
    assert "✗ deal" in text and "precisión 60%" in text
    assert "fill" in text and "misses del clasificador" in text
    assert "Sin etiquetas todavía" in text


# ---------------------------------------------------------------------------
# Interactive labelling (scripted answers)
# ---------------------------------------------------------------------------


def test_label_interactively_answers(run_dir: Path):
    rows = ls.load_story_rows(run_dir)
    answers = iter(["", "x", "1", "?", "wat", "x deal", "opinion", "s"])
    out = ls.label_interactively(rows, {}, "r", _console(), ask=lambda _p: next(answers))
    assert [(l["cluster_id"], l["verdict"], l["reject_class"]) for l in out] == [
        ("0001", "ok", None),
        ("0003", "junk", "deal"),
        ("0002", "junk", "deal"),
        ("0004", "junk", "opinion"),
    ]  # 0005 skipped


def test_label_interactively_quit_skip_existing_and_eof(run_dir: Path):
    rows = ls.load_story_rows(run_dir)
    existing = {"0001": {"verdict": "ok"}}
    answers = iter(["y", "q"])
    out = ls.label_interactively(rows, existing, "r", _console(), ask=lambda _p: next(answers))
    assert [l["cluster_id"] for l in out] == ["0003"]  # 0001 already labelled → skipped

    answers = iter(["y", "y", "q"])
    out = ls.label_interactively(rows, existing, "r", _console(), ask=lambda _p: next(answers), relabel=True)
    assert [l["cluster_id"] for l in out] == ["0001", "0003"]

    def _eof(_p):
        raise EOFError

    assert ls.label_interactively(rows, {}, "r", _console(), ask=_eof) == []
    # Bad class number, then a valid one.
    answers = iter(["x", "99", "x", "3"])
    out = ls.label_interactively(rows[:1], {}, "r", _console(), ask=lambda _p: next(answers))
    assert out[0]["reject_class"] == "press_release"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_list_label_set_and_report_json(runs_base: Path, run_dir: Path, capsys):
    console = _console()
    assert ls.main(["--base", str(runs_base), "list"], console=console) == 0
    text = console.export_text()
    assert "20260916-063006" in text and "Nvidia announces Rubin GPU" in text and "0/5 etiquetadas" in text

    console = _console()
    rc = ls.main(
        ["--base", str(runs_base), "label", "--dir", "20260916-063006", "--set", "0001=ok", "--set", "0002=deal:promo", "--set", "0005=press_release"],
        console=console,
    )
    assert rc == 0
    assert "3 etiqueta(s) guardada(s)" in console.export_text()
    labels = ls.load_labels(run_dir)
    assert labels["0002"]["note"] == "promo" and labels["0002"]["origin"] == "fill"

    assert ls.main(["--base", str(runs_base), "report", "--json"], console=_console()) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["labeled"] == 3 and rep["ok"] == 1 and rep["total_selected"] == 5
    assert rep["by_origin"]["fill"]["junk"] == 1

    console = _console()
    assert ls.main(["--base", str(runs_base), "report"], console=console) == 0
    assert "Precisión 20260916-063006: 1/3" in console.export_text()

    # Default command is `list`.
    assert ls.main(["--base", str(runs_base)], console=_console()) == 0


def test_cli_report_all_aggregates_and_errors_are_exit_1(runs_base: Path, run_dir: Path, capsys):
    console = _console()
    assert ls.main(["--base", str(runs_base), "report", "--all"], console=console) == 1
    assert "No hay corridas" in console.export_text()

    ls.main(["--base", str(runs_base), "label", "--dir", "20260915-063001", "--set", "0001=ok", "--set", "0002=deal"], console=_console())
    ls.main(["--base", str(runs_base), "label", "--dir", "20260916-063006", "--set", "0003=ok"], console=_console())
    assert ls.main(["--base", str(runs_base), "report", "--all", "--json"], console=_console()) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["labeled"] == 3 and rep["total_selected"] == 10 and len(rep["runs"]) == 2
    console = _console()
    assert ls.main(["--base", str(runs_base), "report", "--all"], console=console) == 0
    text = console.export_text()
    assert "2 corridas" in text and "Por corrida" in text

    console = _console()
    assert ls.main(["--base", str(runs_base), "label", "--set", "9999=ok"], console=console) == 1
    assert "9999" in console.export_text()
    assert ls.main(["--base", str(runs_base), "label", "--set", "0001=banana"], console=_console()) == 1
    assert ls.main(["--base", str(runs_base), "list", "--dir", "20990101-000000"], console=_console()) == 1


def test_cli_label_interactive_uses_injected_ask(runs_base: Path, run_dir: Path):
    answers = iter(["y", "x deal", "q"])
    console = _console()
    rc = ls.main(["--base", str(runs_base), "label"], console=console, ask=lambda _p: next(answers))
    assert rc == 0
    labels = ls.load_labels(run_dir)
    assert {k: v["verdict"] for k, v in labels.items()} == {"0001": "ok", "0003": "junk"}
    assert "2 etiqueta(s) guardada(s)" in console.export_text()
    # Nothing new on a second pass that quits immediately.
    console = _console()
    assert ls.main(["--base", str(runs_base), "label"], console=console, ask=lambda _p: "q") == 0
    assert "Sin etiquetas nuevas" in console.export_text()
