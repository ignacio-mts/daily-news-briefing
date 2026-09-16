"""Golden set + daily precision KPI for the selection stage (S1).

Minimal feedback loop, operable over SSH on the NAS (no UI):

  uv run python -m src.tools.label_selection list   [--dir RUN]
  uv run python -m src.tools.label_selection label  [--dir RUN] [--set ID=ok|<class> ...]
  uv run python -m src.tools.label_selection report [--dir RUN | --all] [--json]

``list`` shows the stories that made it into a briefing with the evidence
the selector never saw laundered: raw title(s), outlet(s), URL, the
selector's ``reason``, the **origin** (``llm`` nominated it, ``fill`` = the
deterministic min-fill padded a short category, ``fallback`` = selection
call failed) and the S4 ``genre`` the naming model assigned.

``label`` records a ✓ / ✗ verdict per story in ``<run_dir>/labels.jsonl``
(one JSON object per line; re-labelling appends and the last line per
``cluster_id`` wins). ✗ carries a class from the shared reject taxonomy
(``story_signals.REJECT_CLASSES``) plus ``irrelevant`` for "not junk, just
not worth the reader's minute". Each line also embeds title / URL / genre /
origin so the label stays meaningful after raw articles are pruned.

``report`` computes **precision = ✓ / labelled** overall, per category and
per origin, the ✗ breakdown by class, and how well the S4 genre agreed with
the human label (negative genre → ✗ precision, ✗ that carried a positive
genre = classifier misses). ``--all`` aggregates every run under
``workspace/raw_news`` that has a ``labels.jsonl``.

Labels are subjective by design: the reader puts them, a few per day.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from rich.console import Console
from rich.table import Table

from src.core.llm_cluster_maker import NewsCluster, SelectedStory, load_all_articles
from src.core.story_signals import (
    GENRE_OTHER,
    GENRE_REJECT_CLASS,
    REJECT_CLASSES,
    normalize_genre,
)

LABELS_FILENAME = "labels.jsonl"
DEFAULT_RUNS_BASE = "workspace/raw_news"

VERDICT_OK = "ok"
VERDICT_JUNK = "junk"

ORIGIN_LLM = "llm"
ORIGIN_FILL = "fill"
ORIGIN_FALLBACK = "fallback"
ORIGINS = (ORIGIN_LLM, ORIGIN_FILL, ORIGIN_FALLBACK)

# ✗ classes: the shared reject taxonomy + "irrelevant" (no taxonomy class,
# simply not worth the reader's time). Order = numbering in the prompt.
LABEL_CLASS_IRRELEVANT = "irrelevant"
LABEL_CLASSES: Tuple[str, ...] = tuple(REJECT_CLASSES) + (LABEL_CLASS_IRRELEVANT,)

_FILL_REASON_PREFIX = "Category min fill"
_FALLBACK_REASON = "Fallback"

_OK_ANSWERS = {"", "y", "yes", "ok", "✓", "1"}
_JUNK_ANSWERS = {"x", "n", "no", "✗", "junk", "0"}
_SKIP_ANSWERS = {"s", "skip", "-", "."}
_QUIT_ANSWERS = {"q", "quit", "exit"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class StoryRow:
    """One selected story joined with its cluster, articles and genre."""

    index: int
    cluster_id: str
    category: str
    origin: str
    reason: str
    topic: str
    genre: str = GENRE_OTHER
    genre_confidence: float = 0.0
    sources: List[str] = field(default_factory=list)
    titles: List[str] = field(default_factory=list)
    urls: List[str] = field(default_factory=list)
    article_count: int = 0

    @property
    def title(self) -> str:
        return self.titles[0] if self.titles else self.topic

    @property
    def url(self) -> str:
        return self.urls[0] if self.urls else ""


def origin_of(story: Any) -> str:
    """``llm`` / ``fill`` / ``fallback`` from ``SelectedStory.reason``.

    ``enforce_selection`` tags min-fill stories with a fixed reason prefix and
    the failed-selection path uses ``"Fallback"``; everything else came from
    the LLM nomination.
    """
    reason = story.get("reason") if isinstance(story, dict) else getattr(story, "reason", "")
    reason = (reason or "").strip()
    if reason.startswith(_FILL_REASON_PREFIX):
        return ORIGIN_FILL
    if reason == _FALLBACK_REASON:
        return ORIGIN_FALLBACK
    return ORIGIN_LLM


def resolve_run_dir(arg: Optional[str], base: str = DEFAULT_RUNS_BASE) -> Path:
    """Accept a run directory, a bare timestamp under ``base``, or nothing (latest)."""
    if arg:
        p = Path(arg)
        if p.is_dir():
            return p
        candidate = Path(base) / arg
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(f"Run dir not found: {arg} (also tried {candidate})")
    base_path = Path(base)
    if not base_path.is_dir():
        raise FileNotFoundError(f"No runs base at {base}")
    runs = sorted((d for d in base_path.iterdir() if d.is_dir()), key=lambda d: d.name)
    if not runs:
        raise FileNotFoundError(f"No run dirs under {base}")
    return runs[-1]


def run_id_of(run_dir: Path) -> str:
    return Path(run_dir).name


def load_story_rows(run_dir: Path) -> List[StoryRow]:
    """Join selections.json + clusters.json + raw articles into ``StoryRow``s."""
    run_dir = Path(run_dir)
    selections_file = run_dir / "selections.json"
    clusters_file = run_dir / "clusters.json"
    if not selections_file.exists():
        raise FileNotFoundError(f"{selections_file} not found (run the select stage first)")
    with open(selections_file, encoding="utf-8") as f:
        selections = [SelectedStory(**s) for s in json.load(f)]
    clusters: Dict[str, NewsCluster] = {}
    if clusters_file.exists():
        with open(clusters_file, encoding="utf-8") as f:
            clusters = {c["id"]: NewsCluster(**c) for c in json.load(f)}
    articles_by_id = {a["temp_id"]: a for a in load_all_articles(str(run_dir))}

    rows: List[StoryRow] = []
    for idx, story in enumerate(selections, start=1):
        cluster = clusters.get(story.cluster_id)
        arts = [articles_by_id[i] for i in (cluster.article_ids if cluster else []) if i in articles_by_id]
        sources: List[str] = []
        titles: List[str] = []
        urls: List[str] = []
        for a in arts:
            src = (a.get("source") or "").strip()
            if src and src not in sources:
                sources.append(src)
            title = (a.get("title") or "").strip()
            if title:
                titles.append(title)
            url = (a.get("url") or "").strip()
            if url:
                urls.append(url)
        rows.append(
            StoryRow(
                index=idx,
                cluster_id=story.cluster_id,
                category=story.category,
                origin=origin_of(story),
                reason=story.reason,
                topic=cluster.topic_summary if cluster else "",
                genre=normalize_genre(cluster.genre) if cluster else GENRE_OTHER,
                genre_confidence=float(cluster.genre_confidence) if cluster else 0.0,
                sources=sources,
                titles=titles,
                urls=urls,
                article_count=len(cluster.article_ids) if cluster else 0,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Labels I/O
# ---------------------------------------------------------------------------


def labels_path(run_dir: Path) -> Path:
    return Path(run_dir) / LABELS_FILENAME


def load_labels(run_dir: Path) -> Dict[str, Dict[str, Any]]:
    """``{cluster_id: label}`` — last line per cluster wins (re-labelling appends)."""
    path = labels_path(run_dir)
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = str(rec.get("cluster_id") or "")
            if cid:
                out[cid] = rec
    return out


def make_label(
    row: StoryRow,
    run_id: str,
    verdict: str,
    reject_class: Optional[str] = None,
    note: str = "",
    labeled_at: Optional[str] = None,
) -> Dict[str, Any]:
    if verdict not in (VERDICT_OK, VERDICT_JUNK):
        raise ValueError(f"verdict must be {VERDICT_OK!r} or {VERDICT_JUNK!r}, got {verdict!r}")
    if verdict == VERDICT_JUNK:
        reject_class = reject_class or LABEL_CLASS_IRRELEVANT
        if reject_class not in LABEL_CLASSES:
            raise ValueError(f"unknown reject class {reject_class!r}; use one of {', '.join(LABEL_CLASSES)}")
    else:
        reject_class = None
    return {
        "run": run_id,
        "cluster_id": row.cluster_id,
        "category": row.category,
        "origin": row.origin,
        "verdict": verdict,
        "reject_class": reject_class,
        "note": note or "",
        "genre": row.genre,
        "genre_confidence": row.genre_confidence,
        "topic": row.topic,
        "title": row.title,
        "url": row.url,
        "sources": list(row.sources),
        "labeled_at": labeled_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def append_labels(run_dir: Path, labels: Iterable[Dict[str, Any]]) -> Path:
    path = labels_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for rec in labels:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def parse_set_arg(text: str) -> Tuple[str, str, Optional[str], str]:
    """``ID=ok`` / ``ID=junk`` / ``ID=<class>`` / ``ID=<class>:free note``.

    Returns (cluster_id, verdict, reject_class, note).
    """
    if "=" not in text:
        raise ValueError(f"expected ID=value, got {text!r}")
    cid, value = text.split("=", 1)
    cid = cid.strip()
    note = ""
    if ":" in value:
        value, note = value.split(":", 1)
    value = value.strip().lower()
    note = note.strip()
    if not cid:
        raise ValueError(f"empty cluster id in {text!r}")
    if value in _OK_ANSWERS - {""}:
        return cid, VERDICT_OK, None, note
    if value in _JUNK_ANSWERS:
        return cid, VERDICT_JUNK, LABEL_CLASS_IRRELEVANT, note
    if value in LABEL_CLASSES:
        return cid, VERDICT_JUNK, value, note
    raise ValueError(f"unknown value {value!r} for {cid}; use ok, junk or one of {', '.join(LABEL_CLASSES)}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _ratio(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den else None


def compute_report(labels: Sequence[Dict[str, Any]], total_selected: Optional[int] = None) -> Dict[str, Any]:
    """Precision KPIs from label records (already de-duplicated per cluster)."""
    labeled = len(labels)
    ok = sum(1 for l in labels if l.get("verdict") == VERDICT_OK)
    junk = labeled - ok

    def _bucket(key: str) -> Dict[str, Dict[str, Any]]:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for l in labels:
            groups[str(l.get(key) or "?")].append(l)
        out: Dict[str, Dict[str, Any]] = {}
        for name, items in sorted(groups.items()):
            n_ok = sum(1 for l in items if l.get("verdict") == VERDICT_OK)
            out[name] = {
                "labeled": len(items),
                "ok": n_ok,
                "junk": len(items) - n_ok,
                "precision": _ratio(n_ok, len(items)),
            }
        return out

    junk_labels = [l for l in labels if l.get("verdict") == VERDICT_JUNK]
    junk_by_class = Counter(str(l.get("reject_class") or LABEL_CLASS_IRRELEVANT) for l in junk_labels)
    junk_by_origin_class: Dict[str, Counter] = defaultdict(Counter)
    for l in junk_labels:
        junk_by_origin_class[str(l.get("origin") or "?")][str(l.get("reject_class") or LABEL_CLASS_IRRELEVANT)] += 1

    # S4 genre vs human label, on the stories that reached the briefing.
    negative = [l for l in labels if normalize_genre(l.get("genre")) in GENRE_REJECT_CLASS]
    negative_junk = [l for l in negative if l.get("verdict") == VERDICT_JUNK]
    junk_missed_by_genre = [l for l in junk_labels if normalize_genre(l.get("genre")) not in GENRE_REJECT_CLASS]
    genre_agreement = Counter()
    for l in junk_labels:
        g = normalize_genre(l.get("genre"))
        mapped = GENRE_REJECT_CLASS.get(g)
        cls = l.get("reject_class")
        if mapped is None:
            genre_agreement["genre_positive"] += 1
        elif mapped == cls:
            genre_agreement["same_class"] += 1
        else:
            genre_agreement["other_negative_class"] += 1

    return {
        "total_selected": total_selected,
        "labeled": labeled,
        "unlabeled": (total_selected - labeled) if total_selected is not None else None,
        "ok": ok,
        "junk": junk,
        "precision": _ratio(ok, labeled),
        "by_category": _bucket("category"),
        "by_origin": _bucket("origin"),
        "junk_by_class": dict(sorted(junk_by_class.items())),
        "junk_by_origin_class": {k: dict(sorted(v.items())) for k, v in sorted(junk_by_origin_class.items())},
        "genre": {
            "negative_genre_selected": len(negative),
            "negative_genre_junk": len(negative_junk),
            "negative_genre_precision": _ratio(len(negative_junk), len(negative)),
            "junk_missed_by_genre": len(junk_missed_by_genre),
            "junk_recall": _ratio(junk - len(junk_missed_by_genre), junk),
            "junk_agreement": dict(genre_agreement),
            "missed": [
                {
                    "run": l.get("run"),
                    "cluster_id": l.get("cluster_id"),
                    "category": l.get("category"),
                    "origin": l.get("origin"),
                    "reject_class": l.get("reject_class"),
                    "genre": normalize_genre(l.get("genre")),
                    "title": l.get("title") or l.get("topic"),
                }
                for l in junk_missed_by_genre
            ],
        },
    }


def iter_runs_with_labels(base: str = DEFAULT_RUNS_BASE) -> List[Path]:
    base_path = Path(base)
    if not base_path.is_dir():
        return []
    return sorted(
        (d for d in base_path.iterdir() if d.is_dir() and (d / LABELS_FILENAME).exists()),
        key=lambda d: d.name,
    )


def _count_selected(run_dir: Path) -> Optional[int]:
    path = Path(run_dir) / "selections.json"
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return len(json.load(f))
    except (OSError, json.JSONDecodeError):
        return None


def report_for_runs(run_dirs: Sequence[Path]) -> Dict[str, Any]:
    labels: List[Dict[str, Any]] = []
    total = 0
    known_total = False
    per_run: Dict[str, Dict[str, Any]] = {}
    for run_dir in run_dirs:
        run_labels = list(load_labels(run_dir).values())
        n_sel = _count_selected(run_dir)
        if n_sel is not None:
            total += n_sel
            known_total = True
        per_run[run_id_of(run_dir)] = compute_report(run_labels, n_sel)
        labels.extend(run_labels)
    rep = compute_report(labels, total if known_total else None)
    rep["runs"] = per_run
    return rep


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _fmt_pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def _label_text(lab: Optional[Dict[str, Any]]) -> str:
    if lab is None:
        return "[dim]—[/dim]"
    if lab.get("verdict") == VERDICT_OK:
        return "[green]✓ ok[/green]"
    return f"[red]✗ {lab.get('reject_class') or LABEL_CLASS_IRRELEVANT}[/red]"


def render_rows(rows: Sequence[StoryRow], labels: Dict[str, Dict[str, Any]], console: Console, run_id: str) -> None:
    """Two lines per story so raw titles survive an 80-column SSH session."""
    from rich.markup import escape

    console.rule(f"[bold]Selección {run_id} — {len(rows)} historias[/bold]")
    for r in rows:
        genre_txt = r.genre if r.genre != GENRE_OTHER else "[dim]other[/dim]"
        if r.genre in GENRE_REJECT_CLASS:
            genre_txt = f"[yellow]{r.genre} {r.genre_confidence:.1f}[/yellow]"
        orig_style = {ORIGIN_FILL: "yellow", ORIGIN_FALLBACK: "red"}.get(r.origin, "")
        orig_txt = f"[{orig_style}]{r.origin:<8}[/{orig_style}]" if orig_style else f"{r.origin:<8}"
        console.print(
            f"[dim]{r.index:>2}[/dim] [bold]{r.cluster_id}[/bold] {r.category:<14} {orig_txt} "
            f"Out({len(r.sources)}) {genre_txt}  {_label_text(labels.get(r.cluster_id))}"
        )
        console.print(f"      {escape(r.title)}" + (f"  [dim]({escape(r.sources[0])})[/dim]" if r.sources else ""))
        if r.topic and r.topic != r.title:
            console.print(f"      [dim]{escape(r.topic)}[/dim]")


def render_story(row: StoryRow, console: Console) -> None:
    console.rule(f"[bold]{row.index:>2} · {row.cluster_id} · {row.category} · origen={row.origin}[/bold]")
    for i, t in enumerate(row.titles[:3]):
        src = row.sources[i] if i < len(row.sources) else ""
        console.print(f"  [bold]{t}[/bold]" + (f"  [dim]({src})[/dim]" if src else ""))
    if not row.titles:
        console.print(f"  [bold]{row.topic}[/bold]")
    if row.url:
        console.print(f"  [blue underline]{row.url}[/blue underline]")
    if row.topic and row.titles:
        console.print(f"  [dim]topic:[/dim] {row.topic}")
    genre_txt = f"{row.genre} ({row.genre_confidence:.2f})" if row.genre != GENRE_OTHER else "other"
    console.print(
        f"  [dim]outlets:[/dim] {', '.join(row.sources) or '?'} ({row.article_count} art.)"
        f"   [dim]genre:[/dim] {genre_txt}"
    )
    if row.reason:
        console.print(f"  [dim]reason:[/dim] {row.reason}")


def render_report(rep: Dict[str, Any], console: Console, title: str = "Precisión de selección") -> None:
    labeled = rep["labeled"]
    total = rep.get("total_selected")
    head = f"{title}: {rep['ok']}/{labeled} ✓  →  precisión {_fmt_pct(rep['precision'])}"
    if total is not None:
        head += f"   [dim](etiquetadas {labeled}/{total})[/dim]"
    console.print(f"[bold]{head}[/bold]")
    if not labeled:
        console.print("[dim]Sin etiquetas todavía. Corré `label` primero.[/dim]")
        return

    t = Table(title="Por origen (llm = lo nominó el LLM · fill = relleno de mínimos)", expand=False, title_justify="left")
    t.add_column("origen")
    t.add_column("etiq.", justify="right")
    t.add_column("✓", justify="right")
    t.add_column("✗", justify="right")
    t.add_column("precisión", justify="right")
    t.add_column("✗ por clase")
    for name, b in rep["by_origin"].items():
        classes = rep["junk_by_origin_class"].get(name, {})
        t.add_row(
            name,
            str(b["labeled"]),
            str(b["ok"]),
            str(b["junk"]),
            _fmt_pct(b["precision"]),
            ", ".join(f"{k}={v}" for k, v in classes.items()) or "—",
        )
    console.print(t)

    t = Table(title="Por categoría", expand=False)
    t.add_column("categoría")
    t.add_column("etiq.", justify="right")
    t.add_column("✓", justify="right")
    t.add_column("✗", justify="right")
    t.add_column("precisión", justify="right")
    for name, b in rep["by_category"].items():
        t.add_row(name, str(b["labeled"]), str(b["ok"]), str(b["junk"]), _fmt_pct(b["precision"]))
    console.print(t)

    if rep["junk_by_class"]:
        console.print("[bold]✗ por clase:[/bold] " + ", ".join(f"{k}={v}" for k, v in rep["junk_by_class"].items()))

    g = rep["genre"]
    console.print(
        "[bold]Género (S4) vs etiqueta:[/bold] "
        f"género negativo seleccionado={g['negative_genre_selected']} "
        f"(de esos ✗={g['negative_genre_junk']}, precisión {_fmt_pct(g['negative_genre_precision'])}); "
        f"✗ que el género no marcó={g['junk_missed_by_genre']} "
        f"(recall del género sobre ✗: {_fmt_pct(g['junk_recall'])})"
    )
    if g["missed"]:
        from rich.markup import escape

        console.print("[bold]✗ con género positivo[/bold] [dim](misses del clasificador — candidatos a regex / prompt):[/dim]")
        for m in g["missed"]:
            console.print(
                f"  [dim]{m['run']}[/dim] [bold]{m['cluster_id']}[/bold] {m['category']} {m['origin']} "
                f"[red]✗ {m['reject_class']}[/red] genre={m['genre']}"
            )
            console.print(f"      {escape(str(m['title'] or ''))[:120]}")

    runs = rep.get("runs")
    if runs and len(runs) > 1:
        t = Table(title="Por corrida", expand=False)
        t.add_column("run")
        t.add_column("etiq.", justify="right")
        t.add_column("✓", justify="right")
        t.add_column("✗", justify="right")
        t.add_column("precisión", justify="right")
        t.add_column("✗ fill", justify="right")
        for name, r in runs.items():
            fill_junk = r["by_origin"].get(ORIGIN_FILL, {}).get("junk", 0)
            t.add_row(name, str(r["labeled"]), str(r["ok"]), str(r["junk"]), _fmt_pct(r["precision"]), str(fill_junk))
        console.print(t)


# ---------------------------------------------------------------------------
# Interactive labelling
# ---------------------------------------------------------------------------


def _class_menu() -> str:
    return "  " + "  ".join(f"[{i}] {c}" for i, c in enumerate(LABEL_CLASSES, start=1))


def _parse_class_answer(answer: str) -> Optional[str]:
    answer = answer.strip().lower()
    if not answer:
        return LABEL_CLASS_IRRELEVANT
    if answer.isdigit():
        i = int(answer)
        if 1 <= i <= len(LABEL_CLASSES):
            return LABEL_CLASSES[i - 1]
        return None
    return answer if answer in LABEL_CLASSES else None


def label_interactively(
    rows: Sequence[StoryRow],
    existing: Dict[str, Dict[str, Any]],
    run_id: str,
    console: Console,
    ask=input,
    relabel: bool = False,
) -> List[Dict[str, Any]]:
    """Walk the stories and collect labels. ``ask`` is injectable for tests.

    Answers: Enter / y = ✓ · x = ✗ (then a class) · x <class> = ✗ with that
    class · <class> = ✗ · s = skip · q = quit · ? = help.
    """
    out: List[Dict[str, Any]] = []
    help_txt = (
        "[dim]Enter/y = ✓ ok · x = ✗ (te pido la clase) · x deal = ✗ deal · s = saltear · q = salir[/dim]\n"
        + _class_menu()
    )
    console.print(help_txt)
    for row in rows:
        if row.cluster_id in existing and not relabel:
            continue
        render_story(row, console)
        while True:
            try:
                raw = ask(f"  [{row.index}/{len(rows)}] ✓ Enter · ✗ x [clase] · s · q > ")
            except EOFError:
                return out
            answer = (raw or "").strip()
            low = answer.lower()
            if low in _QUIT_ANSWERS:
                return out
            if low in _SKIP_ANSWERS:
                break
            if low == "?":
                console.print(help_txt)
                continue
            if low in _OK_ANSWERS:
                out.append(make_label(row, run_id, VERDICT_OK))
                break
            parts = low.split(None, 1)
            head = parts[0] if parts else ""
            if head in _JUNK_ANSWERS:
                cls: Optional[str]
                if len(parts) > 1:
                    cls = _parse_class_answer(parts[1])
                else:
                    console.print(_class_menu())
                    try:
                        cls = _parse_class_answer(ask("  clase ✗ (número o nombre; Enter = irrelevant) > "))
                    except EOFError:
                        return out
                if cls is None:
                    console.print("[red]  clase desconocida[/red]")
                    continue
                out.append(make_label(row, run_id, VERDICT_JUNK, cls))
                break
            if low in LABEL_CLASSES:
                out.append(make_label(row, run_id, VERDICT_JUNK, low))
                break
            console.print("[red]  no entendí; ? para ayuda[/red]")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.tools.label_selection",
        description="Etiquetar ✓/✗ las historias seleccionadas y medir la precisión de la selección (S1).",
    )
    p.add_argument("--base", default=DEFAULT_RUNS_BASE, help=f"Raíz de corridas (default {DEFAULT_RUNS_BASE})")
    sub = p.add_subparsers(dest="command")

    lp = sub.add_parser("list", help="Listar las historias seleccionadas de una corrida (default: la última)")
    lp.add_argument("--dir", help="Directorio de corrida o timestamp (default: última)")

    lb = sub.add_parser("label", help="Etiquetar ✓/✗ (interactivo, o --set ID=ok|<clase>)")
    lb.add_argument("--dir", help="Directorio de corrida o timestamp (default: última)")
    lb.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="ID=VALUE",
        help="No interactivo: ID=ok, ID=junk o ID=<clase>[:nota]. Repetible.",
    )
    lb.add_argument("--relabel", action="store_true", help="Volver a preguntar también las ya etiquetadas")

    rp = sub.add_parser("report", help="Precisión = ✓ / etiquetadas, por origen y categoría")
    rp.add_argument("--dir", help="Directorio de corrida o timestamp (default: última)")
    rp.add_argument("--all", action="store_true", help="Agregar todas las corridas con labels.jsonl")
    rp.add_argument("--json", action="store_true", help="Salida JSON (para scripts)")
    return p


def main(argv: Optional[Sequence[str]] = None, console: Optional[Console] = None, ask=input) -> int:
    console = console or Console()
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = args.command or "list"

    try:
        if command == "report" and args.all:
            run_dirs = iter_runs_with_labels(args.base)
            if not run_dirs:
                console.print(f"[yellow]No hay corridas con {LABELS_FILENAME} en {args.base}[/yellow]")
                return 1
            rep = report_for_runs(run_dirs)
            if args.json:
                print(json.dumps(rep, ensure_ascii=False, indent=2))
            else:
                render_report(rep, console, title=f"Precisión acumulada ({len(run_dirs)} corridas)")
            return 0

        run_dir = resolve_run_dir(getattr(args, "dir", None), args.base)
        run_id = run_id_of(run_dir)

        if command == "list":
            rows = load_story_rows(run_dir)
            render_rows(rows, load_labels(run_dir), console, run_id)
            n_lab = len(load_labels(run_dir))
            console.print(
                f"[dim]{n_lab}/{len(rows)} etiquetadas · etiquetar: "
                f"python -m src.tools.label_selection label --dir {run_dir}[/dim]"
            )
            return 0

        if command == "label":
            rows = load_story_rows(run_dir)
            existing = load_labels(run_dir)
            by_id = {r.cluster_id: r for r in rows}
            new_labels: List[Dict[str, Any]] = []
            if args.set:
                for item in args.set:
                    cid, verdict, cls, note = parse_set_arg(item)
                    if cid not in by_id:
                        raise ValueError(f"cluster {cid} is not in selections.json of {run_id}")
                    new_labels.append(make_label(by_id[cid], run_id, verdict, cls, note))
            else:
                new_labels = label_interactively(rows, existing, run_id, console, ask=ask, relabel=args.relabel)
            if new_labels:
                path = append_labels(run_dir, new_labels)
                console.print(f"[green]{len(new_labels)} etiqueta(s) guardada(s) en {path}[/green]")
            else:
                console.print("[dim]Sin etiquetas nuevas.[/dim]")
            rep = compute_report(list(load_labels(run_dir).values()), total_selected=len(rows))
            render_report(rep, console, title=f"Precisión {run_id}")
            return 0

        if command == "report":
            rows_total = _count_selected(run_dir)
            rep = compute_report(list(load_labels(run_dir).values()), total_selected=rows_total)
            if args.json:
                print(json.dumps(rep, ensure_ascii=False, indent=2))
            else:
                render_report(rep, console, title=f"Precisión {run_id}")
            return 0

        parser.print_help()
        return 2
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[bold red]{e}[/bold red]")
        return 1


if __name__ == "__main__":
    sys.exit(main())
