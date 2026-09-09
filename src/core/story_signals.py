"""Provenance and quality signals for news clusters.

These signals feed the selection stage so it can (a) prefer stories
corroborated by multiple independent outlets (consensus), (b) hard-drop
advertorial / branded / product-PR content that a topic summary alone can't
distinguish from real news, and (c) annotate high-precision foreign domestic
trivia (e.g. a foreign official's pay raise) as `low_consequence` so the
selector treats it as a red flag.

The signals are derived deterministically from the raw articles in a cluster —
no LLM call — by joining the cluster's `article_ids` back to the harvested
articles.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

# High-precision URL path sections that indicate advertorial / branded /
# product-catalog / soft-commercial content. Matched against the first
# meaningful path segment of the article URL. Kept deliberately tight so we
# only hard-drop things that are almost never briefing-worthy.
DEFAULT_ADVERTORIAL_SECTIONS = {
    "branded-content",
    "brand-studio",
    "brandstudio",
    "contenido-de-marca",
    "espacio-no-editorial",
    "publinota",
    "publinotas",
    "patrocinado",
    "sponsored",
    "comercial",
    "promociones",
    "promocion",
    "ofertas",
    "cupones",
    "autos",
    "auto",
    "automoviles",
    "moda-y-belleza",
}

# Title markers of branded content or product-PR / test-drive pieces. Kept
# high-precision: generic words like "review" are intentionally excluded to
# avoid false positives that would hard-drop real news.
DEFAULT_ADVERTORIAL_TITLE_PATTERNS = [
    r"contenido de marca",
    r"espacio de publicidad",
    r"\bpublinota\b",
    r"\bbranded content\b",
    r"\btest[\s-]?drive\b",
    r"\bprobamos\s+(el|la|los|las)\b",
    r"\bmanejamos\s+(el|la|los|las)\b",
]

# Foreign official pay / benefits. Requires BOTH a compensation term AND an
# official title, and must NOT mention Argentina (domestic public-sector
# wages can matter to this reader). Intentionally tighter than "aumento"
# alone so rate hikes and infrastructure attacks do not match.
_COMPENSATION_RE = re.compile(
    r"(?:"
    r"aumento\s+(?:de\s+)?(?:sueldo|salario|salarial|remuneraci[oó]n|haberes)"
    r"|(?:sueldo|salario)s?\s+(?:del|de\s+la|de\s+los|de)"
    r"|(?:pay|salary|wage)[\s-]*(?:rise|raise|hike|increase|boost|cut)"
    r"|(?:raise|rise|hike|increase)\s+(?:in\s+)?(?:pay|salary|wage|compensation)"
    r"|(?:salary|pay)\s+(?:cut|package|boost)"
    r"|baja(?:s)?\s+(?:de\s+)?(?:sueldo|salario)"
    r"|(?:le\s+)?(?:suben|bajan)\s+el\s+(?:sueldo|salario)"
    r"|(?:compensation|remuneraci[oó]n)\s+(?:of|del|de)"
    r"|paquete\s+salarial"
    r")",
    re.IGNORECASE,
)
_OFFICIAL_RE = re.compile(
    r"(?:"
    r"primer\s+ministro"
    r"|prime\s+minister"
    r"|(?<!\d\s)(?<!\d)\bP\.?M\.?\b"
    r"|\bpresidentes?\b"
    r"|\bpresidents?\b"
    r"|\bministros?\b"
    r"|\bministers?\b"
    r"|\bministerial\b"
    r"|\bfuncionarios?\b"
    r"|\bpremiers?\b"
    r"|civil\s+servants?"
    r")",
    re.IGNORECASE,
)
_ARGENTINA_RE = re.compile(
    r"(?:"
    r"argentina"
    r"|argentin[oa]s?"
    r"|milei"
    r"|caputo"
    r"|casa\s+rosada"
    r"|buenos\s+aires"
    r"|\bcaba\b"
    r")",
    re.IGNORECASE,
)


def _compile(patterns: Iterable[str]) -> List[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def is_low_consequence_foreign_trivia(*texts: str) -> Tuple[bool, str]:
    """High-precision flag for foreign official pay / benefits trivia.

    Returns (is_low_consequence, reason). Argentine public-sector wage stories
    are excluded so they can still reach the briefing.
    """
    blob = " ".join(t for t in texts if t)
    if not blob:
        return False, ""
    if _ARGENTINA_RE.search(blob):
        return False, ""
    if _COMPENSATION_RE.search(blob) and _OFFICIAL_RE.search(blob):
        return True, "foreign official compensation"
    return False, ""


def format_selection_flags(sig: Dict[str, Any]) -> str:
    """Render optional Flags: … suffix for a selection cluster line."""
    flags = []
    if sig.get("low_consequence"):
        reason = sig.get("low_consequence_reason") or "foreign domestic trivia"
        flags.append(f"low_consequence ({reason})")
    if not flags:
        return ""
    return " | Flags: " + "; ".join(flags)


def url_section(url: Optional[str]) -> Optional[str]:
    """Return the first meaningful path segment of a URL (its 'section').

    Skips purely numeric / date-like segments (e.g. '2026') so we get the
    semantic section when outlets prefix dates.
    """
    if not url:
        return None
    try:
        path = urlparse(url).path
    except Exception:
        return None
    for seg in path.split("/"):
        seg = seg.strip().lower()
        if not seg:
            continue
        if seg.isdigit():
            continue
        return seg
    return None


def is_advertorial(
    article: Dict[str, Any],
    sections: set,
    title_patterns: List[re.Pattern],
) -> Tuple[bool, str]:
    """Return (is_advertorial, reason) for a single article."""
    sec = url_section(article.get("url"))
    if sec and sec in sections:
        return True, f"section '{sec}'"
    title = article.get("title") or ""
    for pat in title_patterns:
        if pat.search(title):
            return True, f"title matches /{pat.pattern}/"
    return False, ""


class SignalConfig:
    """Resolved advertorial config (defaults, overridable via config.yaml)."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        sections = cfg.get("advertorial_sections")
        self.sections = set(s.lower() for s in sections) if sections else set(DEFAULT_ADVERTORIAL_SECTIONS)
        patterns = cfg.get("advertorial_title_patterns") or DEFAULT_ADVERTORIAL_TITLE_PATTERNS
        self.title_patterns = _compile(patterns)


def cluster_signals(
    article_ids: Iterable[int],
    by_id: Dict[int, Dict[str, Any]],
    config: SignalConfig,
    topic_summary: str = "",
) -> Dict[str, Any]:
    """Compute provenance + advertorial + consequence signals for one cluster.

    A cluster is flagged advertorial only when *every* article in it is
    advertorial — so a genuine story that merely got grouped with a stray
    promo item is not dropped.

    `low_consequence` is an annotation, not a hard drop: the selector prompt
    treats it as a red flag for foreign domestic trivia.
    """
    arts = [by_id[i] for i in article_ids if i in by_id]
    sources = sorted({(a.get("source") or "").strip() for a in arts if a.get("source")})
    sections = sorted({s for s in (url_section(a.get("url")) for a in arts) if s})

    adv_flags = [is_advertorial(a, config.sections, config.title_patterns) for a in arts]
    all_adv = bool(arts) and all(f[0] for f in adv_flags)
    reason = next((r for ok, r in adv_flags if ok), "") if all_adv else ""

    trivia_texts = [topic_summary]
    for a in arts:
        trivia_texts.append(a.get("title") or "")
        trivia_texts.append((a.get("summary") or "")[:240])
    low, low_reason = is_low_consequence_foreign_trivia(*trivia_texts)

    return {
        "sources": sources,
        "source_count": len(sources),
        "sections": sections,
        "advertorial": all_adv,
        "advertorial_reason": reason,
        "low_consequence": low,
        "low_consequence_reason": low_reason,
    }
