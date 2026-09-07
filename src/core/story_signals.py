"""Provenance and quality signals for news clusters.

These signals feed the selection stage so it can (a) prefer stories
corroborated by multiple independent outlets (consensus) and (b) hard-drop
advertorial / branded / product-PR content that a topic summary alone can't
distinguish from real news.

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


def _compile(patterns: Iterable[str]) -> List[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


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
) -> Dict[str, Any]:
    """Compute provenance + advertorial signals for one cluster.

    A cluster is flagged advertorial only when *every* article in it is
    advertorial — so a genuine story that merely got grouped with a stray
    promo item is not dropped.
    """
    arts = [by_id[i] for i in article_ids if i in by_id]
    sources = sorted({(a.get("source") or "").strip() for a in arts if a.get("source")})
    sections = sorted({s for s in (url_section(a.get("url")) for a in arts) if s})

    adv_flags = [is_advertorial(a, config.sections, config.title_patterns) for a in arts]
    all_adv = bool(arts) and all(f[0] for f in adv_flags)
    reason = next((r for ok, r in adv_flags if ok), "") if all_adv else ""

    return {
        "sources": sources,
        "source_count": len(sources),
        "sections": sections,
        "advertorial": all_adv,
        "advertorial_reason": reason,
    }
