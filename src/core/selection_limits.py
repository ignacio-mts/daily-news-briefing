"""Hard post-LLM selection constraints: per-category min/max + global ceiling.

Prompts alone failed (harvest 20260910-063016: 44 stories, all
``category=argentina``). After the model returns, this module is the source
of truth:

  1. Deduplicate by ``cluster_id`` (keep the first / highest-ranked).
  2. Relabel from the harvest feed category when articles are available, so a
     technology / science / world cluster is not left tagged ``argentina``
     just because the reader is Argentine.
  3. Cap each category at ``max_stories_per_category`` (keep highest-ranked
     within the category).
  4. If a configured category is below ``min_stories_per_category``, top up
     from leftover *real* clusters whose harvest category matches, ranked by
     outlet count then article count. The fill bar is deliberately stricter
     than the pre-prompt drop: a leftover is rejected if *any* article or
     the topic summary trips *any* deterministic signal — advertorial /
     deal / affiliate / sponsored, a noise URL section (league football,
     farándula, horoscope, opinion, affiliate vertical), a wire press
     release, a service-journalism title, an affiliate disclosure in the
     body, a negative naming ``genre`` (S4: deal / review / howto /
     press_release / sponsored / sports / gossip / opinion, any confidence),
     or foreign-trivia ``low_consequence`` (harvest 20260916-063006
     cluster 0049 — a Wired Rover promo clustered with a weaker sibling —
     was min-filled into technology; PR #18 closed the deal path, this
     closes the rest). Never invent stories. If fewer worthy leftovers exist
     than the floor, take what is available and log ``fill skipped`` —
     a short category beats a padded one.
  5. If the list still exceeds ``global_max_stories``, trim surplus first
     (count above the per-category floor), walking ``category_order`` from
     the end so lower-priority categories give up extras before earlier ones.
     Within a category, drop the lowest-ranked story (last kept). Only dip
     below a floor if every category is already at its min and the global
     ceiling still requires more cuts.

The original global trim (PR #15 first commit) evicted ``argentina`` then
popped from the end of the list, which starved later categories after fill.
This version keeps the same "drop lowest-ranked last" mechanic but protects
floors so every category can still have stories when worthy clusters exist.

Fill and trim are deterministic (no second LLM pass).
"""
from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.core.llm_cluster_maker import NewsCluster, SelectedStory
from src.core.story_signals import SignalConfig, cluster_signals

logger = logging.getLogger("news_briefing")


@dataclass(frozen=True)
class SelectionLimits:
    max_per_category: int = 4
    min_per_category: int = 2
    global_max: int = 24
    max_overrides: Dict[str, int] = field(default_factory=dict)
    min_overrides: Dict[str, int] = field(default_factory=dict)
    category_order: List[str] = field(default_factory=list)

    def cap_for(self, category: str) -> int:
        if category in self.max_overrides:
            return int(self.max_overrides[category])
        return int(self.max_per_category)

    def floor_for(self, category: str) -> int:
        if category in self.min_overrides:
            return int(self.min_overrides[category])
        return int(self.min_per_category)

    def prompt_ceiling(self) -> int:
        """Loose LLM hint: sum of per-category caps, never above global_max.

        ``global_max <= 0`` disables the ceiling (tests / unlimited mode).
        """
        cats = self.category_order or ["_"]
        per_cat_total = sum(self.cap_for(cat) for cat in cats)
        if self.global_max > 0:
            return min(per_cat_total, int(self.global_max))
        return per_cat_total


def load_selection_limits(config: Optional[Dict[str, Any]] = None) -> SelectionLimits:
    """Read per-category min/max and global ceiling from ``config.yaml``."""
    project = (config or {}).get("project") or {}
    max_overrides = project.get("max_stories_per_category_overrides") or {}
    min_overrides = project.get("min_stories_per_category_overrides") or {}
    raw_min = project.get("min_stories_per_category", 2)
    if isinstance(raw_min, dict):
        min_default = 2
        min_overrides = {**{str(k): int(v) for k, v in raw_min.items()}, **min_overrides}
    else:
        min_default = int(raw_min)
    raw_global = project.get("global_max_stories", 24)
    global_max = int(raw_global) if raw_global is not None else 0
    return SelectionLimits(
        max_per_category=int(project.get("max_stories_per_category", 4)),
        min_per_category=min_default,
        global_max=global_max,
        max_overrides={str(k): int(v) for k, v in max_overrides.items()},
        min_overrides={str(k): int(v) for k, v in min_overrides.items()},
        category_order=list(project.get("category_order") or []),
    )


def infer_cluster_category(
    cluster: NewsCluster,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Optional[str]:
    """Majority harvest-feed category of the cluster's articles, if known.

    Clustering is per-category, so a cluster almost always has a single
    harvest bucket. That bucket is a better category label than an LLM that
    collapsed everything to ``argentina``.
    """
    by_id = articles_by_id or {}
    counts: Counter[str] = Counter()
    for aid in cluster.article_ids:
        art = by_id.get(aid)
        if not art:
            continue
        cat = (art.get("category") or "").strip()
        if cat:
            counts[cat] += 1
    if not counts:
        return None
    return counts.most_common(1)[0][0]


FillScore = Tuple[int, int, int]


def fill_verdict(
    cluster: NewsCluster,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]],
    signal_config: Optional[SignalConfig] = None,
) -> Tuple[bool, FillScore, str]:
    """Return (ok, score, reject_reason) for a leftover fill candidate.

    Score is ``(distinct_outlets, primary_genre, article_count)`` so
    better-sourced clusters are preferred and, among equals, a ``paper`` /
    ``advisory`` / ``investigation`` (S4 genre) beats plain news — the
    single-source categories (science, ciber, investigación) otherwise
    degenerate into "first in the list". The bar is the strict
    ``fill_reject`` aggregate from ``cluster_signals``: any commercial
    article, any noise-section article (sports / gossip / service / opinion /
    affiliate vertical), any wire press release, any service-journalism
    title, an affiliate disclosure in the body, a deal-framed topic summary,
    a negative naming genre (any confidence), or a ``low_consequence`` hit
    all disqualify the cluster. Annotation-only flags that the LLM is trusted
    to weigh are *not* good enough for a leftover the LLM never ranked.
    """
    article_count = len(cluster.article_ids)
    if not articles_by_id:
        return True, (0, 0, article_count), ""
    cfg = signal_config or SignalConfig()
    sig = cluster_signals(
        cluster.article_ids,
        articles_by_id,
        cfg,
        topic_summary=cluster.topic_summary,
        genre=cluster.genre,
        genre_confidence=cluster.genre_confidence,
    )
    if sig.get("fill_reject"):
        reason = sig.get("fill_reject_reason") or sig.get("hard_drop_reason") or "red flag"
        cls = sig.get("fill_reject_class") or sig.get("reject_class")
        if cls:
            reason = f"{cls}: {reason}"
        return False, (0, 0, article_count), reason
    primary = 1 if sig.get("genre_primary") else 0
    return True, (int(sig["source_count"]), primary, article_count), ""


def cluster_is_worthy_fill(
    cluster: NewsCluster,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]],
    signal_config: Optional[SignalConfig] = None,
) -> Tuple[bool, FillScore]:
    """Return (ok, score) for a leftover fill candidate (see ``fill_verdict``)."""
    ok, score, _reason = fill_verdict(cluster, articles_by_id, signal_config)
    return ok, score


def enforce_selection(
    selected: Sequence[SelectedStory],
    clusters: Sequence[NewsCluster],
    *,
    limits: SelectionLimits,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]] = None,
    signal_config: Optional[SignalConfig] = None,
) -> List[SelectedStory]:
    """Relabel, cap per category, fill mins, then trim to the global ceiling."""
    clusters_by_id = {c.id: c for c in clusters}

    unique = _dedupe_keep_first(selected)
    unique = _relabel_from_harvest(unique, clusters_by_id, articles_by_id)
    unique = _cap_per_category(unique, limits)
    unique = _fill_category_mins(
        unique,
        clusters,
        limits=limits,
        articles_by_id=articles_by_id,
        signal_config=signal_config,
    )
    unique = _trim_global(unique, limits)
    return unique


def _dedupe_keep_first(selected: Iterable[SelectedStory]) -> List[SelectedStory]:
    seen: set[str] = set()
    out: List[SelectedStory] = []
    for story in selected:
        if story.cluster_id in seen:
            continue
        seen.add(story.cluster_id)
        out.append(story)
    return out


def _relabel_from_harvest(
    selected: Sequence[SelectedStory],
    clusters_by_id: Dict[str, NewsCluster],
    articles_by_id: Optional[Dict[int, Dict[str, Any]]],
) -> List[SelectedStory]:
    if not articles_by_id:
        return list(selected)
    out: List[SelectedStory] = []
    for story in selected:
        cluster = clusters_by_id.get(story.cluster_id)
        if cluster is None:
            out.append(story)
            continue
        native = infer_cluster_category(cluster, articles_by_id)
        if native and native != story.category:
            out.append(story.model_copy(update={"category": native}))
        else:
            out.append(story)
    return out


def _cap_per_category(
    selected: Sequence[SelectedStory],
    limits: SelectionLimits,
) -> List[SelectedStory]:
    counts: Dict[str, int] = defaultdict(int)
    out: List[SelectedStory] = []
    for story in selected:
        cap = limits.cap_for(story.category)
        if counts[story.category] >= cap:
            continue
        counts[story.category] += 1
        out.append(story)
    return out


def _fill_category_mins(
    selected: Sequence[SelectedStory],
    clusters: Sequence[NewsCluster],
    *,
    limits: SelectionLimits,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]],
    signal_config: Optional[SignalConfig] = None,
) -> List[SelectedStory]:
    """Top up short categories from leftover harvest-category clusters.

    Only leftovers that clear ``fill_verdict`` are candidates. When a
    category stays below its floor because every leftover was rejected, the
    rejections are logged (``fill skipped``) so the run can be audited;
    the category is left short rather than padded.
    """
    result = list(selected)
    selected_ids = {s.cluster_id for s in result}
    counts: Counter[str] = Counter(s.category for s in result)

    candidates_by_cat: Dict[str, List[Tuple[FillScore, NewsCluster]]] = defaultdict(list)
    rejected_by_cat: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for cluster in clusters:
        if cluster.id in selected_ids:
            continue
        cat = infer_cluster_category(cluster, articles_by_id)
        if not cat:
            continue
        ok, score, reason = fill_verdict(cluster, articles_by_id, signal_config)
        if not ok:
            rejected_by_cat[cat].append((cluster.id, reason))
            logger.info(
                "Fill candidate %s rejected for %s (%s): %s",
                cluster.id,
                cat,
                reason,
                (cluster.topic_summary or "")[:80],
            )
            continue
        candidates_by_cat[cat].append((score, cluster))

    for cat in candidates_by_cat:
        candidates_by_cat[cat].sort(key=lambda item: item[0], reverse=True)

    floor_cats = list(limits.category_order)
    extra = [
        cat
        for cat in list(counts.keys()) + list(candidates_by_cat.keys()) + list(rejected_by_cat.keys())
        if cat not in floor_cats
    ]
    # Configured order first so later categories are filled, not skipped.
    for cat in dict.fromkeys(floor_cats + extra):
        floor = limits.floor_for(cat)
        cap = limits.cap_for(cat)
        pool = candidates_by_cat.get(cat) or []
        while counts[cat] < floor and counts[cat] < cap and pool:
            _score, cluster = pool.pop(0)
            if cluster.id in selected_ids:
                continue
            result.append(
                SelectedStory(
                    cluster_id=cluster.id,
                    category=cat,
                    reason=f"Category min fill ({cat}): leftover harvest-feed cluster.",
                )
            )
            selected_ids.add(cluster.id)
            counts[cat] += 1
            logger.info(
                "Filled %s from leftover cluster %s (%s)",
                cat,
                cluster.id,
                (cluster.topic_summary or "")[:80],
            )
        if counts[cat] < floor and counts[cat] < cap:
            rejected = rejected_by_cat.get(cat) or []
            logger.info(
                "Fill skipped for %s: %d/%d, no worthy leftovers (%d rejected: %s)",
                cat,
                counts[cat],
                floor,
                len(rejected),
                "; ".join(f"{cid} [{why}]" for cid, why in rejected[:5]) or "none available",
            )
    return result


def _trim_order(limits: SelectionLimits, categories: Iterable[str]) -> List[str]:
    """Lowest-priority first: reverse of ``category_order``, then leftovers."""
    ordered = list(limits.category_order)
    seen = set(ordered)
    extras = [cat for cat in categories if cat not in seen]
    # Unknown categories are lowest priority (trimmed first), then reverse order.
    return extras + list(reversed(ordered))


def _pop_last_in_category(stories: List[SelectedStory], category: str) -> bool:
    """Drop the lowest-ranked (last) story in ``category``. Return True if dropped."""
    for i in range(len(stories) - 1, -1, -1):
        if stories[i].category == category:
            stories.pop(i)
            return True
    return False


def _trim_global(
    selected: Sequence[SelectedStory],
    limits: SelectionLimits,
) -> List[SelectedStory]:
    """Hard ceiling. Prefer surplus over floors; later categories first.

    Matches the original ``_trim_global`` "pop last match" eviction, but walks
    lower-priority categories and refuses to go below ``floor_for`` until every
    category is already at its min. ``global_max <= 0`` disables the trim.
    """
    if limits.global_max <= 0:
        return list(selected)
    stories = list(selected)
    while len(stories) > limits.global_max:
        counts: Counter[str] = Counter(s.category for s in stories)
        evicted = False
        for cat in _trim_order(limits, counts.keys()):
            if counts[cat] > limits.floor_for(cat):
                evicted = _pop_last_in_category(stories, cat)
                if evicted:
                    logger.info(
                        "Global trim: dropped surplus %s (now %s/%s, total %s)",
                        cat,
                        counts[cat] - 1,
                        limits.global_max,
                        len(stories),
                    )
                    break
        if evicted:
            continue
        # Last resort: every remaining story is at-or-below its floor.
        for cat in _trim_order(limits, counts.keys()):
            if counts[cat] > 0:
                evicted = _pop_last_in_category(stories, cat)
                if evicted:
                    logger.info(
                        "Global trim: dipped below min for %s to honor global_max=%s",
                        cat,
                        limits.global_max,
                    )
                    break
        if not evicted:
            stories.pop()
    return stories
