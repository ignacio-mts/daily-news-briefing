"""Hard post-LLM selection constraints: per-category min/max, no global trim.

Prompts alone failed (harvest 20260910-063016: 44 stories, all
``category=argentina``). After the model returns, this module is the source
of truth:

  1. Deduplicate by ``cluster_id`` (keep the first / highest-ranked).
  2. Relabel from the harvest feed category when articles are available, so a
     technology / science / world cluster is not left tagged ``argentina``
     just because the reader is Argentine.
  3. Cap each category at ``max_stories_per_category`` (keep highest-ranked
     within the category). This is the only total-size bound — there is no
     global trim, so later categories in ``category_order`` cannot be starved.
  4. If a configured category is below ``min_stories_per_category``, top up
     from leftover *real* clusters whose harvest category matches, ranked by
     outlet count then article count. Skip advertorial and low-consequence
     clusters. Never invent stories. If fewer worthy leftovers exist than the
     floor, take what is available — do not pad with junk.

Fill is deterministic (no second LLM pass).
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
    max_per_category: int = 10
    min_per_category: int = 3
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
        """Loose LLM hint only — never used as a post-process trim."""
        n = max(len(self.category_order), 1)
        return self.max_per_category * n


def load_selection_limits(config: Optional[Dict[str, Any]] = None) -> SelectionLimits:
    """Read per-category min/max from ``config.yaml`` ``project`` keys."""
    project = (config or {}).get("project") or {}
    max_overrides = project.get("max_stories_per_category_overrides") or {}
    min_overrides = project.get("min_stories_per_category_overrides") or {}
    raw_min = project.get("min_stories_per_category", 3)
    if isinstance(raw_min, dict):
        min_default = 3
        min_overrides = {**{str(k): int(v) for k, v in raw_min.items()}, **min_overrides}
    else:
        min_default = int(raw_min)
    return SelectionLimits(
        max_per_category=int(project.get("max_stories_per_category", 10)),
        min_per_category=min_default,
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


def cluster_is_worthy_fill(
    cluster: NewsCluster,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]],
    signal_config: Optional[SignalConfig] = None,
) -> Tuple[bool, Tuple[int, int]]:
    """Return (ok, score) for a leftover fill candidate.

    Score is ``(distinct_outlets, article_count)`` so better-sourced clusters
    are preferred. Advertorial and low-consequence clusters are rejected.
    """
    article_count = len(cluster.article_ids)
    if not articles_by_id:
        return True, (0, article_count)
    cfg = signal_config or SignalConfig()
    sig = cluster_signals(
        cluster.article_ids,
        articles_by_id,
        cfg,
        topic_summary=cluster.topic_summary,
    )
    if sig["advertorial"] or sig["low_consequence"]:
        return False, (0, article_count)
    return True, (int(sig["source_count"]), article_count)


def enforce_selection(
    selected: Sequence[SelectedStory],
    clusters: Sequence[NewsCluster],
    *,
    limits: SelectionLimits,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]] = None,
    signal_config: Optional[SignalConfig] = None,
) -> List[SelectedStory]:
    """Relabel, cap per category, then fill mins. Never global-trims."""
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
    """Top up short categories from leftover harvest-category clusters."""
    result = list(selected)
    selected_ids = {s.cluster_id for s in result}
    counts: Counter[str] = Counter(s.category for s in result)

    candidates_by_cat: Dict[str, List[Tuple[Tuple[int, int], NewsCluster]]] = defaultdict(list)
    for cluster in clusters:
        if cluster.id in selected_ids:
            continue
        cat = infer_cluster_category(cluster, articles_by_id)
        if not cat:
            continue
        ok, score = cluster_is_worthy_fill(cluster, articles_by_id, signal_config)
        if not ok:
            continue
        candidates_by_cat[cat].append((score, cluster))

    for cat in candidates_by_cat:
        candidates_by_cat[cat].sort(key=lambda item: item[0], reverse=True)

    floor_cats = list(limits.category_order)
    extra = [
        cat
        for cat in list(counts.keys()) + list(candidates_by_cat.keys())
        if cat not in floor_cats
    ]
    # Configured order first so later categories are filled, not skipped.
    for cat in floor_cats + extra:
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
    return result
