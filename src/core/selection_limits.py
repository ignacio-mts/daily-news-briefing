"""Hard post-LLM selection constraints: per-category min/max + global ceiling.

Prompts alone failed (harvest 20260910-063016: 44 stories, all
``category=argentina``). After the model returns, this module is the source
of truth:

  1. Deduplicate by ``cluster_id`` (keep the first / highest-ranked).
  2. Relabel from a confident Jev section choice when one is stored on the
     cluster; otherwise from the harvest feed category when articles are
     available, so a technology / science / world cluster is not left tagged
     ``argentina`` just because the reader is Argentine.
  3. Cross-section near-duplicate resolution (when topic-summary embeddings
     are provided). Clustering is per category, so the same event harvested
     from a world feed and a cyber feed becomes two cluster ids. Cosine
     similarity — the same helper as ``briefing_history.jsonl`` dedup — drops
     the extra copy. Pairs in a narrow band under the threshold can be
     confirmed by Jev; pairs outside that band are decided by the cosine
     comparison alone. The surviving copy is the more specific section in
     ``cross_section_priority`` (ciberseguridad beats world_news for an
     incident, science beats technology for a paper, technology beats world
     for a product). Every near-duplicate cluster is blocked so fill cannot
     put the event back. A section left under its floor is topped up from the
     next non-duplicate leftover, or left short: a repeat is worse than a
     short section.
  4. Cap each category at ``max_stories_per_category`` (keep highest-ranked
     within the category).
  5. If a configured category is below ``min_stories_per_category``, top up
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
  6. If the list still exceeds ``global_max_stories``, trim surplus first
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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.core.history import (
    DEFAULT_SIMILARITY_THRESHOLD,
    EMBEDDING_MODEL_NAME,
    cosine_similarity_matrix,
    embed_texts,
)
from src.core.llm_cluster_maker import NewsCluster, SelectedStory
from src.core.story_signals import SignalConfig, cluster_signals

# Earlier = more specific = wins when one event is clustered under several
# sections. Subject beats outrank general desks:
#   ciberseguridad > science > investigacion > technology > actividades
#   > business > argentina > world_news
# A cyber incident stays in ciberseguridad rather than Mundo or Tecnología;
# a paper stays in science rather than technology; a product stays in
# technology rather than world_news. argentina beats world_news so the same
# national event is not also told under Mundo. Edit
# ``project.cross_section_priority`` to change who wins; this constant is
# the default when config omits the list.
DEFAULT_CROSS_SECTION_PRIORITY: List[str] = [
    "ciberseguridad",
    "science",
    "investigacion",
    "technology",
    "actividades",
    "business",
    "argentina",
    "world_news",
]

logger = logging.getLogger("news_briefing")


@dataclass(frozen=True)
class SelectionLimits:
    max_per_category: int = 4
    min_per_category: int = 2
    global_max: int = 24
    max_overrides: Dict[str, int] = field(default_factory=dict)
    min_overrides: Dict[str, int] = field(default_factory=dict)
    category_order: List[str] = field(default_factory=list)
    # Most specific first. See DEFAULT_CROSS_SECTION_PRIORITY.
    cross_section_priority: List[str] = field(
        default_factory=lambda: list(DEFAULT_CROSS_SECTION_PRIORITY)
    )
    cross_section_similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD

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
    raw_priority = project.get("cross_section_priority")
    if raw_priority:
        priority = [str(cat) for cat in raw_priority]
    else:
        priority = list(DEFAULT_CROSS_SECTION_PRIORITY)
    raw_threshold = project.get(
        "cross_section_similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD
    )
    return SelectionLimits(
        max_per_category=int(project.get("max_stories_per_category", 4)),
        min_per_category=min_default,
        global_max=global_max,
        max_overrides={str(k): int(v) for k, v in max_overrides.items()},
        min_overrides={str(k): int(v) for k, v in min_overrides.items()},
        category_order=list(project.get("category_order") or []),
        cross_section_priority=priority,
        cross_section_similarity_threshold=float(raw_threshold),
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


def embeddings_by_cluster_id(
    clusters: Sequence[NewsCluster],
    model_name: str = EMBEDDING_MODEL_NAME,
) -> Dict[str, np.ndarray]:
    """Topic-summary embeddings keyed by cluster id.

    Empty when the model cannot be loaded. Callers then skip cross-section
    dedupe and keep the previous selection behavior.
    """
    if not clusters:
        return {}
    matrix = embed_texts([c.topic_summary or "" for c in clusters], model_name=model_name)
    if matrix is None:
        return {}
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.shape[0] != len(clusters):
        return {}
    return {c.id: np.asarray(matrix[i], dtype=np.float32) for i, c in enumerate(clusters)}


def enforce_selection(
    selected: Sequence[SelectedStory],
    clusters: Sequence[NewsCluster],
    *,
    limits: SelectionLimits,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]] = None,
    signal_config: Optional[SignalConfig] = None,
    embeddings: Optional[Mapping[str, np.ndarray]] = None,
    same_event_scores=None,
) -> List[SelectedStory]:
    """Relabel, collapse cross-section near-duplicates, cap, fill, trim.

    ``embeddings`` maps cluster id → topic-summary vector (same space as
    cross-day history dedup). When it is missing, cross-section dedupe is
    skipped so unit tests of the quota rules stay deterministic.

    ``same_event_scores(anchor_id, candidate_ids)`` returns Jev probabilities
    for pairs whose cosine sits in the ambiguous band. ``None`` keeps the
    cosine-only rule.
    """
    clusters_by_id = {c.id: c for c in clusters}

    unique = _dedupe_keep_first(selected)
    unique = _relabel_from_harvest(unique, clusters_by_id, articles_by_id)
    blocked: set[str] = set()
    if embeddings:
        unique, blocked = _resolve_cross_section_duplicates(
            unique,
            clusters,
            limits=limits,
            articles_by_id=articles_by_id,
            signal_config=signal_config,
            embeddings=embeddings,
            same_event_scores=same_event_scores,
        )
    unique = _cap_per_category(unique, limits)
    unique = _fill_category_mins(
        unique,
        clusters,
        limits=limits,
        articles_by_id=articles_by_id,
        signal_config=signal_config,
        blocked_ids=blocked,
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
    from src.core.jev_filter import section_override

    out: List[SelectedStory] = []
    for story in selected:
        cluster = clusters_by_id.get(story.cluster_id)
        if cluster is None:
            out.append(story)
            continue
        chosen = section_override(cluster)
        if not chosen and articles_by_id:
            chosen = infer_cluster_category(cluster, articles_by_id)
        if chosen and chosen != story.category:
            out.append(story.model_copy(update={"category": chosen}))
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


def _specificity_rank(category: str, priority: Sequence[str]) -> int:
    """Lower is more specific. Unknown categories sort last (least specific)."""
    try:
        return list(priority).index(category)
    except ValueError:
        return len(priority)


def _emit_dedupe(message: str) -> None:
    """Log and print. ``logger.info`` is silenced by the harvest logging setup."""
    logger.info(message)
    try:
        from rich.console import Console
        from rich.markup import escape

        Console().print(f"[dim]{escape(message)}[/dim]")
    except Exception:
        return


def _resolve_cross_section_duplicates(
    selected: Sequence[SelectedStory],
    clusters: Sequence[NewsCluster],
    *,
    limits: SelectionLimits,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]],
    signal_config: Optional[SignalConfig],
    embeddings: Mapping[str, np.ndarray],
    same_event_scores=None,
) -> Tuple[List[SelectedStory], set[str]]:
    """Keep one copy of each near-duplicate event, in the more specific section.

    Stories are considered most-specific-first, so a ciberseguridad selection
    claims the event before world_news is considered. If the editor only
    picked the general copy and a worthy cluster exists in a more specific
    section that still has room under its cap, the selection is retargeted
    to that cluster. Every cluster within the similarity threshold of a kept
    (or dropped) event is returned in the blocked set so min-fill cannot
    reintroduce it. Missing embeddings are kept: we only drop what we can
    prove is the same event.

    Cosine at or above the threshold is a duplicate, and cosine below the
    threshold minus ``DUPLICATE_AMBIGUOUS_BAND`` is not. ``same_event_scores``
    is consulted only inside that band. Without it, the band collapses to
    the threshold and the previous rule stands.
    """
    from src.core.jev_filter import (
        DUPLICATE_AMBIGUOUS_BAND,
        duplicate_confirmed,
        section_override,
    )

    priority = limits.cross_section_priority or list(DEFAULT_CROSS_SECTION_PRIORITY)
    threshold = float(limits.cross_section_similarity_threshold)
    band = DUPLICATE_AMBIGUOUS_BAND if same_event_scores is not None else 0.0
    floor = threshold - band
    clusters_by_id = {c.id: c for c in clusters}
    pair_scores: Dict[Tuple[str, str], float] = {}

    indexed_ids: List[str] = []
    rows: List[np.ndarray] = []
    for cluster in clusters:
        raw = embeddings.get(cluster.id)
        if raw is None:
            continue
        vec = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vec.size == 0:
            continue
        indexed_ids.append(cluster.id)
        rows.append(vec)
    matrix = np.vstack(rows) if rows else None

    def similar_ids(emb: np.ndarray) -> List[Tuple[str, float]]:
        if matrix is None:
            return []
        sims = cosine_similarity_matrix(np.asarray(emb, dtype=np.float32), matrix)
        row = np.asarray(sims[0]).reshape(-1)
        return [
            (indexed_ids[i], float(row[i]))
            for i in range(len(indexed_ids))
            if float(row[i]) >= floor
        ]

    def _pair_key(left: str, right: str) -> Tuple[str, str]:
        return (left, right) if left <= right else (right, left)

    def _fetch_band(anchor_id: str, emb: np.ndarray) -> None:
        if same_event_scores is None:
            return
        missing = [
            cid
            for cid, sim in similar_ids(emb)
            if cid != anchor_id and sim < threshold and _pair_key(anchor_id, cid) not in pair_scores
        ]
        if not missing:
            return
        try:
            got = same_event_scores(anchor_id, missing) or {}
        except Exception as exc:
            logger.warning("Jev same-event check failed (%s); cosine decision stands", exc)
            got = {}
        for cid in missing:
            raw = got.get(cid) if isinstance(got, Mapping) else None
            try:
                pair_scores[_pair_key(anchor_id, cid)] = float(raw) if raw is not None else -1.0
            except (TypeError, ValueError):
                pair_scores[_pair_key(anchor_id, cid)] = -1.0

    def _confirmed(anchor_id: str, other_id: str, sim: float, emb: np.ndarray) -> bool:
        noul = None
        if (
            same_event_scores is not None
            and anchor_id != other_id
            and floor <= sim < threshold
        ):
            key = _pair_key(anchor_id, other_id)
            if key not in pair_scores:
                _fetch_band(anchor_id, emb)
            raw = pair_scores.get(key)
            if raw is not None and raw >= 0:
                noul = raw
        return duplicate_confirmed(sim, threshold, noul)

    def block_near(anchor_id: str, emb: Optional[np.ndarray], blocked: set[str]) -> None:
        if emb is None:
            return
        for cid, sim in similar_ids(np.asarray(emb, dtype=np.float32)):
            if _confirmed(anchor_id, cid, sim, np.asarray(emb, dtype=np.float32)):
                blocked.add(cid)

    blocked: set[str] = set()
    kept_counts: Counter[str] = Counter()
    kept_items: List[Tuple[str, np.ndarray]] = []
    decisions: Dict[int, Optional[SelectedStory]] = {}
    order = sorted(
        range(len(selected)),
        key=lambda i: (_specificity_rank(selected[i].category, priority), i),
    )

    def near_kept(story_id: str, emb: Optional[np.ndarray]) -> bool:
        if emb is None or not kept_items:
            return False
        mat = np.vstack([vec for _, vec in kept_items])
        sims = cosine_similarity_matrix(np.asarray(emb, dtype=np.float32), mat)
        row = np.asarray(sims[0]).reshape(-1)
        vector = np.asarray(emb, dtype=np.float32)
        for i, sim in enumerate(row):
            if _confirmed(story_id, kept_items[i][0], float(sim), vector):
                return True
        return False

    for index in order:
        story = selected[index]
        story_emb = embeddings.get(story.cluster_id)
        if story.cluster_id in blocked or near_kept(story.cluster_id, story_emb):
            decisions[index] = None
            blocked.add(story.cluster_id)
            block_near(story.cluster_id, story_emb, blocked)
            _emit_dedupe(
                f"Cross-section dedupe: dropped {story.cluster_id} "
                f"({story.category}) — same event already kept"
            )
            continue

        replacement = story
        replacement_rank = _specificity_rank(story.category, priority)
        if story_emb is not None:
            for cid, sim in similar_ids(np.asarray(story_emb, dtype=np.float32)):
                if cid == story.cluster_id or cid in blocked:
                    continue
                if not _confirmed(story.cluster_id, cid, sim, np.asarray(story_emb, dtype=np.float32)):
                    continue
                cluster = clusters_by_id.get(cid)
                if cluster is None:
                    continue
                cat = section_override(cluster) or infer_cluster_category(cluster, articles_by_id)
                if not cat:
                    continue
                cat_rank = _specificity_rank(cat, priority)
                if cat_rank >= replacement_rank:
                    continue
                if kept_counts[cat] >= limits.cap_for(cat):
                    continue
                ok, _score, reason = fill_verdict(cluster, articles_by_id, signal_config)
                if not ok:
                    logger.info(
                        "Cross-section dedupe: not moving %s onto %s (%s): %s",
                        story.cluster_id,
                        cid,
                        cat,
                        reason,
                    )
                    continue
                replacement = SelectedStory(
                    cluster_id=cid,
                    category=cat,
                    reason=(
                        f"Same event as {story.cluster_id} ({story.category}); "
                        f"kept in {cat}, the more specific section."
                    ),
                )
                replacement_rank = cat_rank
                logger.info(
                    "Cross-section candidate %s (%s) sim=%.2f beats %s (%s)",
                    cid,
                    cat,
                    sim,
                    story.cluster_id,
                    story.category,
                )

        if replacement.cluster_id in blocked:
            decisions[index] = None
            blocked.add(story.cluster_id)
            block_near(story.cluster_id, story_emb, blocked)
            continue

        decisions[index] = replacement
        kept_counts[replacement.category] += 1
        blocked.add(story.cluster_id)
        blocked.add(replacement.cluster_id)
        rep_emb = embeddings.get(replacement.cluster_id)
        anchor = rep_emb if rep_emb is not None else story_emb
        anchor_id = replacement.cluster_id if rep_emb is not None else story.cluster_id
        if anchor is not None:
            kept_items.append((anchor_id, np.asarray(anchor, dtype=np.float32).reshape(-1)))
        block_near(anchor_id, anchor, blocked)
        if replacement.cluster_id != story.cluster_id:
            _emit_dedupe(
                f"Cross-section dedupe: moved {story.cluster_id} ({story.category}) "
                f"→ {replacement.cluster_id} ({replacement.category})"
            )

    kept = [decisions[i] for i in range(len(selected)) if decisions.get(i) is not None]
    return kept, blocked


def _fill_category_mins(
    selected: Sequence[SelectedStory],
    clusters: Sequence[NewsCluster],
    *,
    limits: SelectionLimits,
    articles_by_id: Optional[Dict[int, Dict[str, Any]]],
    signal_config: Optional[SignalConfig] = None,
    blocked_ids: Optional[Iterable[str]] = None,
) -> List[SelectedStory]:
    """Top up short categories from leftover harvest-category clusters.

    Only leftovers that clear ``fill_verdict`` are candidates. When a
    category stays below its floor because every leftover was rejected, the
    rejections are logged (``fill skipped``) so the run can be audited;
    the category is left short rather than padded.
    """
    result = list(selected)
    selected_ids = {s.cluster_id for s in result}
    # Near-duplicate clusters of a story already kept in another section.
    # Skipping them here is what stops min-fill from narrating the event twice.
    cross_blocked = set(blocked_ids or ()) - selected_ids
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
            if cluster.id in cross_blocked:
                logger.info(
                    "Fill skipped cross-section duplicate %s for %s (%s)",
                    cluster.id,
                    cat,
                    (cluster.topic_summary or "")[:80],
                )
                continue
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
