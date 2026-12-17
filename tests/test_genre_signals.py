"""S4 from docs/IMPROVEMENT_REVIEW.md: the cluster-naming call returns a coarse
``genre`` (+ confidence) read from the RAW titles, before the summary is
laundered. A confident negative genre is hard-dropped before the selector
prompt; any negative genre fails the strict min-fill bar; primary-source
genres are shown to the selector and preferred by the fill.
"""

from src.core.config_file import resolve_config_path
import json
import logging
from unittest.mock import MagicMock

import pytest
import yaml
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.core.llm_cluster_maker import (
    NAMING_SYSTEM_PROMPT,
    SELECTION_SYSTEM_PROMPT,
    SELECTION_USER_PROMPT,
    BatchClusterSummaries,
    ClusterSummaryItem,
    LLMClusterMaker,
    NewsCluster,
    SelectedStory,
    fallback_summary_item,
    iter_selection_cluster_lines,
    load_all_articles,
    summaries_from_batch_result,
)
from src.core.selection_limits import (
    SelectionLimits,
    cluster_is_worthy_fill,
    enforce_selection,
    fill_verdict,
)
from src.core.story_signals import (
    DEFAULT_GENRE_HARD_DROP,
    GENRE_REJECT_CLASS,
    GENRES,
    HARD_DROP_CLASSES,
    PRIMARY_GENRES,
    REJECT_AFFILIATE_REVIEW,
    REJECT_CLASSES,
    REJECT_DEAL,
    REJECT_GOSSIP,
    REJECT_OPINION,
    REJECT_PRESS_RELEASE,
    REJECT_SERVICE,
    REJECT_SPONSORED,
    REJECT_SPORTS_ROUTINE,
    SELECTION_LINE_GENRES,
    SignalConfig,
    cluster_signals,
    format_selection_flags,
    format_selection_genre,
    genre_verdict,
    normalize_confidence,
    normalize_genre,
)

CFG = SignalConfig()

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
LIMITS = SelectionLimits(
    max_per_category=4,
    min_per_category=2,
    global_max=24,
    max_overrides={"technology": 5, "ciberseguridad": 5, "science": 5},
    category_order=CATEGORY_ORDER,
)


def _art(title: str, url: str, *, category: str = "technology", source: str = "Outlet", summary: str = "") -> dict:
    return {"title": title, "url": url, "category": category, "source": source, "summary": summary}


def _story(cluster_id: str, category: str) -> SelectedStory:
    return SelectedStory(cluster_id=cluster_id, category=category, reason="test")


# A laundered cluster: no regex in story_signals catches title, URL or topic.
CLEAN_ROVER = _art(
    "Rover's 2026 program for pet owners",
    "https://www.wired.com/story/rover-program/",
    source="Wired",
)
CLEAN_ROVER_TOPIC = "Rover expands its 2026 program with new perks for pet owners"


def _sig(article: dict, genre: str, conf, topic: str = "") -> dict:
    return cluster_signals(
        [1], {1: article}, CFG, topic_summary=topic or article["title"], genre=genre, genre_confidence=conf
    )


# ---------------------------------------------------------------------------
# Taxonomy + normalisation
# ---------------------------------------------------------------------------


def test_genre_taxonomy_maps_onto_reject_taxonomy():
    assert set(GENRE_REJECT_CLASS) <= set(GENRES)
    assert set(GENRE_REJECT_CLASS.values()) <= set(REJECT_CLASSES)
    assert set(GENRE_REJECT_CLASS.values()) <= HARD_DROP_CLASSES
    assert GENRE_REJECT_CLASS == {
        "deal": REJECT_DEAL,
        "review": REJECT_AFFILIATE_REVIEW,
        "howto": REJECT_SERVICE,
        "press_release": REJECT_PRESS_RELEASE,
        "sponsored": REJECT_SPONSORED,
        "sports": REJECT_SPORTS_ROUTINE,
        "gossip": REJECT_GOSSIP,
        "opinion": REJECT_OPINION,
    }
    assert set(DEFAULT_GENRE_HARD_DROP) <= set(GENRE_REJECT_CLASS)
    assert "opinion" not in DEFAULT_GENRE_HARD_DROP  # annotation only
    assert PRIMARY_GENRES == {"paper", "advisory", "investigation"}
    assert PRIMARY_GENRES <= SELECTION_LINE_GENRES
    assert not (SELECTION_LINE_GENRES & set(GENRE_REJECT_CLASS))
    assert "news" in GENRES and "other" in GENRES


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("deal", "deal"),
        ("Deal", "deal"),
        (" `review` ", "review"),
        ("how-to", "howto"),
        ("How To", "howto"),
        ("tutorial", "howto"),
        ("press release", "press_release"),
        ("PR", "press_release"),
        ("advertorial", "sponsored"),
        ("sport", "sports"),
        ("celebrity", "gossip"),
        ("op-ed", "opinion"),
        ("editorial", "opinion"),
        ("research", "paper"),
        ("study", "paper"),
        ("banana", "other"),
        (None, "other"),
        ("", "other"),
        (42, "other"),
    ],
)
def test_normalize_genre(raw, expected):
    assert normalize_genre(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        (0.9, 0.9),
        ("0.75", 0.75),
        (85, 0.85),
        ("85%", 0.85),
        ("high", 0.9),
        ("medium", 0.6),
        ("low", 0.3),
        (None, 0.0),
        ("", 0.0),
        ("n/a", 0.0),
        (True, 0.0),
        (-3, 0.0),
        (1.7, 0.017),
        (250, 1.0),
        (float("nan"), 0.0),
    ],
)
def test_normalize_confidence(raw, expected):
    assert normalize_confidence(raw) == pytest.approx(expected)


def test_models_normalise_genre_and_tolerate_missing_fields():
    item = ClusterSummaryItem(cluster_label=3, topic_summary="x", genre="Deal", genre_confidence="high")
    assert item.genre == "deal" and item.genre_confidence == pytest.approx(0.9)
    item = ClusterSummaryItem(cluster_label=3, topic_summary="x")
    assert item.genre == "other" and item.genre_confidence == 0.0
    item = ClusterSummaryItem(cluster_label=3, topic_summary="x", genre="banana", genre_confidence=7)
    assert item.genre == "other"
    # Old clusters.json entries (no genre) still load, and the new fields persist.
    legacy = NewsCluster(**{"id": "0001", "topic_summary": "t", "article_ids": [1]})
    assert legacy.genre == "other" and legacy.genre_confidence == 0.0
    dumped = NewsCluster(id="0002", topic_summary="t", article_ids=[2], genre="paper", genre_confidence=0.9).model_dump()
    assert dumped["genre"] == "paper" and dumped["genre_confidence"] == 0.9
    assert NewsCluster(**json.loads(json.dumps(dumped))).genre == "paper"


def test_config_yaml_genre_keys_load():
    with open(resolve_config_path(), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = SignalConfig(config["selection"])
    assert cfg.genre_hard_drop == set(DEFAULT_GENRE_HARD_DROP)
    assert cfg.genre_drop_min_confidence == pytest.approx(0.8)
    # Defaults when the block is absent / keys are garbage.
    assert SignalConfig().genre_hard_drop == set(DEFAULT_GENRE_HARD_DROP)
    assert SignalConfig({"genre_drop_min_confidence": "abc"}).genre_drop_min_confidence == pytest.approx(0.8)
    tight = SignalConfig({"genre_hard_drop": ["deal"], "genre_hard_drop_extra": ["How-To"], "genre_drop_min_confidence": 0.5})
    assert tight.genre_hard_drop == {"deal", "howto"}
    assert tight.genre_drop_min_confidence == pytest.approx(0.5)


def test_naming_prompt_asks_for_genre_before_laundering():
    for needle in ("genre", "`deal`", "`review`", "`howto`", "`press_release`", "`sponsored`",
                   "`sports`", "`gossip`", "`opinion`", "`paper`", "`advisory`", "`investigation`",
                   "`event`", "genre_confidence", "BEFORE", "even if it is phrased"):
        assert needle in NAMING_SYSTEM_PROMPT, needle
    # Original naming instructions are intact.
    assert "Remove all clickbait language" in NAMING_SYSTEM_PROMPT
    assert "Use the cluster_label exactly as provided" in NAMING_SYSTEM_PROMPT


def test_selection_prompt_documents_genre_line_and_flag():
    combined = SELECTION_SYSTEM_PROMPT + "\n" + SELECTION_USER_PROMPT
    assert "Genre: paper / advisory / investigation are primary sources" in combined
    assert "genre=deal|review|howto|press_release|sponsored|sports|gossip|opinion" in combined
    assert "trust the genre" in combined
    # S2/S3/S5 rules untouched.
    assert "HARD REJECT league football" in combined
    assert "HARD REJECT consumer deals" in combined
    assert "sports_whitelisted" in combined


# ---------------------------------------------------------------------------
# genre_verdict / cluster_signals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("genre", ["deal", "review", "howto", "sponsored", "gossip"])
def test_confident_junk_genre_hard_drops_laundered_cluster(genre):
    sig = _sig(CLEAN_ROVER, genre, 0.9, topic=CLEAN_ROVER_TOPIC)
    assert sig["hard_drop"] is True, sig
    assert sig["reject_class"] == GENRE_REJECT_CLASS[genre]
    assert sig["fill_reject"] is True
    assert sig["fill_reject_class"] == GENRE_REJECT_CLASS[genre]
    assert f"genre={genre}" in sig["hard_drop_reason"]
    # No deterministic regex fired: the drop is purely the genre.
    assert sig["advertorial"] is False and sig["noise"] is False and sig["press_release"] is False
    # Dropped clusters don't need a Flags: rendering.
    assert "genre=" not in format_selection_flags(sig)


@pytest.mark.parametrize("genre", ["deal", "review", "howto", "sponsored", "gossip", "sports", "press_release"])
def test_low_confidence_junk_genre_is_flagged_and_blocks_fill_not_prompt(genre):
    sig = _sig(CLEAN_ROVER, genre, 0.6, topic=CLEAN_ROVER_TOPIC)
    assert sig["hard_drop"] is False
    assert sig["reject_class"] is None
    assert sig["genre_reject_class"] == GENRE_REJECT_CLASS[genre]
    assert sig["fill_reject"] is True
    assert f"genre={genre} (0.60)" in format_selection_flags(sig)
    assert "below 0.80" in sig["genre_reason"]


def test_confidence_threshold_is_inclusive_and_configurable():
    assert _sig(CLEAN_ROVER, "deal", 0.8)["hard_drop"] is True
    assert _sig(CLEAN_ROVER, "deal", 0.79)["hard_drop"] is False
    loose = SignalConfig({"genre_drop_min_confidence": 0.5})
    sig = cluster_signals([1], {1: CLEAN_ROVER}, loose, topic_summary=CLEAN_ROVER_TOPIC, genre="deal", genre_confidence=0.55)
    assert sig["hard_drop"] is True
    only_deal = SignalConfig({"genre_hard_drop": ["deal"]})
    sig = cluster_signals([1], {1: CLEAN_ROVER}, only_deal, topic_summary="x", genre="review", genre_confidence=0.99)
    assert sig["hard_drop"] is False and sig["fill_reject"] is True


def test_missing_confidence_never_hard_drops():
    sig = _sig(CLEAN_ROVER, "deal", None)
    assert sig["hard_drop"] is False and sig["fill_reject"] is True
    assert "genre=deal (0.00)" in format_selection_flags(sig)


def test_opinion_and_analysis_only_annotate():
    op = _sig(CLEAN_ROVER, "opinion", 0.99, topic="Why the pet-care market is overrated")
    assert op["hard_drop"] is False
    assert op["fill_reject"] is True and op["fill_reject_class"] == REJECT_OPINION
    assert "genre=opinion (0.99)" in format_selection_flags(op)
    an = _sig(CLEAN_ROVER, "analysis", 0.99)
    assert an["hard_drop"] is False and an["fill_reject"] is False
    assert format_selection_flags(an) == ""
    assert format_selection_genre(an) == " | Genre: analysis"


@pytest.mark.parametrize("genre", ["news", "paper", "advisory", "investigation", "event", "other"])
def test_positive_genres_never_reject(genre):
    sig = _sig(CLEAN_ROVER, genre, 1.0)
    assert sig["hard_drop"] is False and sig["fill_reject"] is False
    assert sig["genre_reject_class"] is None
    assert sig["genre_primary"] is (genre in PRIMARY_GENRES)
    assert "genre=" not in format_selection_flags(sig)
    expected_line = f" | Genre: {genre}" if genre in SELECTION_LINE_GENRES else ""
    assert format_selection_genre(sig) == expected_line


def test_genre_never_rescues_a_deterministic_drop():
    """A regex-caught deal stays dropped even if the model says `news`."""
    deal = _art("Get 20% off Rover pet sitting this week", "https://www.theverge.com/good-deals/243/rover", source="The Verge")
    sig = _sig(deal, "news", 1.0, topic="Rover expands its program")
    assert sig["hard_drop"] is True and sig["reject_class"] == REJECT_DEAL


def test_howto_genre_is_exempt_where_service_sections_are():
    quanta = _art(
        "How to Build an Origami Computer",
        "https://www.quantamagazine.org/how-to-build-an-origami-computer-20260916/",
        category="science",
        source="Quanta Magazine",
    )
    sig = cluster_signals([1], {1: quanta}, CFG, topic_summary="Origami computation", genre="howto", genre_confidence=0.95)
    assert sig["hard_drop"] is False and sig["fill_reject"] is False
    assert sig["genre_reject_class"] is None and "exempt in science" in sig["genre_reason"]
    finde = _art(
        "Qué hacer en Buenos Aires este fin de semana",
        "https://www.timeout.com/es/buenos-aires/que-hacer/finde",
        category="actividades",
        source="Time Out",
    )
    sig = cluster_signals([1], {1: finde}, CFG, topic_summary="Planes para el finde", genre="howto", genre_confidence=0.95)
    assert sig["hard_drop"] is False and sig["fill_reject"] is False
    # Same genre in technology: dropped.
    tech = {**quanta, "category": "technology"}
    sig = cluster_signals([1], {1: tech}, CFG, topic_summary="Origami computation", genre="howto", genre_confidence=0.95)
    assert sig["hard_drop"] is True and sig["reject_class"] == REJECT_SERVICE


def test_gossip_and_deal_genres_are_exempt_in_actividades():
    show = _art(
        "Se estrena una nueva obra en el Teatro San Martín",
        "https://www.timeout.com/es/buenos-aires/teatro/obra",
        category="actividades",
        source="Time Out",
    )
    sig = cluster_signals([1], {1: show}, CFG, topic_summary="Estreno teatral", genre="gossip", genre_confidence=0.9)
    assert sig["hard_drop"] is False and sig["fill_reject"] is False
    tickets = _art(
        "Tickets for Primavera Sound BA go on sale now",
        "https://indiehoy.com/recitales/primavera-sound/",
        category="actividades",
        source="Indie Hoy",
    )
    sig = cluster_signals([1], {1: tickets}, CFG, topic_summary="Primavera Sound BA", genre="deal", genre_confidence=0.9)
    assert sig["hard_drop"] is False and sig["fill_reject"] is False
    # …but gossip in argentina is dropped.
    sig = cluster_signals([1], {1: {**show, "category": "argentina"}}, CFG, topic_summary="Estreno", genre="gossip", genre_confidence=0.9)
    assert sig["hard_drop"] is True and sig["reject_class"] == REJECT_GOSSIP


def test_sports_genre_respects_exceptional_events_allow_list():
    league = _art("River le ganó a Boca en el Monumental", "https://www.infobae.com/2026/09/16/river-boca/", category="argentina", source="Infobae")
    sig = cluster_signals([1], {1: league}, CFG, topic_summary="River venció a Boca", genre="sports", genre_confidence=0.95)
    assert sig["hard_drop"] is True and sig["reject_class"] == REJECT_SPORTS_ROUTINE
    final = _art(
        "Argentina vence a Francia y es campeón del mundo",
        "https://www.infobae.com/2026/07/19/argentina-campeon/",
        category="argentina",
        source="Infobae",
    )
    sig = cluster_signals([1], {1: final}, CFG, topic_summary="Argentina campeón del mundo", genre="sports", genre_confidence=0.95)
    assert sig["hard_drop"] is False and sig["fill_reject"] is False
    assert sig["genre_reject_class"] is None
    assert sig["sports_whitelisted"] is True
    assert "sports_whitelisted" in format_selection_flags(sig)
    # Keyword only in the topic summary is enough.
    sig = cluster_signals([1], {1: league}, CFG, topic_summary="Final de la Libertadores: River campeón", genre="sports", genre_confidence=0.95)
    assert sig["hard_drop"] is False and sig["sports_whitelisted"] is True


def test_press_release_genre_drops_single_outlet_but_flags_two_outlets():
    yahoo = _art(
        "Acme Robotics Announces Strategic Partnership With Globex",
        "https://finance.yahoo.com/news/acme-globex.html",
        category="business",
        source="Yahoo Finance",
    )
    cnbc = _art("Acme and Globex team up on warehouse robots", "https://www.cnbc.com/2026/09/16/acme-globex.html", category="business", source="CNBC")
    alone = cluster_signals([1], {1: yahoo}, CFG, topic_summary="Acme y Globex se asocian", genre="press_release", genre_confidence=0.9)
    assert alone["hard_drop"] is True and alone["reject_class"] == REJECT_PRESS_RELEASE
    two = cluster_signals([1, 2], {1: yahoo, 2: cnbc}, CFG, topic_summary="Acme y Globex se asocian", genre="press_release", genre_confidence=0.9)
    assert two["hard_drop"] is False
    assert two["fill_reject"] is True and two["fill_reject_class"] == REJECT_PRESS_RELEASE
    assert "genre=press_release (0.90)" in format_selection_flags(two)
    assert "2 outlets" in two["genre_reason"]


def test_genre_verdict_direct_api():
    v = genre_verdict("deal", 0.9, CFG)
    assert (v.genre, v.reject_class, v.hard_drop) == ("deal", REJECT_DEAL, True)
    v = genre_verdict("paper", 0.9, CFG)
    assert v.reject_class is None and v.primary is True and v.hard_drop is False
    v = genre_verdict("sports", 0.9, CFG, exceptional_sport=True)
    assert v.reject_class is None and v.sports_whitelisted is True
    v = genre_verdict("press_release", 0.9, CFG, source_count=3)
    assert v.reject_class == REJECT_PRESS_RELEASE and v.hard_drop is False
    v = genre_verdict("garbage", "high", CFG)
    assert v.genre == "other" and v.reject_class is None


# ---------------------------------------------------------------------------
# Prompt lines (with and without article join)
# ---------------------------------------------------------------------------


def test_iter_selection_cluster_lines_drops_confident_junk_genre_and_labels_primary():
    by_id = {
        1: CLEAN_ROVER,
        2: _art("Sony's flagship headphones, 2026 edition", "https://www.theverge.com/tech/24/sony", source="The Verge"),
        3: _art("Room-temperature superconductor confirmed", "https://www.nature.com/articles/d41586-026-00001", category="science", source="Nature"),
        4: _art("Nvidia announces Rubin GPU", "https://www.theverge.com/ai/24/nvidia-rubin", source="The Verge"),
        5: _art("Why AI hype is overblown", "https://www.wired.com/story/ai-hype/", source="Wired"),
    }
    clusters = [
        NewsCluster(id="0001", topic_summary=CLEAN_ROVER_TOPIC, article_ids=[1], genre="deal", genre_confidence=0.9),
        NewsCluster(id="0002", topic_summary="Sony's flagship headphones reach a new price point", article_ids=[2], genre="deal", genre_confidence=0.55),
        NewsCluster(id="0003", topic_summary="Nature: superconductor a temperatura ambiente", article_ids=[3], genre="paper", genre_confidence=0.95),
        NewsCluster(id="0004", topic_summary="Nvidia presenta Rubin", article_ids=[4], genre="news", genre_confidence=0.9),
        NewsCluster(id="0005", topic_summary="Columna sobre el hype de IA", article_ids=[5], genre="opinion", genre_confidence=0.9),
    ]
    stats: dict = {}
    lines, dropped = iter_selection_cluster_lines(clusters, articles_by_id=by_id, drop_stats=stats)
    assert dropped == 1 and stats == {REJECT_DEAL: 1}
    assert [l.split(" | ")[0] for l in lines] == ["ClusterID: 0002", "ClusterID: 0003", "ClusterID: 0004", "ClusterID: 0005"]
    assert "Flags: genre=deal (0.55)" in lines[0]
    assert "| Genre: paper |" in lines[1] and "Flags:" not in lines[1]
    assert "Genre:" not in lines[2] and "Flags:" not in lines[2]
    assert "Flags: genre=opinion (0.90)" in lines[3]


def test_topic_only_path_applies_genre_too():
    clusters = [
        NewsCluster(id="0001", topic_summary=CLEAN_ROVER_TOPIC, article_ids=[1], genre="deal", genre_confidence=0.9),
        NewsCluster(id="0002", topic_summary=CLEAN_ROVER_TOPIC, article_ids=[2], genre="deal", genre_confidence=0.4),
        NewsCluster(id="0003", topic_summary="CISA suma tres CVE al catálogo KEV", article_ids=[3], genre="advisory", genre_confidence=0.9),
        NewsCluster(id="0004", topic_summary="Argentina campeón del mundo", article_ids=[4], genre="sports", genre_confidence=0.9),
        NewsCluster(id="0005", topic_summary="River venció a Boca", article_ids=[5], genre="sports", genre_confidence=0.9),
    ]
    stats: dict = {}
    lines, dropped = iter_selection_cluster_lines(clusters, drop_stats=stats)
    assert dropped == 2 and stats == {REJECT_DEAL: 1, REJECT_SPORTS_ROUTINE: 1}
    assert "0002" in lines[0] and "Flags: genre=deal (0.40)" in lines[0]
    assert "0003" in lines[1] and "| Genre: advisory" in lines[1]
    assert "0004" in lines[2] and "sports_whitelisted" in lines[2]


def test_drop_advertorials_false_keeps_genre_junk_in_prompt():
    clusters = [NewsCluster(id="0001", topic_summary=CLEAN_ROVER_TOPIC, article_ids=[1], genre="deal", genre_confidence=0.9)]
    lines, dropped = iter_selection_cluster_lines(clusters, articles_by_id={1: CLEAN_ROVER}, drop_advertorials=False)
    assert dropped == 0 and len(lines) == 1
    lines, dropped = iter_selection_cluster_lines(clusters, drop_advertorials=False)
    assert dropped == 0 and len(lines) == 1


# ---------------------------------------------------------------------------
# Min-fill (S3) agrees with the genre
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("genre,conf", [("deal", 0.9), ("review", 0.9), ("howto", 0.9), ("sponsored", 0.9), ("gossip", 0.9),
                                        ("deal", 0.3), ("opinion", 0.9), ("press_release", 0.9), ("sports", 0.9)])
def test_enforce_min_does_not_fill_with_negative_genre_leftover(genre, conf, caplog):
    selected = [_story("0001", "argentina")]
    clusters = [
        NewsCluster(id="0001", topic_summary="macro", article_ids=[1]),
        NewsCluster(id="0049", topic_summary=CLEAN_ROVER_TOPIC, article_ids=[49], genre=genre, genre_confidence=conf),
    ]
    articles = {
        1: _art("dólar", "https://tn.com.ar/economia/2026/09/16/dolar/", category="argentina", source="TN"),
        49: CLEAN_ROVER,
    }
    ok, _ = cluster_is_worthy_fill(clusters[1], articles)
    assert ok is False
    _ok, _score, reason = fill_verdict(clusters[1], articles)
    assert reason.startswith(f"{GENRE_REJECT_CLASS[genre]}: genre={genre}"), reason
    with caplog.at_level(logging.INFO, logger="news_briefing"):
        out = enforce_selection(selected, clusters, limits=LIMITS, articles_by_id=articles)
    assert "0049" not in {s.cluster_id for s in out}
    assert any("Fill candidate 0049 rejected for technology" in r.getMessage() for r in caplog.records)


def test_enforce_min_prefers_primary_genre_among_equal_leftovers():
    selected = [_story("0001", "argentina")]
    clusters = [
        NewsCluster(id="0001", topic_summary="macro", article_ids=[1]),
        NewsCluster(id="0500", topic_summary="Nature Careers: cómo negociar un postdoc", article_ids=[500], genre="news", genre_confidence=0.7),
        NewsCluster(id="0501", topic_summary="Nature: superconductor a temperatura ambiente", article_ids=[501], genre="paper", genre_confidence=0.9),
        NewsCluster(id="0502", topic_summary="Nature: nuevo telescopio", article_ids=[502], genre="news", genre_confidence=0.7),
    ]
    articles = {
        1: _art("dólar", "https://tn.com.ar/economia/2026/09/16/dolar/", category="argentina", source="TN"),
        500: _art("Negotiating a postdoc", "https://www.nature.com/articles/d41586-026-00002", category="science", source="Nature"),
        501: _art("Room-temperature superconductor confirmed", "https://www.nature.com/articles/d41586-026-00001", category="science", source="Nature"),
        502: _art("New telescope", "https://www.nature.com/articles/d41586-026-00003", category="science", source="Nature"),
    }
    out = enforce_selection(selected, clusters, limits=LIMITS, articles_by_id=articles)
    science = [s.cluster_id for s in out if s.category == "science"]
    assert len(science) == 2 and science[0] == "0501"
    _ok, score, _ = fill_verdict(clusters[2], articles)
    assert score == (1, 1, 1)
    _ok, score, _ = fill_verdict(clusters[1], articles)
    assert score == (1, 0, 1)


def test_more_outlets_still_beat_primary_genre_in_fill():
    selected = [_story("0001", "argentina")]
    clusters = [
        NewsCluster(id="0001", topic_summary="macro", article_ids=[1]),
        NewsCluster(id="0600", topic_summary="Paper", article_ids=[600], genre="paper", genre_confidence=0.9),
        NewsCluster(id="0601", topic_summary="Two outlets", article_ids=[601, 602], genre="news", genre_confidence=0.9),
    ]
    articles = {
        1: _art("dólar", "https://tn.com.ar/economia/2026/09/16/dolar/", category="argentina", source="TN"),
        600: _art("Paper", "https://www.nature.com/articles/a", category="science", source="Nature"),
        601: _art("Finding", "https://www.sciencenews.org/article/a", category="science", source="ScienceNews"),
        602: _art("Finding", "https://phys.org/news/a.html", category="science", source="Phys.org"),
    }
    out = enforce_selection(selected, clusters, limits=LIMITS, articles_by_id=articles)
    science = [s.cluster_id for s in out if s.category == "science"]
    assert science == ["0601", "0600"]


# ---------------------------------------------------------------------------
# Naming call plumbing
# ---------------------------------------------------------------------------


def _fake_maker(payload: dict) -> LLMClusterMaker:
    maker = LLMClusterMaker.__new__(LLMClusterMaker)
    provider = MagicMock()
    provider.llm = RunnableLambda(lambda _messages: AIMessage(content=json.dumps(payload)))

    class _Pool:
        def invoke(self, fn, error_prefix=""):
            return fn(provider)

    maker._pool = _Pool()
    maker.embeddings_model = None
    return maker


def test_batch_summaries_return_genre_and_survive_sloppy_model_output():
    payload = {
        "summaries": [
            {"cluster_label": 0, "topic_summary": "Rover expands its 2026 referral program", "genre": "Deal", "genre_confidence": "0.9"},
            {"cluster_label": 1, "topic_summary": "MIT reports a room-temperature superconductor", "genre": "research", "genre_confidence": 85},
            {"cluster_label": 2, "topic_summary": "Something odd", "genre": "banana", "genre_confidence": "high"},
            {"cluster_label": 3, "topic_summary": "No genre at all"},
            {"cluster_label": 0, "topic_summary": "duplicate answer, ignored", "genre": "news"},
            {"cluster_label": 99, "topic_summary": "not in the batch"},
        ]
    }
    batch = {0: [{"title": "Get 20% off Rover"}], 1: [{"title": "Superconductor"}], 2: [{"title": "x"}], 3: [{"title": "y"}]}
    out = _fake_maker(payload)._get_batch_cluster_summaries(batch)
    assert set(out) == {0, 1, 2, 3}
    assert (out[0].genre, out[0].genre_confidence) == ("deal", pytest.approx(0.9))
    assert out[0].topic_summary.startswith("Rover expands")
    assert (out[1].genre, out[1].genre_confidence) == ("paper", pytest.approx(0.85))
    assert out[2].genre == "other"
    assert (out[3].genre, out[3].genre_confidence) == ("other", 0.0)


def test_summaries_from_batch_result_and_fallback_item():
    result = BatchClusterSummaries(summaries=[ClusterSummaryItem(cluster_label=7, topic_summary="t", genre="advisory", genre_confidence=0.8)])
    out = summaries_from_batch_result(result, {7: [], 8: []})
    assert list(out) == [7] and out[7].genre == "advisory"
    fb = fallback_summary_item(8, [{"title": "  Raw clickbait title  "}])
    assert fb.cluster_label == 8 and fb.topic_summary == "Raw clickbait title"
    assert fb.genre == "other" and fb.genre_confidence == 0.0
    assert fallback_summary_item(9, []).topic_summary == "Noticia sin título"


def test_naming_prompt_lists_every_genre_in_format_instructions():
    from langchain_core.output_parsers import PydanticOutputParser

    instructions = PydanticOutputParser(pydantic_object=BatchClusterSummaries).get_format_instructions()
    for g in GENRES:
        assert g in instructions, g
    assert "genre_confidence" in instructions


# ---------------------------------------------------------------------------
# D6 guard used by the labelling tool (S1): root state files are not articles
# ---------------------------------------------------------------------------


def test_load_all_articles_ignores_root_state_files(tmp_path):
    run = tmp_path / "20260916-063006"
    (run / "technology" / "the_verge").mkdir(parents=True)
    for name in ("a", "b"):
        (run / "technology" / "the_verge" / f"{name}.json").write_text(json.dumps({"title": name, "category": "technology"}))
    before = {a["title"]: a["temp_id"] for a in load_all_articles(str(run))}
    for state in ("clusters.json", "selections.json", "redactions.json", "weather.json", "run_report.json"):
        (run / state).write_text("{}")
    (run / "labels.jsonl").write_text("{}\n")
    after = {a["title"]: a["temp_id"] for a in load_all_articles(str(run))}
    assert before == after and set(before) == {"a", "b"}
