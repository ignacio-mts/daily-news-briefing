"""Unit tests for selection interests, prompts, and low-consequence signals."""

from src.core.config_file import resolve_config_path
from collections import Counter
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from src.core.llm_cluster_maker import (
    SELECTION_SYSTEM_PROMPT,
    SELECTION_USER_PROMPT,
    NewsCluster,
    SelectedStory,
    iter_selection_cluster_lines,
)
from src.core.selection_limits import (
    DEFAULT_CROSS_SECTION_PRIORITY,
    SelectionLimits,
    cluster_is_worthy_fill,
    embeddings_by_cluster_id,
    enforce_selection,
    infer_cluster_category,
    load_selection_limits,
)
from src.core.story_signals import (
    SignalConfig,
    advertorial_reason_from_text,
    cluster_signals,
    format_selection_flags,
    is_advertorial,
    is_low_consequence_foreign_trivia,
)


def _interests() -> dict:
    with open(resolve_config_path(), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return {
        key: cat["interests"]
        for key, cat in config["categories"].items()
        if "interests" in cat
    }


def _author_interests() -> dict:
    """Interests of the author's private config.

    A few tests pin the exact wording of the author's editorial prompts
    (HARD REJECT lists, example brands, etc.). The generic
    config.example.yaml shipped in the public template intentionally words
    them differently, so those tests only run when a custom config.yaml
    (or NEWS_BRIEFING_CONFIG) is in use.
    """
    if resolve_config_path() == "config.example.yaml":
        pytest.skip("wording pinned to the author's config.yaml")
    return _interests()


def test_world_news_interests_reject_foreign_domestic_trivia():
    world = _author_interests()["world_news"]
    assert "política doméstica menor de otros países" in world
    assert "sueldos o beneficios de funcionarios extranjeros" in world
    assert "nombramientos y rotaciones burocráticas rutinarias" in world
    assert "crónicas parlamentarias locales" in world
    assert "consecuencia geopolítica, de mercados o relevante para Argentina" in world
    # Positive criteria stay in place.
    assert "guerras y conflictos armados" in world
    assert "resultados de elecciones importantes" in world
    assert "diplomacia entre potencias" in world


def test_argentina_interests_reject_local_noise():
    argentina = _author_interests()["argentina"]
    assert "trivia doméstica extranjera" in argentina
    assert "farándula" in argentina
    assert "chimento" in argentina
    assert "Gran Hermano" in argentina
    assert "recetas" in argentina
    assert "clima y pronósticos" in argentina
    assert "policiales locales" in argentina
    assert "transferencias" in argentina
    assert "alto impacto nacional" in argentina
    # Sports: only exceptional events; HARD reject league football / star filler.
    assert "HARD REJECT" in argentina
    assert "Mundiales" in argentina
    assert "Libertadores" in argentina
    assert "liga local" in argentina
    assert "Champions" in argentina
    assert "Messi" in argentina
    assert "CR7" in argentina
    assert "rumores de transferencias" in argentina
    assert "Liga Profesional" in argentina


def test_world_news_interests_reject_league_football():
    world = _author_interests()["world_news"]
    assert "mismas reglas DURAS" in world
    assert "fútbol de liga" in world
    assert "Champions" in world
    assert "Messi" in world
    assert "CR7" in world
    assert "transferencias" in world
    assert "Mundiales" in world


def test_technology_interests_hard_reject_consumer_deals():
    tech = _author_interests()["technology"]
    assert "HARD REJECT" in tech
    assert "X% off" in tech
    assert "cupones" in tech
    assert "códigos promocionales" in tech
    assert "Wirecutter" in tech
    assert "Rover" in tech
    assert "Uber Eats" in tech
    assert "PedidosYa" in tech
    assert "shopping afiliado" in tech
    assert "M&A o funding" in tech
    assert "marca de consumo" in tech
    assert "oferta/descuento" in tech
    # Positive tech criteria stay in place.
    assert "Inteligencia artificial" in tech
    assert "hardware" in tech


def test_business_and_argentina_interests_reject_consumer_deals():
    interests = _author_interests()
    assert "deals/cupones/descuentos de consumo" in interests["business"]
    assert "ofertas, cupones y descuentos de apps de consumo" in interests["argentina"]


def test_argentina_and_business_interests_reinforce_foreign_trivia_reject():
    interests = _author_interests()
    assert "trivia doméstica extranjera" in interests["argentina"]
    business = interests["business"]
    assert "paquetes salariales" in business
    assert "primeros ministros extranjeros" in business
    assert "mueva mercados, FX" in business
    assert "no es una historia de negocios" in business


def test_business_interests_reject_singapore_pm_pay_package():
    """Harvest 20260909-063020 cluster 0620 was assigned business as 'economics'."""
    business = _author_interests()["business"]
    assert "paquetes salariales" in business
    assert "ministros o primeros ministros extranjeros" in business


def test_singapore_pm_pay_package_is_flagged_by_prefilter():
    # The harvest wording must stay a negative example for the prefilter too.
    harvest = (
        "Singapore's Prime Minister announced a 64% pay rise for ministerial "
        "salaries, with his annual pay package rising to 3.6 million Singapore dollars."
    )
    flagged, reason = is_low_consequence_foreign_trivia(harvest)
    assert flagged, f"expected flag for harvest cluster 0620: {harvest}"
    assert reason == "foreign official compensation"


def test_selection_prompts_include_consequence_and_foreign_trivia_rules():
    combined = SELECTION_SYSTEM_PROMPT + "\n" + SELECTION_USER_PROMPT
    assert "Consequence test for THIS reader" in combined
    assert "why does this matter to me / to Argentina" in combined
    assert "interesting abroad" in combined
    assert "REJECT foreign domestic trivia (ALL categories, including business)" in combined
    assert "salary/compensation/pay packages of foreign officials" in combined
    assert "not \"economics\" just because they have a dollar figure" in combined
    assert "Outlets(1) on foreign domestic topics" in combined
    assert "low_consequence" in combined
    # Existing hard rules must not be loosened or dropped.
    assert "REJECT advertorial" in combined
    assert "HARD REJECT consumer deals" in combined
    assert "% off" in combined
    assert "promo codes" in combined
    assert "lifestyle-app promos" in combined
    assert "Rover" in combined
    assert "deal/discount" in combined
    assert "REJECT service / utility journalism" in combined
    assert "Sports — only exceptional events" in combined
    assert "HARD REJECT league football" in combined
    assert "Champions League routine summaries" in combined
    assert "transfer rumors" in combined
    assert "Messi/CR7" in combined
    assert "liga local" in combined
    assert "sports noise" in combined
    assert "Multi-source consensus" in combined
    # Category assignment must not collapse into argentina.
    assert "Diversify the briefing across the configured categories" in combined
    assert "do not collapse everything into argentina" in combined
    assert "Assign a Category by content affinity" in combined
    assert "must NOT be labeled `argentina` just because the reader is Argentine" in combined
    assert "Hard cap: at most {max_per_category} stories per category" in combined
    assert "Soft floor: at least {min_per_category} per category when worthy clusters exist" in combined
    assert "hard global ceiling of {global_max} stories" in combined
    assert "later categories must not be starved" in combined
    assert "{category_order}" in combined


def test_flags_singapore_pm_salary_raise():
    cases = [
        "Singapore PM to get salary raise after review",
        "El primer ministro de Singapur recibe un aumento de sueldo",
        "Prime Minister Wong awarded a pay rise of 10%",
        "Le suben el sueldo al primer ministro de Singapur",
        "Singapore's Prime Minister announced a 64% pay rise for ministerial "
        "salaries, with his annual pay package rising to 3.6 million Singapore dollars.",
        "Aumento salarial para el primer ministro de Singapur",
    ]
    for text in cases:
        flagged, reason = is_low_consequence_foreign_trivia(text)
        assert flagged, f"expected flag for: {text}"
        assert reason == "foreign official compensation"


def test_does_not_flag_major_geopolitical_or_market_stories():
    cases = [
        "Fed sube tasas en 25 puntos básicos ante la inflación",
        "La Reserva Federal aumenta las tasas de interés",
        "Ataque a infraestructura energética en Ucrania",
        "Misiles rusos destruyen infraestructura crítica en Kiev",
        "El Banco Central Europeo mantiene las tasas",
        "Company announces salary raise at 6 PM after talks",
    ]
    for text in cases:
        flagged, reason = is_low_consequence_foreign_trivia(text)
        assert not flagged, f"false positive for: {text!r} ({reason})"


def test_does_not_flag_argentine_public_sector_wages():
    flagged, _ = is_low_consequence_foreign_trivia(
        "Milei anuncia un aumento de sueldo para ministros en Argentina"
    )
    assert not flagged


def test_cluster_signals_annotates_singapore_pm_salary_line():
    by_id = {
        1: {
            "title": "Singapore PM to get salary raise",
            "summary": "The prime minister will receive a pay rise after a review.",
            "source": "BBC",
            "url": "https://www.bbc.com/news/world-asia-123",
        }
    }
    sig = cluster_signals(
        [1],
        by_id,
        SignalConfig(),
        topic_summary="El primer ministro de Singapur recibe un aumento de sueldo",
    )
    assert sig["low_consequence"] is True
    assert sig["low_consequence_reason"] == "foreign official compensation"
    flags = format_selection_flags(sig)
    assert "Flags: low_consequence (foreign official compensation)" in flags


def test_cluster_signals_does_not_flag_fed_or_infrastructure():
    by_id = {
        1: {
            "title": "Fed sube tasas",
            "summary": "La Reserva Federal incrementó las tasas de interés.",
            "source": "Reuters",
            "url": "https://www.reuters.com/markets/fed",
        },
        2: {
            "title": "Ataque a infraestructura en Ucrania",
            "summary": "Misiles destruyeron plantas eléctricas.",
            "source": "AP",
            "url": "https://apnews.com/world-news/ukraine",
        },
    }
    fed = cluster_signals([1], by_id, SignalConfig(), topic_summary="Fed sube tasas")
    attack = cluster_signals(
        [2], by_id, SignalConfig(), topic_summary="Ataque a infraestructura en Ucrania"
    )
    assert fed["low_consequence"] is False
    assert attack["low_consequence"] is False
    assert format_selection_flags(fed) == ""
    assert format_selection_flags(attack) == ""


def _signal_cfg() -> SignalConfig:
    return SignalConfig()


def _is_adv(title: str, url: str = "https://www.theverge.com/tech/rover", summary: str = ""):
    return is_advertorial(
        {"title": title, "url": url, "summary": summary},
        _signal_cfg().sections,
        _signal_cfg().title_patterns,
    )


def test_advertorial_rover_discount_title():
    """Incident 2026-09-16: Rover pet-sitting discount landed under Tecnología."""
    cases = [
        "Get 20% off Rover pet sitting this week",
        "Rover coupon: 25% off dog walking",
        "Save $20 on Rover with this promo code",
        "20% de descuento en Rover para cuidar a tu perro",
        "Código promocional Rover: 15% off",
        "The Verge Deal: 20% off Rover pet sitting",
        "This $20 Rover coupon is the best deal we've seen",
        "Use code ROVER20 for 20% off pet sitting",
        "Rover Promo Codes and Referral Deals for 2026",
    ]
    for title in cases:
        ok, reason = _is_adv(title)
        assert ok, f"expected advertorial for: {title} ({reason})"


def test_advertorial_other_deal_and_coupon_titles():
    cases = [
        "Today's deals: 40% off Uber Eats",
        "Black Friday deals on wireless earbuds",
        "Wirecutter's favorite headphones under $100",
        "Guía de compras: los mejores auriculares",
        "Cupón PedidosYa: 30% de descuento",
        "Best deals this week include a Prime Day leftover",
        "Save 15% with this discount code",
        "Ofertas del día en delivery de comida",
    ]
    for title in cases:
        ok, reason = _is_adv(title)
        assert ok, f"expected advertorial for: {title} ({reason})"


def test_advertorial_deal_url_section_and_slug():
    section_hit, section_reason = _is_adv(
        "Rover now offers weekend pet sitting",
        url="https://www.theverge.com/good-deals/2026/9/16/rover",
    )
    assert section_hit, section_reason
    assert "section 'good-deals'" in section_reason

    slug_hit, slug_reason = _is_adv(
        "Rover now offers weekend pet sitting",
        url="https://www.theverge.com/tech/24312345/rover-20-off-pet-sitting",
    )
    assert slug_hit, slug_reason
    assert slug_reason == "url deal slug"

    host_hit, host_reason = _is_adv(
        "The 5 best dog beds",
        url="https://www.wirecutter.com/reviews/best-dog-beds/",
    )
    assert host_hit, host_reason
    assert "wirecutter.com" in host_reason


def test_advertorial_summary_snippet_catches_deal_dek():
    ok, reason = _is_adv(
        "Rover expands weekend coverage",
        url="https://www.theverge.com/tech/243/rover-weekend",
        summary="Get 20% off your first booking with this promo code.",
    )
    assert ok, reason
    assert "summary matches" in reason


def test_does_not_flag_substantive_consumer_brand_ma_or_funding():
    cases = [
        (
            "Uber to acquire Rover in $2.3 billion deal",
            "https://techcrunch.com/2026/09/16/uber-acquire-rover/",
        ),
        (
            "DoorDash raises $500 million in fresh funding",
            "https://techcrunch.com/2026/09/16/doordash-funding/",
        ),
        (
            "Nvidia strikes chip deal with OpenAI",
            "https://www.theverge.com/ai/243/nvidia-openai-chip-deal",
        ),
        (
            "Rover reports record bookings as pet-care market grows",
            "https://techcrunch.com/2026/09/16/rover-earnings/",
        ),
        (
            "La Fed sube la tasa de descuento en 25 puntos básicos",
            "https://www.reuters.com/markets/fed-discount-rate",
        ),
    ]
    for title, url in cases:
        ok, reason = _is_adv(title, url=url)
        assert not ok, f"false positive for: {title!r} ({reason})"


def test_cluster_signals_drops_rover_deal_keeps_uber_acquisition():
    by_id = {
        1: {
            "title": "Get 20% off Rover pet sitting this week",
            "summary": "Save on your next dog walk.",
            "source": "The Verge",
            "url": "https://www.theverge.com/good-deals/2026/9/16/rover-coupon",
        },
        2: {
            "title": "Uber to acquire Rover in $2.3 billion deal",
            "summary": "The ride-hailing giant is buying the pet-care marketplace.",
            "source": "TechCrunch",
            "url": "https://techcrunch.com/2026/09/16/uber-acquire-rover/",
        },
        3: {
            "title": "Get 15% off Uber Eats this weekend",
            "source": "The Verge",
            "url": "https://www.theverge.com/tech/243/uber-eats-weekend",
        },
    }
    deal = cluster_signals([1], by_id, SignalConfig(), topic_summary="20% off Rover")
    assert deal["advertorial"] is True
    ma = cluster_signals(
        [2], by_id, SignalConfig(), topic_summary="Uber compra Rover"
    )
    assert ma["advertorial"] is False
    # Mixed cluster: genuine story + stray promo is not dropped.
    mixed = cluster_signals([2, 3], by_id, SignalConfig(), topic_summary="Uber y Rover")
    assert mixed["advertorial"] is False


def test_selection_cluster_lines_drop_rover_deal_keep_ma():
    rover = NewsCluster(
        id="0001",
        topic_summary="Get 20% off Rover pet sitting this week",
        article_ids=[1],
    )
    uber = NewsCluster(
        id="0002",
        topic_summary="Uber to acquire Rover in $2.3 billion deal",
        article_ids=[2],
    )
    by_id = {
        1: {
            "title": "Get 20% off Rover pet sitting this week",
            "source": "The Verge",
            "url": "https://www.theverge.com/good-deals/243/rover-20-off",
        },
        2: {
            "title": "Uber to acquire Rover in $2.3 billion deal",
            "source": "TechCrunch",
            "url": "https://techcrunch.com/2026/09/16/uber-acquire-rover/",
        },
    }
    lines, dropped = iter_selection_cluster_lines([rover, uber], articles_by_id=by_id)
    assert dropped == 1
    assert len(lines) == 1
    assert "0002" in lines[0]
    assert "0001" not in "".join(lines)
    # Topic-only path (no article join) still drops deal wording.
    topic_only, topic_dropped = iter_selection_cluster_lines([rover])
    assert topic_dropped == 1
    assert topic_only == []


def test_advertorial_reason_from_text_rover_and_not_ma():
    pats = _signal_cfg().title_patterns
    hit = advertorial_reason_from_text(
        "Get 20% off Rover pet sitting this week", pats, label="title"
    )
    assert hit
    miss = advertorial_reason_from_text(
        "Uber to acquire Rover in $2.3 billion deal", pats, label="title"
    )
    assert miss == ""


def test_selection_cluster_line_flags_singapore_not_fed():
    singapore = NewsCluster(
        id="0001",
        topic_summary="El primer ministro de Singapur recibe un aumento de sueldo",
        article_ids=[1],
    )
    fed = NewsCluster(
        id="0002",
        topic_summary="Fed sube tasas ante la inflación",
        article_ids=[2],
    )
    attack = NewsCluster(
        id="0003",
        topic_summary="Ataque a infraestructura energética en Ucrania",
        article_ids=[3],
    )
    by_id = {
        1: {
            "title": "Singapore PM to get salary raise",
            "source": "BBC",
            "url": "https://www.bbc.com/news/world-asia-123",
        },
        2: {
            "title": "Fed sube tasas",
            "source": "Reuters",
            "url": "https://www.reuters.com/markets/fed",
        },
        3: {
            "title": "Ataque a infraestructura en Ucrania",
            "source": "AP",
            "url": "https://apnews.com/world-news/ukraine",
        },
    }
    lines, dropped = iter_selection_cluster_lines(
        [singapore, fed, attack], articles_by_id=by_id
    )
    assert dropped == 0
    assert "Flags: low_consequence (foreign official compensation)" in lines[0]
    assert "Flags:" not in lines[1]
    assert "Flags:" not in lines[2]
    # Topic-only path (no article join) still annotates.
    topic_only, _ = iter_selection_cluster_lines([singapore])
    assert "Flags: low_consequence (foreign official compensation)" in topic_only[0]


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

DEFAULT_LIMITS = SelectionLimits(
    max_per_category=4,
    min_per_category=2,
    global_max=24,
    max_overrides={"technology": 5, "ciberseguridad": 5, "science": 5},
    category_order=CATEGORY_ORDER,
)

# Per-category isolation: disable the global ceiling so cap/fill tests
# do not interact with the 24-story trim.
NO_GLOBAL_LIMITS = SelectionLimits(
    max_per_category=4,
    min_per_category=2,
    global_max=0,
    max_overrides={"technology": 5, "ciberseguridad": 5, "science": 5},
    category_order=CATEGORY_ORDER,
)


def _story(cluster_id: str, category: str) -> SelectedStory:
    return SelectedStory(cluster_id=cluster_id, category=category, reason="test")


def _cluster(cluster_id: str, article_id: int, topic: str = "tema") -> NewsCluster:
    return NewsCluster(id=cluster_id, topic_summary=topic, article_ids=[article_id])


def test_config_has_per_category_min_max_overrides_and_global_cap():
    with open(resolve_config_path(), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    project = config["project"]
    assert project["global_max_stories"] == 24
    assert "trim_first_categories" not in project
    assert project["max_stories_per_category"] == 4
    assert project["min_stories_per_category"] == 2
    assert project["max_stories_per_category_overrides"] == {
        "technology": 5,
        "ciberseguridad": 5,
        "science": 5,
    }
    limits = load_selection_limits(config)
    assert limits.max_per_category == 4
    assert limits.min_per_category == 2
    assert limits.global_max == 24
    assert limits.cap_for("argentina") == 4
    assert limits.cap_for("world_news") == 4
    assert limits.cap_for("technology") == 5
    assert limits.cap_for("ciberseguridad") == 5
    assert limits.cap_for("science") == 5
    assert limits.floor_for("technology") == 2
    assert limits.floor_for("argentina") == 2
    assert limits.prompt_ceiling() == 24
    assert limits.category_order == CATEGORY_ORDER
    # Most specific section wins when one event fits several.
    assert limits.cross_section_priority == DEFAULT_CROSS_SECTION_PRIORITY
    assert project["cross_section_priority"] == DEFAULT_CROSS_SECTION_PRIORITY
    assert limits.cross_section_similarity_threshold == 0.75
    priority = limits.cross_section_priority
    assert priority.index("ciberseguridad") < priority.index("world_news")
    assert priority.index("ciberseguridad") < priority.index("technology")
    assert priority.index("science") < priority.index("technology")
    assert priority.index("technology") < priority.index("world_news")
    assert priority.index("argentina") < priority.index("world_news")


def test_enforce_never_returns_more_than_category_cap():
    selected = []
    clusters = []
    articles = {}
    aid = 1
    for cat in ("argentina", "world_news", "technology", "science"):
        for i in range(15):
            cid = f"{cat[:3]}{i:02d}"
            selected.append(_story(cid, cat))
            clusters.append(_cluster(cid, aid, topic=cat))
            articles[aid] = {"category": cat, "source": "Test", "title": cat}
            aid += 1
    out = enforce_selection(selected, clusters, limits=NO_GLOBAL_LIMITS, articles_by_id=articles)
    counts = Counter(s.category for s in out)
    for cat, n in counts.items():
        assert n <= NO_GLOBAL_LIMITS.cap_for(cat), counts
    assert counts["argentina"] == 4
    assert counts["technology"] == 5
    assert set(s.cluster_id for s in out).issubset({c.id for c in clusters})


def test_enforce_caps_44_argentina_to_at_most_category_max():
    """Incident harvest 20260910-063016: model returned 44 argentina stories."""
    selected = [_story(f"{i:04d}", "argentina") for i in range(1, 45)]
    clusters = [_cluster(f"{i:04d}", i, topic="chimento local") for i in range(1, 45)]
    articles = {
        i: {"category": "argentina", "source": "TN", "title": "Gran Hermano"}
        for i in range(1, 45)
    }
    out = enforce_selection(selected, clusters, limits=DEFAULT_LIMITS, articles_by_id=articles)
    assert Counter(s.category for s in out)["argentina"] <= 4
    assert all(s.category == "argentina" for s in out)
    # Highest-ranked (first) stories are the ones kept.
    assert [s.cluster_id for s in out] == [f"{i:04d}" for i in range(1, 5)]


def test_enforce_relabels_mislabeled_tech_then_caps_argentina():
    """A tech cluster tagged argentina must not consume the argentina cap."""
    selected = [
        _story("0100", "argentina"),
        *[_story(f"{i:04d}", "argentina") for i in range(1, 12)],
    ]
    clusters = [
        _cluster("0100", 100, topic="Nvidia anuncia GPU"),
        *[_cluster(f"{i:04d}", i, topic="macro") for i in range(1, 12)],
    ]
    articles = {
        100: {"category": "technology", "source": "The Verge", "title": "Nvidia GPU"},
        **{i: {"category": "argentina", "source": "TN", "title": "dólar"} for i in range(1, 12)},
    }
    out = enforce_selection(selected, clusters, limits=DEFAULT_LIMITS, articles_by_id=articles)
    counts = Counter(s.category for s in out)
    assert counts["technology"] == 1
    assert counts["argentina"] == 4
    assert next(s for s in out if s.cluster_id == "0100").category == "technology"


def test_enforce_keeps_later_categories_when_under_global_max():
    """Each category at its cap still survives if the total is under 24."""
    selected = []
    clusters = []
    articles = {}
    aid = 1
    cats = ("argentina", "world_news", "technology", "science", "business")
    for cat in cats:
        for i in range(10):
            cid = f"{cat[:2]}{i:02d}"
            selected.append(_story(cid, cat))
            clusters.append(_cluster(cid, aid, topic=cat))
            articles[aid] = {"category": cat, "source": "Test", "title": cat}
            aid += 1
    out = enforce_selection(selected, clusters, limits=DEFAULT_LIMITS, articles_by_id=articles)
    counts = Counter(s.category for s in out)
    # 4+4+5+5+4 = 22, under the global ceiling — no category is dropped.
    assert len(out) == 22
    assert counts["argentina"] == 4
    assert counts["world_news"] == 4
    assert counts["technology"] == 5
    assert counts["science"] == 5
    assert counts["business"] == 4


def test_enforce_global_max_trims_surplus_from_later_categories_first():
    """8 categories at cap = 35; trim to 24 without going below any floor."""
    selected = []
    clusters = []
    articles = {}
    aid = 1
    for cat in CATEGORY_ORDER:
        for i in range(8):
            cid = f"{cat[:3]}{i:02d}"
            selected.append(_story(cid, cat))
            clusters.append(_cluster(cid, aid, topic=cat))
            articles[aid] = {"category": cat, "source": "Test", "title": cat}
            aid += 1
    out = enforce_selection(selected, clusters, limits=DEFAULT_LIMITS, articles_by_id=articles)
    counts = Counter(s.category for s in out)
    assert len(out) == 24
    for cat in CATEGORY_ORDER:
        assert counts[cat] >= 2, (cat, counts)
        assert counts[cat] <= DEFAULT_LIMITS.cap_for(cat), (cat, counts)
    # Surplus comes off the end of category_order first (actividades, business…).
    assert counts["actividades"] == 2
    assert counts["business"] == 2
    assert counts["science"] == 2
    assert counts["ciberseguridad"] == 2
    assert counts["technology"] == 4
    # Earlier categories keep more of their surplus.
    assert counts["argentina"] == 4
    assert counts["world_news"] == 4
    assert counts["investigacion"] == 4


def test_enforce_global_max_does_not_drop_below_min_while_surplus_exists():
    """A later category at its floor is not cut while an earlier one has extras."""
    selected = []
    clusters = []
    articles = {}
    aid = 1
    # argentina at cap (4), later cats already at the floor (2). Total 18.
    # Add extra argentina leftovers? Already at cap. Need more surplus in
    # argentina's "peer" — world_news at 4 and technology at 5 → 4+4+2*5 + 2*4 = wait.
    # Simpler: argentina 4, world 4, everything else 2 = 4+4+2*6 = 20.
    # Then add 8 more investigacion (capped at 4) so total after cap = 22.
    # Bump technology to 5 → 23. Add science to 5 → 25, then trim 1.
    # After cap: ar=4, wo=4, inv=4, te=5, ci=2, sc=5, bu=2, ac=2 = 28.
    # Wait, let's just build explicitly.
    recipe = {
        "argentina": 4,
        "world_news": 4,
        "investigacion": 4,
        "technology": 5,
        "ciberseguridad": 2,
        "science": 5,
        "business": 2,
        "actividades": 2,
    }
    for cat, n in recipe.items():
        for i in range(n):
            cid = f"{cat[:3]}{i:02d}"
            selected.append(_story(cid, cat))
            clusters.append(_cluster(cid, aid, topic=cat))
            articles[aid] = {"category": cat, "source": "Test", "title": cat}
            aid += 1
    # 4+4+4+5+2+5+2+2 = 28 → trim 4 surplus from the back.
    out = enforce_selection(selected, clusters, limits=DEFAULT_LIMITS, articles_by_id=articles)
    counts = Counter(s.category for s in out)
    assert len(out) == 24
    assert counts["ciberseguridad"] == 2
    assert counts["business"] == 2
    assert counts["actividades"] == 2
    # science (later, surplus 3) is trimmed before argentina's surplus.
    assert counts["science"] < 5
    assert counts["argentina"] == 4


def test_enforce_fills_mins_when_worthy_leftovers_exist():
    selected = [_story(f"{i:04d}", "argentina") for i in range(1, 4)]
    clusters = [_cluster(f"{i:04d}", i, topic="macro") for i in range(1, 4)]
    articles = {i: {"category": "argentina", "source": "TN", "title": "dólar"} for i in range(1, 4)}
    leftovers = {
        "world_news": (10, "Tregua en Kiev"),
        "investigacion": (20, "ICIJ leak"),
        "technology": (30, "Nvidia GPU"),
        "ciberseguridad": (40, "CVE-2026-1 ransomware"),
        "science": (50, "NASA hallazgo"),
        "business": (60, "Fed sube tasas"),
        "actividades": (70, "Recital en Niceto"),
    }
    for cat, (base, topic) in leftovers.items():
        for offset in range(3):
            aid = base + offset
            cid = f"{aid:04d}"
            clusters.append(_cluster(cid, aid, topic=f"{topic} {offset}"))
            articles[aid] = {"category": cat, "source": "Outlet", "title": topic}
    out = enforce_selection(selected, clusters, limits=DEFAULT_LIMITS, articles_by_id=articles)
    counts = Counter(s.category for s in out)
    for cat in CATEGORY_ORDER:
        assert counts[cat] >= 2, (cat, counts)
        assert counts[cat] <= DEFAULT_LIMITS.cap_for(cat)
    assert set(s.cluster_id for s in out).issubset({c.id for c in clusters})


def test_enforce_min_does_not_invent_or_pad_with_junk():
    selected = [_story("0001", "argentina")]
    clusters = [
        _cluster("0001", 1, topic="macro"),
        _cluster("0200", 200, topic="CVE ransomware"),
        NewsCluster(
            id="0201",
            topic_summary="publinota antivirus",
            article_ids=[201],
        ),
        _cluster("0202", 202, topic="Singapore PM salary raise"),
    ]
    articles = {
        1: {"category": "argentina", "source": "TN", "title": "dólar", "url": "https://tn.com.ar/n"},
        200: {
            "category": "ciberseguridad",
            "source": "Krebs",
            "title": "CVE ransomware",
            "url": "https://krebsonsecurity.com/cve",
        },
        201: {
            "category": "ciberseguridad",
            "source": "Brand",
            "title": "publinota antivirus",
            "url": "https://example.com/branded-content/av",
        },
        202: {
            "category": "ciberseguridad",
            "source": "BBC",
            "title": "Singapore PM to get salary raise",
            "url": "https://www.bbc.com/news/world-asia-123",
            "summary": "The prime minister will receive a pay rise after a review.",
        },
    }
    out = enforce_selection(selected, clusters, limits=DEFAULT_LIMITS, articles_by_id=articles)
    cyber_ids = [s.cluster_id for s in out if s.category == "ciberseguridad"]
    assert cyber_ids == ["0200"]
    assert "0201" not in {s.cluster_id for s in out}
    assert "0202" not in {s.cluster_id for s in out}
    # argentina has only 1 worthy selected cluster and no leftovers — do not invent.
    assert Counter(s.category for s in out)["argentina"] == 1


def test_infer_cluster_category_uses_harvest_majority():
    cluster = _cluster("0001", 1)
    cluster.article_ids = [1, 2, 3]
    articles = {
        1: {"category": "technology"},
        2: {"category": "technology"},
        3: {"category": "argentina"},
    }
    assert infer_cluster_category(cluster, articles) == "technology"
    assert infer_cluster_category(cluster, {}) is None


def test_enforce_min_does_not_fill_with_rover_deal():
    """A leftover Rover-discount cluster must not pad technology."""
    selected = [_story("0001", "argentina")]
    clusters = [
        _cluster("0001", 1, topic="macro"),
        _cluster("0300", 300, topic="Get 20% off Rover pet sitting this week"),
        _cluster("0301", 301, topic="Nvidia anuncia GPU"),
    ]
    articles = {
        1: {"category": "argentina", "source": "TN", "title": "dólar", "url": "https://tn.com.ar/n"},
        300: {
            "category": "technology",
            "source": "The Verge",
            "title": "Get 20% off Rover pet sitting this week",
            "url": "https://www.theverge.com/good-deals/rover-20-off",
        },
        301: {
            "category": "technology",
            "source": "The Verge",
            "title": "Nvidia anuncia GPU",
            "url": "https://www.theverge.com/ai/nvidia-gpu",
        },
    }
    out = enforce_selection(selected, clusters, limits=DEFAULT_LIMITS, articles_by_id=articles)
    tech_ids = [s.cluster_id for s in out if s.category == "technology"]
    assert tech_ids == ["0301"]
    assert "0300" not in {s.cluster_id for s in out}


def test_wired_rover_promo_codes_title_and_url_are_advertorial():
    """Harvest 20260916-063006: Wired commerce post, not tech news."""
    title = "Rover Promo Codes and Referral Deals for 2026"
    url = "https://www.wired.com/story/rover-promo-code/"
    title_hit, title_reason = _is_adv(
        title, url="https://www.wired.com/story/rover-weekend-coverage"
    )
    assert title_hit, title_reason
    url_hit, url_reason = _is_adv(
        "Rover weekend coverage",
        url=url,
    )
    assert url_hit, url_reason
    assert url_reason == "url deal slug"


def test_enforce_min_does_not_fill_wired_rover_promo_harvest_0049():
    """Harvest 20260916-063006 cluster 0049 was min-filled into technology.

    The LLM never ranked it. ``selections.json`` item 12 had
    ``reason: Category min fill (technology): leftover harvest-feed cluster.``
    Article 50 is the Wired Rover promo; article 76 is a weaker sibling
    (Visible) so ALL-articles advertorial is false — fill must still reject.
    """
    topic = "Promo codes and referral deals for Rover and Visible in 2026"
    rover = {
        "category": "technology",
        "source": "Wired",
        "title": "Rover Promo Codes and Referral Deals for 2026",
        "url": "https://www.wired.com/story/rover-promo-code/",
    }
    visible = {
        "category": "technology",
        "source": "Wired",
        "title": "Visible's latest unlimited plan for 2026",
        "url": "https://www.wired.com/story/visible-unlimited-plan/",
    }
    by_id = {50: rover, 76: visible}
    cluster = NewsCluster(id="0049", topic_summary=topic, article_ids=[50, 76])

    sig = cluster_signals([50, 76], by_id, SignalConfig(), topic_summary=topic)
    assert sig["advertorial"] is False
    assert sig["any_advertorial"] is True
    ok, _score = cluster_is_worthy_fill(cluster, by_id)
    assert ok is False

    selected = [_story("0001", "argentina")]
    clusters = [
        _cluster("0001", 1, topic="macro"),
        cluster,
        _cluster("0050", 80, topic="Nvidia anuncia GPU"),
    ]
    articles = {
        1: {
            "category": "argentina",
            "source": "TN",
            "title": "dólar",
            "url": "https://tn.com.ar/n",
        },
        50: rover,
        76: visible,
        80: {
            "category": "technology",
            "source": "The Verge",
            "title": "Nvidia anuncia GPU",
            "url": "https://www.theverge.com/ai/nvidia-gpu",
        },
    }
    out = enforce_selection(selected, clusters, limits=DEFAULT_LIMITS, articles_by_id=articles)
    tech = [s for s in out if s.category == "technology"]
    assert [s.cluster_id for s in tech] == ["0050"]
    assert all(
        "Category min fill (technology): leftover harvest-feed cluster." not in s.reason
        or s.cluster_id != "0049"
        for s in out
    )
    assert "0049" not in {s.cluster_id for s in out}


def _unit(*coords: float) -> np.ndarray:
    vec = np.asarray(coords, dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-10)


def _article(category: str, source: str, title: str, url: str) -> dict:
    return {"category": category, "source": source, "title": title, "url": url}


def test_embeddings_by_cluster_id_skips_model_when_empty():
    assert embeddings_by_cluster_id([]) == {}


def test_selection_prompt_keeps_one_event_in_the_specific_section():
    assert "one section only" in SELECTION_USER_PROMPT
    assert "most specific section" in SELECTION_USER_PROMPT
    assert "ciberseguridad, not world_news" in SELECTION_USER_PROMPT
    assert "paper belongs in science" in SELECTION_USER_PROMPT


def test_same_event_is_not_narrated_in_world_and_cyber():
    """Regression: an OpenAI model attacking an Australian site landed in Mundo and Ciberseguridad.

    Clustering is per category, so the two feeds become two cluster ids.
    Selection must keep the cyber beat and refill Mundo with a different event.
    """
    incident = _unit(1, 0, 0)
    france = _unit(0, 1, 0)
    nato = _unit(0, 0, 1)
    selected = [
        _story("W", "world_news"),
        _story("C", "ciberseguridad"),
    ]
    clusters = [
        _cluster("W", 1, topic="OpenAI model compromised an Australian website"),
        _cluster("C", 2, topic="An OpenAI model attacked an Australian organisation"),
        _cluster("W2", 3, topic="France votes in a snap legislative election"),
        _cluster("W3", 4, topic="NATO summit sets new spending target"),
    ]
    articles = {
        1: _article("world_news", "BBC", "OpenAI model hit Australian site", "https://www.bbc.com/news/openai-au"),
        2: _article("ciberseguridad", "Krebs", "OpenAI model breached Australian org", "https://krebsonsecurity.com/openai-au"),
        3: _article("world_news", "AP", "French election", "https://apnews.com/france-election"),
        4: _article("world_news", "Reuters", "NATO summit", "https://www.reuters.com/nato-summit"),
    }
    embeddings = {"W": incident, "C": incident.copy(), "W2": france, "W3": nato}
    out = enforce_selection(
        selected,
        clusters,
        limits=DEFAULT_LIMITS,
        articles_by_id=articles,
        embeddings=embeddings,
    )
    ids = [s.cluster_id for s in out]
    assert ids.count("C") == 1
    assert "W" not in ids
    cyber = next(s for s in out if s.cluster_id == "C")
    assert cyber.category == "ciberseguridad"
    world = [s.cluster_id for s in out if s.category == "world_news"]
    assert world == ["W2", "W3"]
    # The incident is not told twice under any heading.
    assert sum(1 for s in out if s.cluster_id in {"W", "C"}) == 1


def test_cross_section_leaves_section_short_instead_of_repeating():
    """No second Mundo story exists — stay short rather than repeat the incident."""
    incident = _unit(1, 0, 0)
    selected = [_story("W", "world_news"), _story("C", "ciberseguridad")]
    clusters = [
        _cluster("W", 1, topic="OpenAI model compromised an Australian website"),
        _cluster("C", 2, topic="An OpenAI model attacked an Australian organisation"),
    ]
    articles = {
        1: _article("world_news", "BBC", "OpenAI model hit Australian site", "https://www.bbc.com/news/openai-au"),
        2: _article("ciberseguridad", "Krebs", "OpenAI model breached Australian org", "https://krebsonsecurity.com/openai-au"),
    }
    out = enforce_selection(
        selected,
        clusters,
        limits=DEFAULT_LIMITS,
        articles_by_id=articles,
        embeddings={"W": incident, "C": incident.copy()},
    )
    assert [s.cluster_id for s in out] == ["C"]
    assert Counter(s.category for s in out)["world_news"] == 0


def test_cross_section_moves_general_pick_into_the_specific_section():
    """Editor returned only the Mundo copy; the cyber cluster of the same event should take it."""
    incident = _unit(1, 0, 0)
    france = _unit(0, 1, 0)
    nato = _unit(0, 0, 1)
    selected = [_story("W", "world_news")]
    clusters = [
        _cluster("W", 1, topic="OpenAI model compromised an Australian website"),
        _cluster("C", 2, topic="An OpenAI model attacked an Australian organisation"),
        _cluster("W2", 3, topic="France votes in a snap legislative election"),
        _cluster("W3", 4, topic="NATO summit sets new spending target"),
    ]
    articles = {
        1: _article("world_news", "BBC", "OpenAI model hit Australian site", "https://www.bbc.com/news/openai-au"),
        2: _article("ciberseguridad", "Krebs", "OpenAI model breached Australian org", "https://krebsonsecurity.com/openai-au"),
        3: _article("world_news", "AP", "French election", "https://apnews.com/france-election"),
        4: _article("world_news", "Reuters", "NATO summit", "https://www.reuters.com/nato-summit"),
    }
    out = enforce_selection(
        selected,
        clusters,
        limits=DEFAULT_LIMITS,
        articles_by_id=articles,
        embeddings={"W": incident, "C": incident.copy(), "W2": france, "W3": nato},
    )
    assert [s.cluster_id for s in out if s.category == "ciberseguridad"] == ["C"]
    assert "W" not in {s.cluster_id for s in out}
    assert [s.cluster_id for s in out if s.category == "world_news"] == ["W2", "W3"]


def test_cross_section_prefers_science_over_technology_for_same_paper():
    paper = _unit(1, 0, 0)
    selected = [_story("T", "technology"), _story("S", "science")]
    clusters = [
        _cluster("T", 1, topic="A new model architecture cuts training cost"),
        _cluster("S", 2, topic="Paper reports a new model architecture with lower training cost"),
    ]
    articles = {
        1: _article("technology", "The Verge", "New model architecture", "https://www.theverge.com/ai/model"),
        2: _article("science", "Nature", "New model architecture", "https://www.nature.com/articles/model"),
    }
    out = enforce_selection(
        selected,
        clusters,
        limits=DEFAULT_LIMITS,
        articles_by_id=articles,
        embeddings={"T": paper, "S": paper.copy()},
    )
    assert [s.cluster_id for s in out] == ["S"]
    assert out[0].category == "science"


def test_cross_section_keeps_events_below_similarity_threshold():
    selected = [_story("W", "world_news"), _story("C", "ciberseguridad")]
    clusters = [
        _cluster("W", 1, topic="Ceasefire talks resume in Cairo"),
        _cluster("C", 2, topic="Critical VPN vulnerability under active exploit"),
    ]
    articles = {
        1: _article("world_news", "BBC", "Cairo talks", "https://www.bbc.com/news/cairo"),
        2: _article("ciberseguridad", "Krebs", "VPN flaw", "https://krebsonsecurity.com/vpn"),
    }
    # Cosine 0.6 is under the 0.75 history threshold: related beats, different events.
    embeddings = {"W": _unit(1, 0, 0), "C": _unit(0.6, 0.8, 0)}
    out = enforce_selection(
        selected,
        clusters,
        limits=DEFAULT_LIMITS,
        articles_by_id=articles,
        embeddings=embeddings,
    )
    assert {s.cluster_id for s in out} == {"W", "C"}


def test_cross_section_does_not_pad_a_section_with_a_near_duplicate():
    incident = _unit(1, 0, 0)
    selected = [_story("W1", "world_news"), _story("W2", "world_news")]
    clusters = [
        _cluster("W1", 1, topic="OpenAI model compromised an Australian website"),
        _cluster("W2", 2, topic="Australian site breached by an OpenAI model"),
    ]
    articles = {
        1: _article("world_news", "BBC", "OpenAI model hit Australian site", "https://www.bbc.com/news/openai-au"),
        2: _article("world_news", "Guardian", "OpenAI model hit Australian site", "https://www.theguardian.com/openai-au"),
    }
    out = enforce_selection(
        selected,
        clusters,
        limits=DEFAULT_LIMITS,
        articles_by_id=articles,
        embeddings={"W1": incident, "W2": incident.copy()},
    )
    assert [s.cluster_id for s in out] == ["W1"]


def test_cross_section_does_not_move_story_onto_an_unworthy_cluster():
    incident = _unit(1, 0, 0)
    selected = [_story("W", "world_news")]
    clusters = [
        _cluster("W", 1, topic="OpenAI model compromised an Australian website"),
        _cluster("C", 2, topic="Sponsored: OpenAI model story, buy our scanner"),
    ]
    articles = {
        1: _article("world_news", "BBC", "OpenAI model hit Australian site", "https://www.bbc.com/news/openai-au"),
        2: _article(
            "ciberseguridad",
            "Brand",
            "Sponsored scanner",
            "https://example.com/branded-content/scanner",
        ),
    }
    out = enforce_selection(
        selected,
        clusters,
        limits=DEFAULT_LIMITS,
        articles_by_id=articles,
        embeddings={"W": incident, "C": incident.copy()},
    )
    assert [s.cluster_id for s in out] == ["W"]
    assert out[0].category == "world_news"


def test_select_top_stories_applies_cross_section_embeddings(monkeypatch):
    """The selector must pass topic embeddings into enforcement, not only the quota rules."""
    from src.core.llm_cluster_maker import LLMClusterMaker

    incident = _unit(1, 0, 0)
    france = _unit(0, 1, 0)

    def fake_embed(clusters, model_name=None):
        assert model_name == "test-model"
        assert {c.id for c in clusters} == {"W", "C", "W2"}
        return {"W": incident, "C": incident.copy(), "W2": france}

    monkeypatch.setattr("src.core.selection_limits.embeddings_by_cluster_id", fake_embed)

    class _Pick:
        selected_stories = [
            _story("W", "world_news"),
            _story("C", "ciberseguridad"),
        ]

    maker = LLMClusterMaker.__new__(LLMClusterMaker)
    maker._pool = MagicMock()
    maker._pool.invoke.return_value = _Pick()
    maker._embedding_model_name = "test-model"
    clusters = [
        _cluster("W", 1, topic="OpenAI model compromised an Australian website"),
        _cluster("C", 2, topic="An OpenAI model attacked an Australian organisation"),
        _cluster("W2", 3, topic="France votes in a snap legislative election"),
    ]
    articles = {
        1: _article("world_news", "BBC", "OpenAI model hit Australian site", "https://www.bbc.com/news/openai-au"),
        2: _article("ciberseguridad", "Krebs", "OpenAI model breached Australian org", "https://krebsonsecurity.com/openai-au"),
        3: _article("world_news", "AP", "French election", "https://apnews.com/france-election"),
    }
    out = maker.select_top_stories(
        clusters,
        interests_map={"world_news": "mundo", "ciberseguridad": "ciber"},
        articles_by_id=articles,
        limits=DEFAULT_LIMITS,
    )
    assert [s.cluster_id for s in out if s.category == "ciberseguridad"] == ["C"]
    assert "W" not in {s.cluster_id for s in out}
    assert "W2" in {s.cluster_id for s in out if s.category == "world_news"}
