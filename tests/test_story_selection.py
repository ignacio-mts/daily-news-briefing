"""Unit tests for selection interests, prompts, and low-consequence signals."""

from collections import Counter

import yaml

from src.core.llm_cluster_maker import (
    SELECTION_SYSTEM_PROMPT,
    SELECTION_USER_PROMPT,
    NewsCluster,
    SelectedStory,
    iter_selection_cluster_lines,
)
from src.core.selection_limits import (
    SelectionLimits,
    enforce_selection,
    infer_cluster_category,
    load_selection_limits,
)
from src.core.story_signals import (
    SignalConfig,
    cluster_signals,
    format_selection_flags,
    is_low_consequence_foreign_trivia,
)


def _interests() -> dict:
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    return {
        key: cat["interests"]
        for key, cat in config["categories"].items()
        if "interests" in cat
    }


def test_world_news_interests_reject_foreign_domestic_trivia():
    world = _interests()["world_news"]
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
    argentina = _interests()["argentina"]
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
    world = _interests()["world_news"]
    assert "mismas reglas DURAS" in world
    assert "fútbol de liga" in world
    assert "Champions" in world
    assert "Messi" in world
    assert "CR7" in world
    assert "transferencias" in world
    assert "Mundiales" in world


def test_argentina_and_business_interests_reinforce_foreign_trivia_reject():
    interests = _interests()
    assert "trivia doméstica extranjera" in interests["argentina"]
    business = interests["business"]
    assert "paquetes salariales" in business
    assert "primeros ministros extranjeros" in business
    assert "mueva mercados, FX" in business
    assert "no es una historia de negocios" in business


def test_business_interests_reject_singapore_pm_pay_package():
    """Harvest 20260909-063020 cluster 0620 was assigned business as 'economics'."""
    business = _interests()["business"]
    assert "paquetes salariales" in business
    assert "ministros o primeros ministros extranjeros" in business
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
    with open("config.yaml") as f:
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
