"""S2 / S3 / S5 from docs/IMPROVEMENT_REVIEW.md: noise URL sections, strict
min-fill bar, and deal / affiliate / press-wire / sponsored / service signals.

Probe 5 (Anexo A) listed 16 realistic junk classes of which 15 reached the
selector unflagged. These tests pin the deterministic coverage of that probe
and a set of positive controls that must never be hard-dropped.
"""

from src.core.config_file import resolve_config_path
import logging
from collections import Counter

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
    SelectionLimits,
    cluster_is_worthy_fill,
    enforce_selection,
    fill_verdict,
)
from src.core.story_signals import (
    DEFAULT_NOISE_SECTIONS,
    HARD_DROP_CLASSES,
    REJECT_AFFILIATE_REVIEW,
    REJECT_CLASSES,
    REJECT_DEAL,
    REJECT_GOSSIP,
    REJECT_OPINION,
    REJECT_PRESS_RELEASE,
    REJECT_SERVICE,
    REJECT_SPONSORED,
    REJECT_SPORTS_ROUTINE,
    SignalConfig,
    classify_article,
    classify_commercial,
    classify_noise_section,
    cluster_signals,
    format_selection_flags,
    is_advertorial,
    is_exceptional_sport,
    is_press_wire,
    url_path_segments,
    url_section,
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


def _art(
    title: str,
    url: str = "",
    *,
    category: str = "technology",
    source: str = "Outlet",
    summary: str = "",
    content: str = "",
    author: str = "",
) -> dict:
    return {
        "title": title,
        "url": url,
        "category": category,
        "source": source,
        "summary": summary,
        "content_full": content,
        "author": author,
    }


def _single(article: dict, topic: str = "") -> dict:
    return cluster_signals([1], {1: article}, CFG, topic_summary=topic or article["title"])


def _story(cluster_id: str, category: str) -> SelectedStory:
    return SelectedStory(cluster_id=cluster_id, category=category, reason="test")


# ---------------------------------------------------------------------------
# Taxonomy / config
# ---------------------------------------------------------------------------


def test_reject_taxonomy_is_single_source_of_truth():
    assert set(DEFAULT_NOISE_SECTIONS) <= set(REJECT_CLASSES)
    assert HARD_DROP_CLASSES <= set(REJECT_CLASSES)
    for cls in (REJECT_DEAL, REJECT_AFFILIATE_REVIEW, REJECT_PRESS_RELEASE, REJECT_SPONSORED,
                REJECT_SPORTS_ROUTINE, REJECT_GOSSIP, REJECT_SERVICE, REJECT_OPINION):
        assert cls in HARD_DROP_CLASSES
    assert "foreign_trivia" in REJECT_CLASSES and "foreign_trivia" not in HARD_DROP_CLASSES


def test_config_yaml_selection_block_loads_with_defaults_and_extras():
    with open(resolve_config_path(), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    sel = config["selection"]
    cfg = SignalConfig(sel)
    # Defaults survive an empty `_extra`.
    assert "deportes" in cfg.noise_sections[REJECT_SPORTS_ROUTINE]
    assert "teleshow" in cfg.noise_sections[REJECT_GOSSIP]
    assert "commentisfree" in cfg.noise_sections[REJECT_OPINION]
    assert "horoscopo" in cfg.noise_sections[REJECT_SERVICE]
    assert cfg.noise_host_sections["cnbc.com"]["select"] == REJECT_AFFILIATE_REVIEW
    assert cfg.is_exempt(REJECT_GOSSIP, "actividades")
    assert cfg.is_exempt(REJECT_SERVICE, "science")
    assert not cfg.is_exempt(REJECT_SPORTS_ROUTINE, "actividades")
    assert "actividades" in cfg.deal_price_exempt_categories
    # Legacy keys are untouched.
    assert "good-deals" in cfg.sections
    assert cfg.title_patterns


def test_signal_config_extra_and_replace_semantics():
    cfg = SignalConfig(
        {
            "noise_sections_extra": {"sports_routine": ["ole"], "gossip": ["pronto"]},
            "exceptional_sports_patterns_extra": [r"\bsuper\s+bowl\b"],
            "noise_exempt_categories": {"gossip": ["world_news"]},
            "deal_price_patterns": [r"\bonly\s+today\b"],
        }
    )
    assert "ole" in cfg.noise_sections[REJECT_SPORTS_ROUTINE]
    assert "deportes" in cfg.noise_sections[REJECT_SPORTS_ROUTINE]
    assert cfg.noise_section_class["pronto"] == REJECT_GOSSIP
    assert is_exceptional_sport("Chiefs win the Super Bowl", cfg=cfg)
    assert cfg.is_exempt(REJECT_GOSSIP, "world_news")
    assert not cfg.is_exempt(REJECT_GOSSIP, "actividades")
    # Replacement drops the defaults for that key only.
    assert [p.pattern for p in cfg.deal_price_patterns] == [r"\bonly\s+today\b"]
    assert len(cfg.service_title_patterns) > 5


# ---------------------------------------------------------------------------
# S2 — noise URL sections
# ---------------------------------------------------------------------------


def test_url_path_segments_returns_every_meaningful_segment():
    assert url_path_segments("https://www.perfil.com/noticias/deportes/boca.phtml") == [
        "noticias",
        "deportes",
        "boca.phtml",
    ]
    assert url_path_segments("https://www.infobae.com/teleshow/2026/09/16/nota/") == ["teleshow", "nota"]
    assert url_section("https://www.perfil.com/noticias/deportes/boca.phtml") == "noticias"
    assert url_path_segments("") == []
    assert url_path_segments(None) == []


@pytest.mark.parametrize(
    "url,expected_class,expected_segment",
    [
        ("https://www.infobae.com/deportes/2026/09/16/river-boca/", REJECT_SPORTS_ROUTINE, "deportes"),
        ("https://www.perfil.com/noticias/deportes/boca-racing.phtml", REJECT_SPORTS_ROUTINE, "deportes"),
        ("https://www.theguardian.com/football/2026/sep/16/arsenal-chelsea", REJECT_SPORTS_ROUTINE, "football"),
        ("https://www.aljazeera.com/sports/2026/9/16/real-madrid-getafe", REJECT_SPORTS_ROUTINE, "sports"),
        ("https://www.bbc.com/sport/football/articles/c123", REJECT_SPORTS_ROUTINE, "sport"),
        ("https://www.lanacion.com.ar/deportes/futbol/nota-nid16092026/", REJECT_SPORTS_ROUTINE, "deportes"),
        ("https://www.infobae.com/teleshow/2026/09/16/wanda-nara/", REJECT_GOSSIP, "teleshow"),
        ("https://tn.com.ar/show/famosos/2026/09/16/gran-hermano/", REJECT_GOSSIP, "show"),
        ("https://www.clarin.com/espectaculos/nota_0_abc.html", REJECT_GOSSIP, "espectaculos"),
        ("https://www.clarin.com/fama/nota_0_abc.html", REJECT_GOSSIP, "fama"),
        ("https://www.clarin.com/horoscopo/horoscopo-hoy_0_abc.html", REJECT_SERVICE, "horoscopo"),
        ("https://www.clarin.com/recetas/milanesas_0_abc.html", REJECT_SERVICE, "recetas"),
        ("https://www.lanacion.com.ar/lifestyle/nota-nid123/", REJECT_SERVICE, "lifestyle"),
        ("https://tn.com.ar/clima/2026/09/16/pronostico/", REJECT_SERVICE, "clima"),
        ("https://www.theguardian.com/commentisfree/2026/sep/16/sudan-west", REJECT_OPINION, "commentisfree"),
        ("https://www.infobae.com/opinion/2026/09/16/columna/", REJECT_OPINION, "opinion"),
        ("https://www.aljazeera.com/opinions/2026/9/16/column", REJECT_OPINION, "opinions"),
        ("https://www.ambito.com/opiniones/columna-n5000.html", REJECT_OPINION, "opiniones"),
        ("https://www.theverge.com/reviews/24/sony-xm6-review", REJECT_AFFILIATE_REVIEW, "reviews"),
        ("https://www.wired.com/review/sony-xm6/", REJECT_AFFILIATE_REVIEW, "review"),
        ("https://www.cnbc.com/select/best-travel-credit-cards/", REJECT_AFFILIATE_REVIEW, "select"),
        ("https://www.wired.com/gallery/best-gifts-for-hikers/", REJECT_AFFILIATE_REVIEW, "gallery"),
        ("https://www.techradar.com/best/laptops", REJECT_AFFILIATE_REVIEW, "best"),
    ],
)
def test_noise_sections_are_classified_on_any_segment(url, expected_class, expected_segment):
    cls, reason, whitelisted = classify_noise_section(
        _art("Título neutro sin señales", url, category="world_news"), CFG
    )
    assert cls == expected_class, (url, cls, reason)
    assert f"section '{expected_segment}'" in reason
    assert whitelisted is False


@pytest.mark.parametrize(
    "url",
    [
        "https://www.infobae.com/politica/2026/09/16/milei-congreso/",
        "https://www.infobae.com/economia/2026/09/16/dolar/",
        "https://www.lanacion.com.ar/economia/nota-nid16092026/",
        "https://tn.com.ar/sociedad/2026/09/16/nota/",
        "https://www.theguardian.com/world/2026/sep/16/ukraine",
        "https://www.bbc.com/news/world-asia-123",
        "https://apnews.com/article/ukraine-energy-abc",
        "https://www.theverge.com/tech/24/nvidia-gpu",
        "https://www.theverge.com/ai-artificial-intelligence/24/openai",
        "https://techcrunch.com/2026/09/16/uber-acquire-rover/",
        "https://arstechnica.com/security/2026/09/cve/",
        "https://www.wired.com/story/openai-microsoft-deal-talks/",
        "https://www.schneier.com/blog/archives/2026/09/nota.html",
        "https://www.nature.com/articles/d41586-026-00001",
        "https://www.cisa.gov/news-events/cybersecurity-advisories/aa26-260a",
        "https://www.bleepingcomputer.com/news/security/ransomware/",
        "https://www.cnbc.com/2026/09/16/fed-decision.html",
        "https://www.cnbc.com/2026/09/16/select-committee-hearing.html",
        "https://www.chequeado.com/el-explicador/nota/",
        "https://www.dw.com/en/opinion-polls-show-shift/a-12345",
        "https://www.france24.com/en/tv-shows/the-debate/20260916-title",
    ],
)
def test_legitimate_sections_are_not_noise(url):
    cls, reason, _ = classify_noise_section(_art("Título neutro", url, category="world_news"), CFG)
    assert cls is None, (url, cls, reason)


def test_select_is_noise_only_on_cnbc_host():
    cnbc = _art("Best cards", "https://www.cnbc.com/select/best-cards/", category="business")
    other = _art("Select committee", "https://www.theguardian.com/select/2026/sep/16/x", category="world_news")
    assert classify_noise_section(cnbc, CFG)[0] == REJECT_AFFILIATE_REVIEW
    assert classify_noise_section(other, CFG)[0] is None


@pytest.mark.parametrize(
    "title",
    [
        "Argentina vence a Francia y es campeón del mundo",
        "La Selección argentina confirmó la lista para el Mundial 2026",
        "River jugará la final de la Libertadores ante Palmeiras",
        "Real Madrid win the Champions League final on penalties",
        "Sinner beats Alcaraz in Wimbledon final",
        "Argentina wins Olympic gold in hockey",
        "Sabalenka claims US Open title, her third Grand Slam",
        "Verstappen es campeón del mundo por quinta vez",
    ],
)
def test_exceptional_sports_whitelist_lets_sports_section_pass_to_llm(title):
    art = _art(title, "https://www.infobae.com/deportes/2026/09/16/nota/", category="argentina")
    cls, reason, whitelisted = classify_noise_section(art, CFG)
    assert cls is None, (title, reason)
    assert whitelisted is True
    sig = _single(art)
    assert sig["hard_drop"] is False
    assert sig["sports_whitelisted"] is True
    assert "sports_whitelisted" in format_selection_flags(sig)


@pytest.mark.parametrize(
    "title",
    [
        "River le ganó a Boca en el Monumental y es líder de la Liga Profesional",
        "Boca empató con Racing y sigue sin ganar",
        "Arsenal beat Chelsea 2-1 to go top of the Premier League",
        "Messi marcó un doblete en la victoria del Inter Miami",
        "Champions League: PSG goleó al Bayern en la fase de liga",
        "El Manchester United negocia el fichaje de un delantero por 80 millones",
    ],
)
def test_league_football_in_sports_section_is_hard_dropped(title):
    art = _art(title, "https://www.infobae.com/deportes/2026/09/16/nota/", category="argentina")
    sig = _single(art)
    assert sig["hard_drop"] is True, title
    assert sig["reject_class"] == REJECT_SPORTS_ROUTINE
    assert sig["fill_reject"] is True


def test_actividades_is_exempt_from_gossip_and_service_sections_but_not_sports():
    show = _art(
        "Se estrena una nueva obra en el Teatro San Martín",
        "https://www.timeout.com/es/buenos-aires/espectaculos/obra",
        category="actividades",
    )
    travel = _art(
        "Escapadas de fin de semana cerca de Buenos Aires",
        "https://www.timeout.com/es/buenos-aires/viajes/escapadas",
        category="actividades",
    )
    sport = _art(
        "Fixture del fin de semana en la Liga Profesional",
        "https://www.timeout.com/es/buenos-aires/deportes/fixture",
        category="actividades",
    )
    assert classify_noise_section(show, CFG)[0] is None
    assert classify_noise_section(travel, CFG)[0] is None
    assert classify_noise_section(sport, CFG)[0] == REJECT_SPORTS_ROUTINE
    # Same URLs in argentina are gossip / service.
    assert classify_noise_section({**show, "category": "argentina"}, CFG)[0] == REJECT_GOSSIP
    assert classify_noise_section({**travel, "category": "argentina"}, CFG)[0] == REJECT_SERVICE


def test_mixed_cluster_with_one_sports_article_is_flagged_not_dropped():
    by_id = {
        1: _art(
            "Gobierno anuncia obras en el Monumental",
            "https://www.infobae.com/deportes/2026/09/16/obras/",
            category="argentina",
            source="Infobae",
        ),
        2: _art(
            "Gobierno anuncia plan de infraestructura deportiva",
            "https://www.lanacion.com.ar/politica/plan-nid16092026/",
            category="argentina",
            source="La Nacion",
        ),
    }
    sig = cluster_signals([1, 2], by_id, CFG, topic_summary="Plan de infraestructura deportiva")
    assert sig["hard_drop"] is False
    assert sig["any_noise"] is True
    assert sig["noise_count"] == 1
    flags = format_selection_flags(sig)
    assert "sports_routine (1/2 articles)" in flags
    # …but the strict fill bar still rejects it.
    assert sig["fill_reject"] is True


def test_iter_selection_cluster_lines_drops_noise_and_reports_classes():
    by_id = {
        1: _art("River le ganó a Boca", "https://www.infobae.com/deportes/2026/09/16/river/", category="argentina", source="Infobae"),
        2: _art("Wanda Nara rompió el silencio", "https://www.infobae.com/teleshow/2026/09/16/wanda/", category="argentina", source="Infobae"),
        3: _art("The West's silence on Sudan", "https://www.theguardian.com/commentisfree/2026/sep/16/sudan", category="world_news", source="The Guardian"),
        4: _art("Horóscopo de hoy", "https://www.clarin.com/horoscopo/hoy_0_abc.html", category="argentina", source="Clarín"),
        5: _art("Milei anuncia veto a la ley de financiamiento", "https://www.infobae.com/politica/2026/09/16/veto/", category="argentina", source="Infobae"),
    }
    clusters = [
        NewsCluster(id="0001", topic_summary="River venció a Boca", article_ids=[1]),
        NewsCluster(id="0002", topic_summary="Wanda Nara habló de su separación", article_ids=[2]),
        NewsCluster(id="0003", topic_summary="Columna sobre Sudán", article_ids=[3]),
        NewsCluster(id="0004", topic_summary="Horóscopo del día", article_ids=[4]),
        NewsCluster(id="0005", topic_summary="Milei veta la ley", article_ids=[5]),
    ]
    stats: dict = {}
    lines, dropped = iter_selection_cluster_lines(clusters, articles_by_id=by_id, drop_stats=stats)
    assert dropped == 4
    assert len(lines) == 1 and "0005" in lines[0]
    assert stats == {
        REJECT_SPORTS_ROUTINE: 1,
        REJECT_GOSSIP: 1,
        REJECT_OPINION: 1,
        REJECT_SERVICE: 1,
    }


# ---------------------------------------------------------------------------
# S5 — deals without "% off", affiliate, press wires, sponsored, service
# ---------------------------------------------------------------------------

PROBE5_JUNK = [
    # (label, category, title, url, summary, content, author)
    ("deal no % off", "technology", "Sony's WH-1000XM6 headphones drop to $249 at Amazon",
     "https://www.theverge.com/tech/24/sony-xm6", "", "", ""),
    ("deal on sale", "technology", "Apple's AirPods Pro 3 are on sale for $199",
     "https://www.theverge.com/tech/24/airpods", "", "", ""),
    ("deal record low (laundered)", "technology", "Sony's flagship headphones reach a new low price on Amazon",
     "https://www.theverge.com/tech/24/sony", "", "", ""),
    ("deal for just $", "technology", "Get the Kindle Paperwhite for just $99 today",
     "https://www.theverge.com/tech/24/kindle", "", "", ""),
    ("deal pre-orders", "technology", "Pre-orders are now open for the Pixel 11",
     "https://www.theverge.com/tech/24/pixel", "", "", ""),
    ("deal best you can buy", "technology", "The best wireless earbuds you can buy right now",
     "https://www.theverge.com/tech/24/earbuds", "", "", ""),
    ("deal ES cuotas", "argentina", "Samsung Galaxy S26 en 12 cuotas sin interés: dónde conseguirlo",
     "https://www.infobae.com/tecno/2026/09/16/samsung/", "", "", ""),
    ("deal ES hot sale", "argentina", "Hot Sale: los celulares más baratos desde $200.000",
     "https://tn.com.ar/tecno/2026/09/16/hot-sale/", "", "", ""),
    ("deal ES promo bancaria", "argentina", "Promo bancaria: beneficios con tarjeta para comprar tecnología",
     "https://www.infobae.com/economia/2026/09/16/promo/", "", "", ""),
    ("deal ES envío gratis", "argentina", "Zapatillas con envío gratis y rebajadas a $80.000",
     "https://www.infobae.com/tendencias/2026/09/16/zapas/", "", "", ""),
    ("affiliate review (wired best-)", "technology", "The best robot vacuums for 2026",
     "https://www.wired.com/story/best-robot-vacuums/", "We tested a dozen.",
     "If you buy something using links in our stories, we may earn a commission.\n\nRobot vacuums…", ""),
    ("affiliate disclosure + price title", "technology", "This $89 smart plug finally fixed my lamp problem",
     "https://www.theverge.com/tech/24/smart-plug",
     "", "Intro paragraph.\n\nMore body text here about the plug.\n\nThe Verge may earn a commission from links on this page.", ""),
    ("CNBC Select", "business", "The best credit cards for travel rewards right now",
     "https://www.cnbc.com/select/best-travel-credit-cards/", "", "", ""),
    ("press wire PRNewswire summary", "business", "Acme Robotics Announces Strategic Partnership With Globex",
     "https://finance.yahoo.com/news/acme-robotics-announces-123.html",
     "SAN FRANCISCO, Sept. 16, 2026 /PRNewswire/ -- Acme Robotics, Inc. today announced…", "", ""),
    ("press wire GlobeNewswire body", "business", "Globex Reports Third Quarter Results",
     "https://finance.yahoo.com/news/globex-q3.html", "",
     "NEW YORK, Sept. 16, 2026 (GLOBE NEWSWIRE) -- Globex Corp (NASDAQ: GBX) today reported…", ""),
    ("press wire Business Wire body", "business", "Initech Launches New Platform",
     "https://finance.yahoo.com/news/initech.html", "", "AUSTIN, Texas--(BUSINESS WIRE)--Initech today launched…", ""),
    ("press wire author", "business", "Umbrella Corp Expands Into Latin America",
     "https://finance.yahoo.com/news/umbrella.html", "", "", "PR Newswire"),
    ("sponsored HackerNoon", "technology", "How Our Startup Reinvented Cloud Cost Optimization",
     "https://hackernoon.com/how-our-startup-reinvented-cloud-cost", "",
     "This story was distributed as a release by Acme under HackerNoon's Business Blogging Program.", ""),
    ("sponsored Fortune byline", "business", "Why leaders are betting on agentic AI",
     "https://fortune.com/2026/09/16/agentic-ai/", "", "", "Fortune Brand Studio"),
    ("sponsored Quartz marker", "business", "Five ways fintech is reshaping payroll",
     "https://qz.com/fintech-payroll", "", "Sponsor content by PayCo.\n\nPayroll is changing…", ""),
    ("sponsored ES", "argentina", "Las claves de la nueva plataforma de inversiones",
     "https://www.iprofesional.com/finanzas/plataforma", "", "Contenido patrocinado.\n\nLa plataforma…", ""),
    ("service ES cuándo cobro", "argentina", "Cuándo cobro la jubilación de ANSES en octubre 2026",
     "https://www.infobae.com/economia/2026/09/16/anses-octubre/", "", "", ""),
    ("service ES paso a paso", "argentina", "Cómo sacar turno para renovar el DNI paso a paso",
     "https://tn.com.ar/sociedad/2026/09/16/dni/", "", "", ""),
    ("service ES todo lo que", "argentina", "Elecciones 2027: todo lo que tenés que saber para votar",
     "https://www.lanacion.com.ar/politica/elecciones-nid16092026/", "", "", ""),
    ("service ES cuánto cuesta", "argentina", "Cuánto cuesta el iPhone 17 en Argentina",
     "https://www.infobae.com/tecno/2026/09/16/iphone/", "", "", ""),
    ("service EN everything", "technology", "Everything you need to know about iOS 27",
     "https://www.theverge.com/apple/24/ios-27-everything", "", "", ""),
    ("service EN how to", "ciberseguridad", "How to protect your accounts from SIM swapping",
     "https://www.bleepingcomputer.com/news/security/how-to-protect/", "", "", ""),
    ("service EN explained", "world_news", "The Gaza ceasefire deal, explained",
     "https://www.theguardian.com/world/2026/sep/16/gaza-explained", "", "", ""),
    ("service EN what to know", "business", "What to know about the Fed's rate decision",
     "https://www.cnbc.com/2026/09/16/fed-what-to-know.html", "", "", ""),
]


@pytest.mark.parametrize("case", PROBE5_JUNK, ids=[c[0] for c in PROBE5_JUNK])
def test_probe5_junk_is_hard_dropped_before_the_prompt(case):
    label, category, title, url, summary, content, author = case
    art = _art(title, url, category=category, summary=summary, content=content, author=author)
    sig = _single(art)
    assert sig["hard_drop"] is True, (label, sig["fill_reject_reason"])
    assert sig["reject_class"] in HARD_DROP_CLASSES, label
    assert sig["fill_reject"] is True, label
    expected_class = {
        "deal": REJECT_DEAL,
        "affiliate": REJECT_AFFILIATE_REVIEW,
        "CNBC": REJECT_AFFILIATE_REVIEW,
        "press": REJECT_PRESS_RELEASE,
        "sponsored": REJECT_SPONSORED,
        "service": REJECT_SERVICE,
    }[label.split()[0]]
    assert sig["reject_class"] == expected_class, (label, sig["reject_class"], sig["hard_drop_reason"])


POSITIVE_CONTROLS = [
    # (title, category, url, summary, content, author)
    ("Nvidia strikes chip deal with OpenAI", "technology", "https://www.theverge.com/ai/243/nvidia-openai-chip-deal", "", "", ""),
    ("La Fed sube la tasa de descuento en 25 puntos básicos", "business", "https://www.reuters.com/markets/fed-discount-rate", "", "", ""),
    ("Uber to acquire Rover in $2.3 billion deal", "technology", "https://techcrunch.com/2026/09/16/uber-acquire-rover/", "", "", ""),
    ("Microsoft cuts 6,000 jobs in latest round of layoffs", "technology", "https://www.theverge.com/tech/24/microsoft-layoffs", "", "", ""),
    ("Cómo el BCRA financió el déficit fiscal en 2025", "argentina", "https://www.lanacion.com.ar/economia/como-el-bcra-financio-nid16092026/", "", "", ""),
    ("Bitcoin drops to $60,000 as ETF outflows accelerate", "business", "https://www.cnbc.com/2026/09/16/bitcoin.html", "", "", ""),
    ("Oil falls to $70 a barrel on demand fears", "business", "https://www.reuters.com/markets/commodities/oil", "", "", ""),
    ("Nvidia shares drop to $100 after export ban", "business", "https://www.cnbc.com/2026/09/16/nvidia-shares.html", "", "", ""),
    ("Tesla Model Y drops to $39,990 in price war", "business", "https://www.cnbc.com/2026/09/16/tesla.html", "", "", ""),
    ("El Gobierno relanza Cuota Simple con 12 cuotas sin interés", "argentina", "https://www.infobae.com/economia/2026/09/16/cuota-simple/", "", "", ""),
    ("El dólar cayó a $1.200 tras la intervención del BCRA", "argentina", "https://www.ambito.com/finanzas/dolar-hoy-n5000.html", "", "", ""),
    ("Liquidación de exportaciones del agro cayó 30% en agosto", "argentina", "https://www.ambito.com/economia/liquidacion-agro-n5000.html", "", "", ""),
    ("Aumento del boleto de colectivo: pasa a $1.500 desde octubre", "argentina", "https://tn.com.ar/economia/2026/09/16/boleto/", "", "", ""),
    ("Netflix and Warner announce $30 billion merger", "business", "https://www.cnbc.com/2026/09/16/netflix-warner.html", "", "", ""),
    ("Hackers steal gift card data from 500,000 customers", "ciberseguridad", "https://www.bleepingcomputer.com/news/security/gift-card-breach/", "", "", ""),
    ("Senate bill sponsored by Warren targets crypto lobbying", "business", "https://www.cnbc.com/2026/09/16/warren-crypto.html", "", "The bill, sponsored by Sen. Elizabeth Warren, would…", ""),
    ("Fed sube tasas en 25 puntos básicos ante la inflación", "business", "https://www.reuters.com/markets/fed", "La Reserva Federal…", "", ""),
    ("Ataque a infraestructura energética en Ucrania", "world_news", "https://apnews.com/article/ukraine-energy", "", "", ""),
    ("Nature paper: room-temperature superconductor confirmed", "science", "https://www.nature.com/articles/d41586-026-00001", "", "", ""),
    ("CISA adds three vulnerabilities to KEV catalog", "ciberseguridad", "https://www.cisa.gov/news-events/alerts/2026/09/16/cisa-adds-three", "", "", ""),
    ("How to Build an Origami Computer", "science", "https://www.quantamagazine.org/how-to-build-an-origami-computer-20260916/", "", "", ""),
    ("Qué hacer en Buenos Aires este fin de semana largo", "actividades", "https://www.timeout.com/es/buenos-aires/que-hacer/finde-largo", "", "", ""),
    ("Tickets for Primavera Sound BA go on sale now", "actividades", "https://indiehoy.com/recitales/primavera-sound/", "", "", ""),
    ("Los mejores restaurantes nuevos de Buenos Aires", "actividades", "https://www.timeout.com/es/buenos-aires/restaurantes/mejores-nuevos", "", "", ""),
    ("Apple announces iPhone 17 with new A20 chip", "technology", "https://www.theverge.com/apple/24/iphone-17-announce", "", "", ""),
    ("Rover reports record bookings as pet-care market grows", "technology", "https://techcrunch.com/2026/09/16/rover-earnings/", "", "", ""),
    ("What we know about the Beirut explosion", "world_news", "https://www.bbc.com/news/articles/c123", "", "", ""),
    ("Singapore PM to get salary raise after review", "world_news", "https://www.bbc.com/news/world-asia-123", "", "", ""),
]


@pytest.mark.parametrize("case", POSITIVE_CONTROLS, ids=[c[0][:40] for c in POSITIVE_CONTROLS])
def test_positive_controls_are_never_hard_dropped(case):
    title, category, url, summary, content, author = case
    art = _art(title, url, category=category, summary=summary, content=content, author=author)
    sig = _single(art)
    assert sig["hard_drop"] is False, (title, sig["hard_drop_reason"])
    assert sig["advertorial"] is False, (title, sig["advertorial_reason"])
    assert sig["noise"] is False and sig["press_release"] is False, title
    # Only the Singapore control is *annotated* (low_consequence, as before).
    if "Singapore" not in title:
        assert sig["low_consequence"] is False


@pytest.mark.parametrize(
    "title,category",
    [
        ("How to Build an Origami Computer", "science"),
        ("Qué hacer en Buenos Aires este fin de semana largo", "actividades"),
        ("Tickets for Primavera Sound BA go on sale now", "actividades"),
        ("Uber to acquire Rover in $2.3 billion deal", "technology"),
        ("Bitcoin drops to $60,000 as ETF outflows accelerate", "business"),
    ],
)
def test_category_exemptions_and_macro_guard_keep_controls_fill_worthy(title, category):
    art = _art(title, "https://example.com/news/nota", category=category)
    sig = _single(art)
    assert sig["fill_reject"] is False, (title, sig["fill_reject_reason"])


def test_macro_guard_blocks_deal_price_patterns_only():
    # Deal pattern would match "drops to $60,000" without the guard.
    assert classify_commercial(_art("Bitcoin drops to $60,000", "https://x.com/n"), CFG)[0] is None
    assert classify_commercial(_art("Sony XM6 drops to $249", "https://x.com/n"), CFG)[0] == REJECT_DEAL
    # Explicit "% off" is NOT guarded — a coupon is a coupon even with a ticker word.
    assert classify_commercial(_art("Bitcoin miner gear 20% off this week", "https://x.com/n"), CFG)[0] == REJECT_DEAL


def test_is_advertorial_legacy_signature_still_works_with_new_deal_patterns():
    ok, reason = is_advertorial(
        {"title": "Sony XM6 drops to $249 at Amazon", "url": "https://www.theverge.com/tech/24/x"},
        CFG.sections,
        CFG.title_patterns,
    )
    assert ok and "(deal)" in reason
    ok, _ = is_advertorial(
        {"title": "Uber to acquire Rover in $2.3 billion deal", "url": "https://techcrunch.com/x"},
        CFG.sections,
        CFG.title_patterns,
    )
    assert not ok


def test_press_wire_with_independent_outlet_is_flagged_not_dropped():
    by_id = {
        1: _art(
            "Acme Robotics Announces $1B Acquisition of Globex",
            "https://finance.yahoo.com/news/acme-globex.html",
            category="business",
            source="Yahoo Finance",
            summary="NEW YORK, Sept. 16, 2026 /PRNewswire/ -- Acme Robotics today announced…",
        ),
        2: _art(
            "Acme to buy Globex for $1 billion in robotics consolidation",
            "https://www.cnbc.com/2026/09/16/acme-globex.html",
            category="business",
            source="CNBC",
        ),
    }
    assert is_press_wire(by_id[1], CFG)[0] is True
    assert is_press_wire(by_id[2], CFG)[0] is False
    sig = cluster_signals([1, 2], by_id, CFG, topic_summary="Acme compra Globex por USD 1.000M")
    assert sig["hard_drop"] is False
    assert sig["press_release"] is False and sig["any_press_release"] is True
    assert "press_release (1/2 articles)" in format_selection_flags(sig)
    assert sig["fill_reject"] is True
    # Wire alone → dropped.
    alone = cluster_signals([1], by_id, CFG, topic_summary="Acme compra Globex")
    assert alone["hard_drop"] is True and alone["reject_class"] == REJECT_PRESS_RELEASE


def test_affiliate_disclosure_alone_is_a_flag_not_a_drop():
    body = "Apple today announced the iPhone 17.\n\n" + "Body. " * 200 + "\n\nThe Verge may earn a commission from links on this page."
    news = _art("Apple announces iPhone 17 with new A20 chip", "https://www.theverge.com/apple/24/iphone", content=body)
    v = classify_article(news, CFG)
    assert v.affiliate_disclosure is True and v.commercial_class is None
    sig = _single(news)
    assert sig["hard_drop"] is False
    assert "affiliate_disclosure" in format_selection_flags(sig)
    assert sig["fill_reject"] is True  # strict fill bar
    # Disclosure + "best X" / price / review title → affiliate_review drop.
    guide = _art("The best laptops for 2026", "https://www.theverge.com/tech/24/laptops", content=body)
    assert classify_commercial(guide, CFG)[0] == REJECT_AFFILIATE_REVIEW
    review = _art("Sony WH-1000XM6 review: the best just got better", "https://www.theverge.com/tech/24/xm6", content=body)
    assert classify_commercial(review, CFG)[0] == REJECT_AFFILIATE_REVIEW


def test_service_title_dropped_only_for_single_outlet_clusters():
    a = _art("What to know about the Fed's rate decision", "https://www.cnbc.com/2026/09/16/fed.html", category="business", source="CNBC")
    b = _art("Fed holds rates steady, signals two cuts", "https://www.reuters.com/markets/fed", category="business", source="Reuters")
    c = _art("Fed decision: what you need to know", "https://finance.yahoo.com/news/fed.html", category="business", source="Yahoo Finance")
    single = cluster_signals([1], {1: a}, CFG, topic_summary="Explainer sobre la Fed")
    assert single["hard_drop"] is True and single["reject_class"] == REJECT_SERVICE
    mixed = cluster_signals([1, 2], {1: a, 2: b}, CFG, topic_summary="La Fed mantiene tasas")
    assert mixed["hard_drop"] is False
    assert "service (1/2 articles)" in format_selection_flags(mixed)
    two_outlets_all_service = cluster_signals([1, 3], {1: a, 3: c}, CFG, topic_summary="Qué saber de la Fed")
    assert two_outlets_all_service["hard_drop"] is False  # two outlets → LLM decides
    assert two_outlets_all_service["service"] is True
    assert "service" in format_selection_flags(two_outlets_all_service)


def test_topic_only_path_drops_laundered_deal_and_flags_service():
    deal = NewsCluster(id="0001", topic_summary="Sony's flagship headphones reach a new low price on Amazon", article_ids=[1])
    service = NewsCluster(id="0002", topic_summary="Everything you need to know about iOS 27", article_ids=[2])
    news = NewsCluster(id="0003", topic_summary="Nvidia anuncia GPU", article_ids=[3])
    lines, dropped = iter_selection_cluster_lines([deal, service, news])
    assert dropped == 1
    assert len(lines) == 2
    assert "0002" in lines[0] and "Flags: service" in lines[0]
    assert "0003" in lines[1] and "Flags:" not in lines[1]


def test_selection_prompt_documents_new_flags():
    combined = SELECTION_SYSTEM_PROMPT + "\n" + SELECTION_USER_PROMPT
    for flag in ("press_release", "affiliate_disclosure", "sports_routine", "sports_whitelisted", "`service`"):
        assert flag in combined, flag
    # Existing rules untouched.
    assert "HARD REJECT league football" in combined
    assert "HARD REJECT consumer deals" in combined


# ---------------------------------------------------------------------------
# S3 — min-fill bar: better a short category than junk
# ---------------------------------------------------------------------------

ROVER_STYLE_LEFTOVERS = [
    # (label, topic, article) — each mirrors harvest 20260916-063006 cluster 0049:
    # the LLM never ranked it, min-fill would have padded technology with it.
    (
        "deal without % off",
        "Rover pet sitting drops to $19 for first-time bookings",
        _art("Rover pet sitting drops to $19 for first-time bookings", "https://www.wired.com/story/rover-first-booking/", source="Wired"),
    ),
    (
        "laundered topic, clean title",
        "Rover expands its 2026 referral program with new discounts for pet owners",
        _art("Rover's 2026 program for pet owners", "https://www.wired.com/story/rover-program/", source="Wired"),
    ),
    (
        "buying guide slug",
        "Wired reviews the top robot vacuums available this year",
        _art("The best robot vacuums", "https://www.wired.com/story/best-robot-vacuums/", source="Wired"),
    ),
    (
        "press wire",
        "Acme Robotics announces new AI platform",
        _art("Acme Robotics Announces AI Platform", "https://finance.yahoo.com/news/acme.html", source="Yahoo Finance",
             summary="SAN JOSE, Calif., Sept. 16, 2026 /PRNewswire/ -- Acme…"),
    ),
    (
        "sponsored marker",
        "How a startup cut cloud costs by 60%",
        _art("How a startup cut cloud costs by 60%", "https://hackernoon.com/cloud-costs", source="HackerNoon",
             content="…\n\nThis story was distributed as a release by Acme under HackerNoon's Business Blogging Program."),
    ),
    (
        "affiliate disclosure only",
        "Apple's new MacBook Air is thinner and faster",
        _art("Apple's new MacBook Air is thinner and faster", "https://www.wired.com/story/macbook-air/", source="Wired",
             content="If you buy something using links in our stories, we may earn a commission.\n\nApple today…"),
    ),
    (
        "service title",
        "Everything you need to know about iOS 27",
        _art("Everything you need to know about iOS 27", "https://www.theverge.com/apple/24/ios-27", source="The Verge"),
    ),
    (
        "reviews section",
        "Sony WH-1000XM6 review",
        _art("Sony WH-1000XM6 review: the best just got better", "https://www.theverge.com/reviews/24/xm6", source="The Verge"),
    ),
]


@pytest.mark.parametrize("case", ROVER_STYLE_LEFTOVERS, ids=[c[0] for c in ROVER_STYLE_LEFTOVERS])
def test_enforce_min_does_not_fill_technology_with_rover_style_leftover(case, caplog):
    label, topic, junk = case
    selected = [_story("0001", "argentina")]
    clusters = [
        NewsCluster(id="0001", topic_summary="macro", article_ids=[1]),
        NewsCluster(id="0049", topic_summary=topic, article_ids=[49]),
    ]
    articles = {
        1: _art("dólar", "https://tn.com.ar/economia/2026/09/16/dolar/", category="argentina", source="TN"),
        49: {**junk, "category": "technology"},
    }
    ok, _score = cluster_is_worthy_fill(clusters[1], articles)
    assert ok is False, label
    _ok, _score, reason = fill_verdict(clusters[1], articles)
    assert reason, label

    with caplog.at_level(logging.INFO, logger="news_briefing"):
        out = enforce_selection(selected, clusters, limits=LIMITS, articles_by_id=articles)
    tech = [s for s in out if s.category == "technology"]
    assert tech == [], (label, [s.model_dump() for s in tech])
    assert "0049" not in {s.cluster_id for s in out}
    assert any("Fill candidate 0049 rejected for technology" in r.getMessage() for r in caplog.records), label
    assert any("Fill skipped for technology: 0/2" in r.getMessage() for r in caplog.records), label


def test_enforce_min_prefers_clean_single_source_leftover_over_flagged_better_sourced_one():
    """A two-outlet leftover with a stray promo loses to a clean one-outlet cluster."""
    selected = [_story("0001", "argentina")]
    clusters = [
        NewsCluster(id="0001", topic_summary="macro", article_ids=[1]),
        NewsCluster(id="0300", topic_summary="Rover y Visible: novedades", article_ids=[300, 301]),
        NewsCluster(id="0301", topic_summary="Nvidia anuncia GPU", article_ids=[302]),
    ]
    articles = {
        1: _art("dólar", "https://tn.com.ar/economia/2026/09/16/dolar/", category="argentina", source="TN"),
        300: _art("Rover pet sitting drops to $19", "https://www.wired.com/story/rover/", source="Wired"),
        301: _art("Visible's latest unlimited plan for 2026", "https://www.theverge.com/tech/24/visible", source="The Verge"),
        302: _art("Nvidia anuncia GPU", "https://www.theverge.com/ai/nvidia-gpu", source="The Verge"),
    }
    out = enforce_selection(selected, clusters, limits=LIMITS, articles_by_id=articles)
    tech_ids = [s.cluster_id for s in out if s.category == "technology"]
    assert tech_ids == ["0301"]


def test_enforce_min_does_not_fill_argentina_with_sports_gossip_or_service_sections():
    selected = [_story("0100", "technology"), _story("0101", "technology")]
    clusters = [
        NewsCluster(id="0100", topic_summary="Nvidia GPU", article_ids=[100]),
        NewsCluster(id="0101", topic_summary="OpenAI", article_ids=[101]),
        NewsCluster(id="0200", topic_summary="River venció a Boca", article_ids=[200]),
        NewsCluster(id="0201", topic_summary="Wanda Nara habló", article_ids=[201]),
        NewsCluster(id="0202", topic_summary="Horóscopo del día", article_ids=[202]),
        NewsCluster(id="0203", topic_summary="Columna de opinión sobre el dólar", article_ids=[203]),
        NewsCluster(id="0204", topic_summary="Cuándo cobro ANSES", article_ids=[204]),
        NewsCluster(id="0205", topic_summary="Milei veta la ley de financiamiento", article_ids=[205]),
    ]
    articles = {
        100: _art("Nvidia GPU", "https://www.theverge.com/ai/nvidia", source="The Verge"),
        101: _art("OpenAI", "https://techcrunch.com/2026/09/16/openai/", source="TechCrunch"),
        200: _art("River venció a Boca", "https://www.infobae.com/deportes/2026/09/16/river/", category="argentina", source="Infobae"),
        201: _art("Wanda Nara habló", "https://www.infobae.com/teleshow/2026/09/16/wanda/", category="argentina", source="Infobae"),
        202: _art("Horóscopo de hoy", "https://www.clarin.com/horoscopo/hoy_0_abc.html", category="argentina", source="Clarín"),
        203: _art("El dólar y la trampa del carry", "https://www.lanacion.com.ar/opinion/carry-nid123/", category="argentina", source="La Nacion"),
        204: _art("Cuándo cobro la jubilación de ANSES en octubre", "https://www.infobae.com/economia/2026/09/16/anses/", category="argentina", source="Infobae"),
        205: _art("Milei veta la ley de financiamiento universitario", "https://www.infobae.com/politica/2026/09/16/veto/", category="argentina", source="Infobae"),
    }
    out = enforce_selection(selected, clusters, limits=LIMITS, articles_by_id=articles)
    arg_ids = [s.cluster_id for s in out if s.category == "argentina"]
    # Only the clean political story fills; argentina stays at 1 (< floor 2).
    assert arg_ids == ["0205"]
    assert Counter(s.category for s in out)["argentina"] == 1


def test_enforce_min_still_fills_with_clean_single_source_leftovers():
    """Preserve PR #15/#18 behaviour: a clean Outlets(1) leftover is worthy."""
    selected = [_story("0001", "argentina")]
    clusters = [
        NewsCluster(id="0001", topic_summary="macro", article_ids=[1]),
        NewsCluster(id="0500", topic_summary="Nature: superconductor a temperatura ambiente", article_ids=[500]),
        NewsCluster(id="0600", topic_summary="CISA suma tres CVE al catálogo KEV", article_ids=[600]),
    ]
    articles = {
        1: _art("dólar", "https://tn.com.ar/economia/2026/09/16/dolar/", category="argentina", source="TN"),
        500: _art("Room-temperature superconductor confirmed", "https://www.nature.com/articles/d41586-026-00001", category="science", source="Nature"),
        600: _art("CISA adds three vulnerabilities to KEV catalog", "https://www.cisa.gov/news-events/alerts/2026/09/16/kev", category="ciberseguridad", source="CISA Alerts"),
    }
    out = enforce_selection(selected, clusters, limits=LIMITS, articles_by_id=articles)
    ids = {s.cluster_id for s in out}
    assert {"0500", "0600"} <= ids
    fills = [s for s in out if s.cluster_id in {"0500", "0600"}]
    assert all(s.reason.startswith("Category min fill (") for s in fills)


def test_enforce_min_exceptional_sport_in_sports_section_is_fill_worthy():
    art = _art(
        "Argentina vence a Francia y es campeón del mundo",
        "https://www.infobae.com/deportes/2026/07/19/argentina-campeon/",
        category="argentina",
        source="Infobae",
    )
    cluster = NewsCluster(id="0700", topic_summary="Argentina campeón del mundo", article_ids=[700])
    ok, _ = cluster_is_worthy_fill(cluster, {700: art})
    assert ok is True
