"""Provenance and quality signals for news clusters.

These signals feed the selection stage so it can (a) prefer stories
corroborated by multiple independent outlets (consensus), (b) hard-drop
content a topic summary alone can't distinguish from real news — advertorial
/ branded / product-PR / consumer-deal posts, wire-distributed press
releases, and whole URL sections that are noise for this reader (league
football, farándula, horoscopes, opinion, affiliate verticals) — and
(c) annotate high-precision red flags (`low_consequence`, `service`,
`press_release`, `affiliate_disclosure`, …) so the selector treats them as
such.

The signals are derived deterministically from the raw articles in a cluster —
no LLM call — by joining the cluster's `article_ids` back to the harvested
articles. Everything here is high precision by design: a rule that could
kill real M&A, macro or geopolitics news does not belong in this file.

Rejection taxonomy
------------------
One vocabulary for every deterministic reject in the pipeline (URL sections,
title/content markers, the min-fill bar, prompt ``Flags:``) so incidents can
be classified consistently (docs/IMPROVEMENT_REVIEW.md §S2):

``deal``             consumer deals, coupons, promo codes, price drops
``affiliate_review`` buying guides, product reviews, commerce verticals
``press_release``    wire-distributed corporate PR (PRNewswire, GlobeNewswire…)
``sponsored``        branded / paid / partner content
``sports_routine``   league football, fixtures, match reports, transfers
``gossip``           farándula, reality TV, celebrities
``service``          horoscopes, recipes, lifestyle, how-to / "cuándo cobro"
``opinion``          op-eds, columns, editorials
``foreign_trivia``   foreign official pay / HR (annotation only)
``stale``, ``duplicate``  reserved for dedup / cross-category linking

Genre (S4)
----------
The cluster-naming LLM call is the only place a model sees the raw titles
and summaries of a cluster *before* it rewrites them "without clickbait".
That rewrite launders exactly the genre markers the selector needs ("Get
20% off Rover" → "Rover expands its referral program"). So the same call
also returns a coarse ``genre`` plus a ``genre_confidence`` in [0, 1]; both
persist in ``clusters.json``. Negative genres map onto the reject taxonomy
above (``GENRE_REJECT_CLASS``) so S2/S3/S5 and the genre agree: a
high-confidence ``deal`` / ``review`` / ``howto`` / ``sponsored`` /
``gossip`` is hard-dropped before the selector prompt, ``sports`` too unless
the text names an exceptional event, ``press_release`` unless two or more
outlets carry it; any negative genre (any confidence) fails the strict
min-fill bar and is annotated ``Flags: genre=…``. ``opinion`` only
annotates (small models confuse it with ``analysis``). ``paper`` /
``advisory`` / ``investigation`` are primary sources: they never reject
and get a small min-fill preference.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

REJECT_DEAL = "deal"
REJECT_AFFILIATE_REVIEW = "affiliate_review"
REJECT_PRESS_RELEASE = "press_release"
REJECT_SPONSORED = "sponsored"
REJECT_SPORTS_ROUTINE = "sports_routine"
REJECT_GOSSIP = "gossip"
REJECT_SERVICE = "service"
REJECT_OPINION = "opinion"
REJECT_FOREIGN_TRIVIA = "foreign_trivia"
REJECT_STALE = "stale"
REJECT_DUPLICATE = "duplicate"

REJECT_CLASSES: Tuple[str, ...] = (
    REJECT_DEAL,
    REJECT_AFFILIATE_REVIEW,
    REJECT_PRESS_RELEASE,
    REJECT_SPONSORED,
    REJECT_SPORTS_ROUTINE,
    REJECT_GOSSIP,
    REJECT_SERVICE,
    REJECT_OPINION,
    REJECT_FOREIGN_TRIVIA,
    REJECT_STALE,
    REJECT_DUPLICATE,
)

# Classes whose per-article match hard-drops a cluster before the selector
# prompt when EVERY article in the cluster matches one of them. `service` is
# special-cased: title-only detection, dropped only for single-outlet
# clusters, otherwise annotated. `foreign_trivia` is annotation only.
HARD_DROP_CLASSES = frozenset(
    {
        REJECT_DEAL,
        REJECT_AFFILIATE_REVIEW,
        REJECT_PRESS_RELEASE,
        REJECT_SPONSORED,
        REJECT_SPORTS_ROUTINE,
        REJECT_GOSSIP,
        REJECT_SERVICE,
        REJECT_OPINION,
    }
)

# --- Genre (S4) -----------------------------------------------------------
GENRE_NEWS = "news"
GENRE_PAPER = "paper"
GENRE_ADVISORY = "advisory"
GENRE_INVESTIGATION = "investigation"
GENRE_ANALYSIS = "analysis"
GENRE_EVENT = "event"
GENRE_OTHER = "other"
GENRE_DEAL = "deal"
GENRE_REVIEW = "review"
GENRE_HOWTO = "howto"
GENRE_PRESS_RELEASE = "press_release"
GENRE_SPONSORED = "sponsored"
GENRE_SPORTS = "sports"
GENRE_GOSSIP = "gossip"
GENRE_OPINION = "opinion"

GENRES: Tuple[str, ...] = (
    GENRE_NEWS,
    GENRE_PAPER,
    GENRE_ADVISORY,
    GENRE_INVESTIGATION,
    GENRE_ANALYSIS,
    GENRE_EVENT,
    GENRE_DEAL,
    GENRE_REVIEW,
    GENRE_HOWTO,
    GENRE_PRESS_RELEASE,
    GENRE_SPONSORED,
    GENRE_SPORTS,
    GENRE_GOSSIP,
    GENRE_OPINION,
    GENRE_OTHER,
)

# Primary-source genres: Outlets(1) is expected, never a red flag.
PRIMARY_GENRES = frozenset({GENRE_PAPER, GENRE_ADVISORY, GENRE_INVESTIGATION})

# Genres worth showing to the selector as `Genre: …` (never as a red flag).
SELECTION_LINE_GENRES = frozenset(
    {GENRE_PAPER, GENRE_ADVISORY, GENRE_INVESTIGATION, GENRE_ANALYSIS, GENRE_EVENT}
)

# Negative genre → reject class of the shared taxonomy.
GENRE_REJECT_CLASS: Dict[str, str] = {
    GENRE_DEAL: REJECT_DEAL,
    GENRE_REVIEW: REJECT_AFFILIATE_REVIEW,
    GENRE_HOWTO: REJECT_SERVICE,
    GENRE_PRESS_RELEASE: REJECT_PRESS_RELEASE,
    GENRE_SPONSORED: REJECT_SPONSORED,
    GENRE_SPORTS: REJECT_SPORTS_ROUTINE,
    GENRE_GOSSIP: REJECT_GOSSIP,
    GENRE_OPINION: REJECT_OPINION,
}

# Genres hard-dropped before the selector prompt when the naming model is
# confident (>= DEFAULT_GENRE_DROP_MIN_CONFIDENCE). `sports` still passes the
# exceptional-events allow-list; `press_release` still passes with >= 2
# outlets. `opinion` is deliberately absent (annotation only).
DEFAULT_GENRE_HARD_DROP: Tuple[str, ...] = (
    GENRE_DEAL,
    GENRE_REVIEW,
    GENRE_HOWTO,
    GENRE_SPONSORED,
    GENRE_GOSSIP,
    GENRE_SPORTS,
    GENRE_PRESS_RELEASE,
)
DEFAULT_GENRE_DROP_MIN_CONFIDENCE = 0.8

# Tolerant spellings small models emit for the enum above.
_GENRE_ALIASES: Dict[str, str] = {
    "how-to": GENRE_HOWTO,
    "how_to": GENRE_HOWTO,
    "how to": GENRE_HOWTO,
    "tutorial": GENRE_HOWTO,
    "guide": GENRE_HOWTO,
    "explainer": GENRE_HOWTO,
    "service": GENRE_HOWTO,
    "deals": GENRE_DEAL,
    "coupon": GENRE_DEAL,
    "promo": GENRE_DEAL,
    "promotion": GENRE_DEAL,
    "discount": GENRE_DEAL,
    "reviews": GENRE_REVIEW,
    "buying_guide": GENRE_REVIEW,
    "buying-guide": GENRE_REVIEW,
    "affiliate": GENRE_REVIEW,
    "affiliate_review": GENRE_REVIEW,
    "press release": GENRE_PRESS_RELEASE,
    "press-release": GENRE_PRESS_RELEASE,
    "pr": GENRE_PRESS_RELEASE,
    "wire": GENRE_PRESS_RELEASE,
    "advertorial": GENRE_SPONSORED,
    "branded": GENRE_SPONSORED,
    "sponsored_content": GENRE_SPONSORED,
    "ad": GENRE_SPONSORED,
    "sport": GENRE_SPORTS,
    "sports_routine": GENRE_SPORTS,
    "football": GENRE_SPORTS,
    "celebrity": GENRE_GOSSIP,
    "entertainment": GENRE_GOSSIP,
    "op-ed": GENRE_OPINION,
    "oped": GENRE_OPINION,
    "editorial": GENRE_OPINION,
    "column": GENRE_OPINION,
    "commentary": GENRE_OPINION,
    "research": GENRE_PAPER,
    "study": GENRE_PAPER,
    "preprint": GENRE_PAPER,
    "alert": GENRE_ADVISORY,
    "security_advisory": GENRE_ADVISORY,
    "investigative": GENRE_INVESTIGATION,
    "events": GENRE_EVENT,
    "listing": GENRE_EVENT,
    "unknown": GENRE_OTHER,
    "": GENRE_OTHER,
}

_CONFIDENCE_WORDS: Dict[str, float] = {
    "high": 0.9,
    "very high": 0.95,
    "certain": 1.0,
    "medium": 0.6,
    "moderate": 0.6,
    "low": 0.3,
    "very low": 0.1,
    "unsure": 0.3,
}


def normalize_genre(value: Any) -> str:
    """Map an LLM-emitted genre onto ``GENRES`` (unknown → ``other``)."""
    if value is None:
        return GENRE_OTHER
    text = str(value).strip().lower()
    if text in GENRES:
        return text
    text = text.strip("`'\" .")
    if text in GENRES:
        return text
    if text in _GENRE_ALIASES:
        return _GENRE_ALIASES[text]
    text = text.replace("-", "_").replace(" ", "_")
    if text in GENRES:
        return text
    return _GENRE_ALIASES.get(text, GENRE_OTHER)


def normalize_confidence(value: Any) -> float:
    """Coerce an LLM-emitted confidence to a float in [0, 1] (invalid → 0.0).

    Accepts numbers, numeric strings, percentages ("85%") and the words
    high / medium / low. A missing or unparsable confidence is 0.0 so it can
    never trigger a hard drop on its own.
    """
    if value is None or isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        num = float(value)
    else:
        text = str(value).strip().lower()
        if text in _CONFIDENCE_WORDS:
            return _CONFIDENCE_WORDS[text]
        pct = text.endswith("%")
        try:
            num = float(text.rstrip("%").strip())
        except ValueError:
            return 0.0
        if pct:
            num /= 100.0
    if num != num:  # NaN
        return 0.0
    if num > 1.0 and num <= 100.0:
        num /= 100.0
    return max(0.0, min(1.0, num))


# High-precision URL path sections that indicate advertorial / branded /
# product-catalog / soft-commercial content. Matched against every meaningful
# path segment of the article URL. Kept deliberately tight so we only
# hard-drop things that are almost never briefing-worthy.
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
    # Consumer deals / affiliate shopping verticals (The Verge Good Deals,
    # Wirecutter, coupon roundups). Not generic "news" or "tech".
    "deals",
    "good-deals",
    "coupons",
    "coupon",
    "shopping",
    "gift-guide",
    "gift-guides",
    "giftguides",
    "wirecutter",
    "descuentos",
    "bargains",
    "bargain",
}

_SPONSORED_SECTIONS = {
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
}
_AFFILIATE_SECTIONS = {
    "shopping",
    "gift-guide",
    "gift-guides",
    "giftguides",
    "wirecutter",
    "autos",
    "auto",
    "automoviles",
    "moda-y-belleza",
}

# Noise URL sections by reject class. Argentine and anglo outlets use clean,
# stable section slugs (`/deportes/`, `/teleshow/`, `/horoscopo/`,
# `/commentisfree/`…). These are matched against EVERY path segment (so
# `perfil.com/noticias/deportes/…` is caught even though its first segment is
# `noticias`). `sports_routine` hits still pass when the title/summary names
# an exceptional event (see DEFAULT_EXCEPTIONAL_SPORTS_PATTERNS). Harvest
# categories in DEFAULT_NOISE_EXEMPT_CATEGORIES skip a class entirely
# (Time Out's `/espectaculos/` is a theatre listing, not farándula).
DEFAULT_NOISE_SECTIONS: Dict[str, Set[str]] = {
    REJECT_SPORTS_ROUTINE: {
        "deportes",
        "deporte",
        "sports",
        "sport",
        "football",
        "futbol",
        "soccer",
        "canchallena",
        "polideportivo",
        "tenis",
        "tennis",
        "rugby",
        "basquet",
        "basket",
        "basketball",
        "nba",
        "nfl",
        "mlb",
        "nhl",
        "f1",
        "formula-1",
        "formula1",
        "motorsport",
        "automovilismo",
        "turismo-carretera",
        "boxeo",
        "boxing",
        "golf",
        "ciclismo",
        "cycling",
        "cricket",
        "atletismo",
        "athletics",
        "hockey",
        "voley",
        "volleyball",
        "champions-league",
        "premier-league",
        "liga-profesional",
        "copa-libertadores",
        "libertadores",
        "la-liga",
        "serie-a",
        "bundesliga",
    },
    REJECT_GOSSIP: {
        "teleshow",
        "espectaculos",
        "show",
        "shows",
        "fama",
        "famosos",
        "celebrities",
        "celebrity",
        "celebs",
        "farandula",
        "chimentos",
        "gente",
        "realities",
        "reality",
        "gran-hermano",
        "revista-hola",
        "lifeandstyle",
        "que-puedo-ver",
        "entretenimiento",
    },
    REJECT_SERVICE: {
        "horoscopo",
        "horoscopos",
        "horoscope",
        "horoscopes",
        "astrologia",
        "signos",
        "zodiaco",
        "recetas",
        "receta",
        "recipes",
        "recipe",
        "cocina",
        "gourmet",
        "buena-vida",
        "lifestyle",
        "life-style",
        "estilo-de-vida",
        "estilo",
        "bienestar",
        "wellness",
        "moda",
        "belleza",
        "fashion",
        "beauty",
        "mascotas",
        "pets",
        "loterias",
        "loterias-y-quinielas",
        "quiniela",
        "quinielas",
        "quini-6",
        "lottery",
        "clima",
        "pronostico",
        "pronostico-del-tiempo",
        "weather",
        "efemerides",
        "santoral",
        "feriados",
        "servicios",
        "tramites",
        "crucigramas",
        "crossword",
        "crosswords",
        "puzzles",
        "wordle",
        "quiz",
        "quizzes",
        "juegos",
        "viajes",
        "travel",
        "turismo",
    },
    REJECT_OPINION: {
        "opinion",
        "opinions",
        "opiniones",
        "commentisfree",
        "editorial",
        "editoriales",
        "columnas",
        "columnistas",
        "columna",
        "op-ed",
        "oped",
        "columns",
        "cartas-de-lectores",
        "letters",
    },
    REJECT_AFFILIATE_REVIEW: {
        "reviews",
        "review",
        "resenas",
        "buying-guides",
        "buyers-guide",
        "buying-guide",
        "best",
        "best-picks",
        "comparativas",
        "commerce",
        "shop",
        "store",
        "product-reviews",
    },
}

# Host-scoped sections: the segment is only noise on that host (cnbc.com/select
# is CNBC's affiliate credit-card vertical; wired.com/gallery is gear lists).
DEFAULT_NOISE_HOST_SECTIONS: Dict[str, Dict[str, str]] = {
    "cnbc.com": {"select": REJECT_AFFILIATE_REVIEW},
    "wired.com": {"gallery": REJECT_AFFILIATE_REVIEW},
}

# Harvest categories exempt from a noise class. `actividades` is *about*
# shows, restaurants, weekend plans and travel; `science` features from
# Quanta / SciAm legitimately start with "How to…".
DEFAULT_NOISE_EXEMPT_CATEGORIES: Dict[str, Set[str]] = {
    REJECT_GOSSIP: {"actividades"},
    REJECT_SERVICE: {"actividades", "science"},
}

# Exceptional sports allow-list, matched against title + summary + topic of an
# article that landed in a sports section. Same spirit as the interests:
# World Cups, Libertadores/Champions finals, national team, Olympics, Grand
# Slams, world championships. Passing the allow-list only means the LLM gets
# to judge it — the prompt still rejects league routine.
DEFAULT_EXCEPTIONAL_SPORTS_PATTERNS = [
    r"\bmundial(?:es)?\b",
    r"\bworld\s+cup\b",
    r"\bcopa\s+del\s+mundo\b",
    r"\bfinal(?:es|[ií]sima)?\s+de\s+(?:la\s+)?(?:copa\s+)?(?:libertadores|sudamericana|champions)\b",
    r"\b(?:libertadores|champions\s+league|sudamericana)\s+final\b",
    r"\bselecci[oó]n\s+argentina\b",
    r"\bscaloneta\b",
    r"\bargentina\s+national\s+team\b",
    r"\bjuegos\s+ol[ií]mpicos\b",
    r"\bolympics?\b",
    r"\bol[ií]mpic[oa]s?\b",
    r"\bgrand\s+slam\b",
    r"\bwimbledon\b",
    r"\broland\s+garros\b",
    r"\bus\s+open\b",
    r"\baustralian\s+open\b",
    r"\babierto\s+de\s+australia\b",
    r"\bcampeonato\s+(?:del\s+)?mundo\b",
    r"\bcampe[oó]n(?:a|es|as)?\s+(?:del\s+)?mundo\b",
    r"\bworld\s+championships?\b",
    r"\bworld\s+champion\b",
    r"\bcopa\s+am[eé]rica\b",
]

# Title markers of branded content, product-PR / test-drive pieces, and
# consumer deal / coupon posts. Kept high-precision: generic words like
# "review" or bare "deal" (M&A / "strikes a deal") are intentionally
# excluded so real tech/business news is not hard-dropped.
DEFAULT_ADVERTORIAL_TITLE_PATTERNS = [
    r"contenido de marca",
    r"espacio de publicidad",
    r"\bpublinota\b",
    r"\bbranded content\b",
    r"\btest[\s-]?drive\b",
    r"\bprobamos\s+(el|la|los|las)\b",
    r"\bmanejamos\s+(el|la|los|las)\b",
    # Consumer deals / coupons / promo codes — not M&A "deal".
    r"\d+\s*%\s*off\b",
    r"\d+\s*percent\s+off\b",
    r"\$\s*\d+(?:\.\d+)?\s+off\b",
    r"\bsave\s+\d+\s*%",
    r"\bsave\s+\$\s*\d+",
    r"\boff your first\b",
    r"\bpromo(?:tion)?\s*codes?\b",
    r"\breferral\s+(?:codes?|deals?|promos?|links?|bonus(?:es)?|programs?)\b",
    r"\bdiscount code\b",
    r"\bcoupon(?:s)?\b",
    r"\d+\s*%\s*(?:de\s+)?descuento",
    r"\bc[oó]digo\s+promocional\b",
    r"\bcup[oó]n(?:es)?\b",
    # "descuento en Rover" / "descuentos para" — not "tasa de descuento en 25 pb".
    r"(?<!tasa de )\bdescuento(?:s)?\s+(?:en|para)\b",
    r"\b(?:best|today'?s|this week'?s|weekend'?s|holiday|amazon)\s+deals?\b",
    r"\b(?:black friday|cyber monday|prime day|labor day)\s+deals?\b",
    r"\bgood deals?\b",
    r"\bthe verge deal\b",
    r"\bdeals?\s+(?:of the (?:day|week)|alert|roundup)\b",
    r"\bwirecutter\b",
    r"\b(?:gift|shopping|buying)\s+guide\b",
    r"\bgu[ií]a de compras\b",
    r"\blowest price we'?ve seen\b",
    r"\baffiliate\b",
    r"\b(?:2x1|3x2)\b",
    r"\bofertas?\s+del\s+(?:d[ií]a|finde|fin\s+de\s+semana)\b",
    r"\bus[áa] el c[oó]digo\b",
    r"\buse (?:code|promo)\b",
]

# Deal / sale framing WITHOUT an explicit "% off" (EN + ES). These are only
# applied when the text does not read like macro / markets / corporate
# finance (see _MACRO_CONTEXT_RE): "Bitcoin drops to $60,000" and "el dólar
# cayó a $1.200" must never match, "Sony's XM6 drops to $249" must.
DEFAULT_DEAL_PRICE_PATTERNS = [
    # EN
    r"\b(?:drops?|dropped|dropping|falls?|fell|down|slashed|discounted|marked\s+down|reduced)\s+to\s+(?:just\s+|only\s+|an?\s+(?:new\s+|record\s+)?(?:all-time\s+)?low\s+of\s+)?(?:\$|£|€|us\$|usd\s*)\s*\d",
    r"\b(?:all-time|record|new|its)\s+(?:low(?:est)?|best)\s+price\b",
    r"\b(?:hits?|reaches?|reached|at)\s+(?:an?\s+)?(?:new\s+)?(?:all-time|record)\s+low\s+(?:price\s+)?(?:of\s+)?(?:\$|£|€)\s*\d",
    r"\blowest\s+price\s+(?:ever|yet|to\s+date|of\s+the\s+year|we|on|at|since)\b",
    r"\b(?:is|are)\s+on\s+sale\b",
    r"\bon\s+sale\s+(?:for\s+(?:just\s+|only\s+)?(?:\$|£|€)\s*\d|at\s+\w|right\s+now)",
    r"\bfor\s+(?:just|only)\s+(?:\$|£|€)\s*\d",
    r"\bnow\s+(?:just\s+|only\s+)?(?:\$|£|€)\s*\d+(?:[.,]\d+)?\b",
    r"\bpre-?orders?\s+(?:are\s+)?(?:now\s+)?(?:open|live|available)\b",
    r"\bbundle\b(?=.*(?:\$|£|€)\s*\d)",
    r"\bgets?\s+(?:a\s+)?(?:rare|big|massive|huge|steep|first(?:-ever)?)\s+(?:discount|price\s+cut)\b",
    r"\bbest\s+[\w\s,'-]{0,40}?\b(?:you\s+can\s+buy|to\s+buy|under\s+(?:\$|£|€)\s*\d|for\s+the\s+money)\b",
    r"\bcheapest\s+(?:ever|price|it'?s\s+(?:ever\s+)?been|we'?ve\s+seen)\b",
    r"\bcheaper\s+than\s+ever\b",
    r"\bfree\s+(?:shipping|gift\s+card|with\s+purchase)\b",
    r"\bwith\s+(?:a\s+)?(?:\$\s*\d+\s+)?gift\s+card\b",
    r"\bgift\s+card\s+(?:deal|bonus|offer)\b",
    r"\d+\s*%\s*(?:de\s+)?(?:cash\s?back|reintegro)\b",
    r"\bcash\s?back\s+(?:offer|deal|promo)\b",
    r"\bhot\s+sale\b",
    r"\b(?:early\s+)?(?:black\s+friday|cyber\s+monday|prime\s+day)\s+(?:sale|discounts?|pricing|prices?|offers?)\b",
    # Laundered naming ("Rover expands its referral program with new discounts
    # for pet owners"): consumer-audience discounts, not trade/oil discounts.
    r"\b(?:new\s+)?discounts?\s+for\s+(?:new\s+)?(?:customers|users|members|subscribers|students|pet\s+owners|riders|shoppers|drivers|gamers|readers)\b",
    # ES
    r"\bcuotas?\s+sin\s+inter[eé]s\b",
    r"\brebajad[oa]s?\s+a\s+\$",
    r"\bliquidaci[oó]n\s+(?:de\s+)?(?:invierno|verano|temporada|stock|zapatillas|ropa|indumentaria|electro)\b",
    r"\bpromo(?:ci[oó]n)?\s+bancaria\b",
    r"\bpromos?\s+(?:con\s+)?(?:tarjeta|banco)\b",
    r"\bbeneficios?\s+con\s+(?:tu\s+|la\s+)?tarjeta\b",
    r"\bm[aá]s\s+barat[oa]s?\b(?=.*\$\s*\d)",
    r"\boferta\s+imperdible\b",
    r"\benv[ií]o\s+gratis\b",
    r"\bprecios?\s+(?:m[aá]s\s+bajos?|de\s+oferta|promocional(?:es)?)\b",
    r"\ba\s+precio\s+de\s+(?:regalo|oferta|remate)\b",
]

# Macro / markets / corporate-finance / public-policy vocabulary. When a
# title contains any of these, the deal-price patterns above are NOT
# applied: consumer deals are never about stocks, FX, oil, rates, tariffs,
# public fares or figures in millions. Erring here lets a deal reach the
# LLM (yesterday's behaviour); the reverse would kill real news.
_MACRO_CONTEXT_RE = re.compile(
    r"(?:"
    r"\b(?:stocks?|shares?|equities|nasdaq|s&p|dow|wall\s+street|bitcoin|btc|ether(?:eum)?|crypto\w*"
    r"|tokens?|oil|crude|brent|wti|barrels?|gold|silver|ounces?|yields?|bonds?|treasur(?:y|ies)"
    r"|dollar|pesos?|euro|yen|yuan|inflation|cpi|gdp|market\s+cap|valuation|per\s+share|a\s+share"
    r"|revenue|earnings|profits?|losses|tariffs?|housing|home\s+prices|rents?|wages?|salar(?:y|ies)"
    r"|minimum\s+wage|fines?|fined|penalt(?:y|ies)|settlement|lawsuit|acquires?|acquisition|merger"
    r"|funding|raises|valued|billion|million|trillion|\d\s*(?:bn|mn|m|b)\b"
    r"|gas\s+prices?|electricity|utility|fares?|subscribers|layoffs|jobs)\b"
    r"|\b(?:acci[oó]n|acciones|bolsa|merval|riesgo\s+pa[ií]s|bonos?|tasas?|d[oó]lar(?:es)?|blue|mep|ccl"
    r"|inflaci[oó]n|ipc|pbi|bcra|banco\s+central|fed|reserva\s+federal|gobierno|ministerio|ministr[oa]s?"
    r"|milei|caputo|programa|medida|ley|decreto|resoluci[oó]n|impuestos?|retenciones|aranceles?|al[ií]cuota"
    r"|subsidios?|tarifas?|jubilad[oa]s|jubilaciones|salarios?|sueldos?|paritarias?|divisas|exportaci\w+"
    r"|importaci\w+|cosecha|soja|granos|agro|petr[oó]leo|barril|oro|onza|recaudaci[oó]n|d[eé]ficit"
    r"|super[aá]vit|millones|mill[oó]n|billones|ventas|facturaci[oó]n|calificaci[oó]n|crediticia"
    r"|boleto|colectivos?|transporte|combustibles?|nafta|gasoil|luz|gas|agua|prepagas?|alquileres?|canasta)\b"
    # USD-style five-digit-plus figures ("$39,990", "$25000") are cars, real
    # estate or corporate numbers, never a gadget deal. Dot-separated
    # thousands ("$200.000") are Argentine peso consumer prices and stay.
    r"|(?:\$|£|€)\s*\d{2,3}(?:,\d{3})+"
    r"|(?:\$|£|€)\s*\d{5,}"
    r")",
    re.IGNORECASE,
)

# Service / utility journalism by title (ES + EN). Annotated as
# `Flags: service`; hard-dropped only for single-outlet clusters. Written to
# avoid legitimate analysis titles ("Cómo el BCRA financió el déficit").
DEFAULT_SERVICE_TITLE_PATTERNS = [
    # ES
    r"^\W*cu[aá]ndo\s+(?:cobro|cobran|cobra|se\s+paga|se\s+cobra|pagan|cierra|cierran|abre|abren|empieza|empiezan|termina|arranca|vence|cae|es\s+el|se\s+juega|juega)\b",
    r"^\W*a\s+qu[eé]\s+hora\b",
    r"\bcalendario\s+de\s+pagos?\b",
    r"\bcronograma\s+de\s+pagos?\b",
    r"\bfechas?\s+de\s+(?:pago|cobro)\b",
    r"\btodo\s+lo\s+que\s+(?:ten[eé]s|tienes|hay|necesit[aá]s|necesitas|deb[eé]s)\s+que\s+saber\b",
    r"\bpaso\s+a\s+paso\b",
    r"^\W*c[oó]mo\s+(?:hacer|sacar|tramitar|inscribirse|inscribirte|anotarse|anotarte|consultar|saber|ver|acceder|pedir|solicitar|cobrar|obtener|renovar|calcular|pagar|comprar|conseguir|activar|configurar|descargar|instalar|usar|evitar|elegir|preparar|aprovechar|ahorrar|invertir|viajar|llegar)\b",
    r"^\W*qu[eé]\s+(?:se\s+sabe|pasa\s+si|hacer\s+si|significa|d[ií]a|hora)\b",
    r"^\W*d[oó]nde\s+(?:votar|voto|consultar|ver|comprar|conseguir|sacar|cobrar|pagar|tramitar|queda|est[aá])\b",
    r"\bgu[ií]a\s+(?:para|completa|pr[aá]ctica|definitiva|paso)\b",
    r"\bclaves\s+para\b",
    r"\b\d+\s+claves\b",
    r"\bcu[aá]nto\s+(?:cuesta|cuestan|sale|salen|cobra|cobran|gana|ganan|hay\s+que\s+pagar)\b",
    r"\brequisitos\s+para\b",
    r"\bqui[eé]nes\s+(?:pueden|cobran|deben|no\s+pagan)\b",
    r"\bfin\s+de\s+semana\s+largo\b",
    r"^\W*(?:pr[oó]ximo\s+)?feriados?\b",
    r"\bc[oó]mo\s+(?:ver|seguir)\s+(?:en\s+vivo|online|gratis)\b",
    # EN
    r"\beverything\s+you\s+need\s+to\s+know\b",
    r"\bwhat\s+(?:you\s+need\s+)?to\s+know\b",
    r"\bexplained\b\W*$",
    r"^\W*explained:",
    r"^\W*here'?s\s+(?:how|what|why|when|where|everything)\b",
    r"^\W*how\s+to\b",
    r"^\W*\d+\s+(?:things|ways|tips|reasons|takeaways|questions)\b",
    r"\bkey\s+takeaways\b",
    r"\bat\s+a\s+glance\b",
    r"\bcheat\s+sheet\b",
    r"\bhow\s+to\s+watch\b",
    r"\bwhat\s+time\s+(?:is|does)\b",
    r"\bfaq\b",
]

# Wire-service datelines / bylines. Case-sensitive on purpose: these are
# brand strings in a fixed form ("NEW YORK, Sept. 16, 2026 /PRNewswire/ --").
# Yahoo Finance RSS is the main vector; Business Wire / GlobeNewswire come in
# through Fortune / MarketWatch republishing too.
DEFAULT_PRESS_WIRE_PATTERNS = [
    r"/PRNewswire/",
    r"\bPRNewswire\b",
    r"\bPR\s+Newswire\b",
    r"\bGLOBE\s+NEWSWIRE\b",
    r"\bGlobeNewswire\b",
    r"\(BUSINESS\s+WIRE\)",
    r"\bBUSINESS\s+WIRE\b",
    r"\bACCESSWIRE\b",
    r"\bNewsfile\s+Corp",
    r"\bEIN\s+Presswire\b",
    r"\(Marketwired\)",
    r"\bPRWeb\b",
]

# Editorial markers of paid / partner / sponsored content in the article
# body (head or tail) — HackerNoon's blogging program, Fortune/Quartz brand
# studios, generic "sponsored content" labels.
DEFAULT_SPONSORED_MARKER_PATTERNS = [
    r"\bbusiness\s+blogging\s+program\b",
    r"\bdistributed\s+as\s+a\s+(?:press\s+)?release\b",
    r"\b(?:this\s+)?(?:story|article|post|content)\s+(?:was|is)\s+(?:sponsored|paid\s+for)\b",
    r"\bsponsored\s+(?:content|post|article|story)\b",
    r"\bsponsor\s+content\b",
    r"\bpaid\s+(?:content|post|partnership|partner\s+content|promotion)\b",
    r"\bbrand\s+studio\b",
    r"\bpartner\s+content\b",
    r"\bin\s+paid\s+partnership\s+with\b",
    r"\bcontenido\s+patrocinado\b",
    r"\bnota\s+patrocinada\b",
    r"\bespacio\s+(?:publicitario|patrocinado|de\s+marca)\b",
    r"\bpublinota\b",
    r"\bcontenido\s+de\s+marca\b",
]

# Bylines that mark commerce desks or brand studios (sponsored class).
DEFAULT_COMMERCIAL_AUTHOR_PATTERNS = [
    r"\bsponsored\b",
    r"\bbrand\s+studio\b",
    r"\bpartner\s+(?:content|studio)\b",
    r"\bcommerce\b",
    r"\bdeals?\s+(?:team|editor|writer|desk)\b",
    r"\bwirecutter\b",
]

# Bylines that mark wire redistribution (press_release class).
_WIRE_AUTHOR_RE = re.compile(
    r"pr\s?newswire|globe\s?newswire|business\s+wire|accesswire|newsfile|presswire|marketwired|prweb",
    re.IGNORECASE,
)

# Affiliate disclosure boilerplate in the article body. A FLAG on its own
# (The Verge / Wired attach it to ordinary stories with product links); it
# becomes a hard drop only together with a price / review / "best X" title.
DEFAULT_AFFILIATE_DISCLOSURE_PATTERNS = [
    r"\bmay\s+earn\s+(?:an?\s+)?(?:small\s+)?(?:affiliate\s+)?commission",
    r"\bwe\s+(?:may\s+)?(?:earn|receive|get)\s+(?:a\s+)?(?:small\s+)?(?:affiliate\s+)?commission",
    r"\bearns?\s+(?:a\s+)?commission\s+(?:from|on|when|if)\b",
    r"\baffiliate\s+(?:commission|links?|partnerships?|disclosure)\b",
    r"\bindependently\s+(?:selected|chosen|reviewed|tested)\b",
    r"\bif\s+you\s+buy\s+(?:something|through|from|using)\b",
    r"\bcommission\s+(?:from|on)\s+(?:purchases|links|sales|qualifying)\b",
    r"\bganamos\s+una\s+comisi[oó]n",
    r"\bpodemos\s+(?:recibir|ganar|obtener)\s+una\s+comisi[oó]n",
    r"\benlaces?\s+de\s+afiliad[oa]s?\b",
    r"\bcomisi[oó]n\s+por\s+(?:las\s+)?(?:compras|ventas)\b",
]

DEFAULT_AFFILIATE_TITLE_PATTERNS = [
    r"(?:\$|£|€|us\$)\s*\d",
    r"\d\s*(?:€|d[oó]lares|usd)\b",
    r"\breview:",
    r"\breviewed\b",
    r"^\W*(?:the\s+)?(?:\d+\s+)?best\b",
    r"\bbest\s+[\w\s,'-]{0,40}\b(?:for|of|in)\s+20\d\d\b",
    r"\bwe\s+(?:tested|tried|reviewed)\b",
    r"\bhands[-\s]on\b",
    r"\btested\b",
    r"\bworth\s+(?:it|buying|the\s+(?:money|upgrade|price))\b",
    r"\bshould\s+you\s+buy\b",
    r"\bour\s+favou?rites?\b",
    r"\btop\s+picks\b",
    r"\blos\s+mejores\b",
    r"\bvale\s+la\s+pena\s+(?:comprar|el)\b",
    r"\bprobamos\b",
]

# Slug / path tokens that mark a deal post even when the first URL section
# is a generic vertical (e.g. /tech/rover-20-off-pet-sitting). Avoids
# matching "spin-off", "write-off", "trade-off".
_DEAL_URL_PATH_RE = re.compile(
    r"(?:"
    r"\d+-off-"
    r"|-off-\d+"
    r"|percent-off"
    r"|-coupon-"
    r"|promo-codes?"
    r"|referral-(?:code|deal)"
    r"|codigo-promocional"
    r"|-descuento-"
    r")",
    re.IGNORECASE,
)

# Shopping-only hosts. The Verge itself is mixed (real tech + deals) so it
# is not listed; Wirecutter is a deals/guides site.
_DEAL_HOST_HINTS = ("wirecutter.com",)

# Gear / commerce slugs on tech sites that mix news with shopping content.
# `best-` prefixed slugs are buying guides; kept host-scoped so a Guardian
# "best way to…" slug is untouched. `-deal-` is NOT used (M&A slugs).
_COMMERCE_HOST_SLUG_RE = re.compile(r"(?:^|/)best-[a-z0-9-]+/?$", re.IGNORECASE)
_COMMERCE_SLUG_HOSTS = (
    "wired.com",
    "theverge.com",
    "engadget.com",
    "cnet.com",
    "techradar.com",
    "tomsguide.com",
    "zdnet.com",
    "pcmag.com",
    "digitaltrends.com",
    "gizmodo.com",
)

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

_SPONSORED_TITLE_HINT_RE = re.compile(
    r"marca|publicidad|publinota|branded", re.IGNORECASE
)
_AFFILIATE_TITLE_HINT_RE = re.compile(
    r"drive|probamos|manejamos|wirecutter|guide|compras|affiliate", re.IGNORECASE
)

_CONTENT_WINDOW = 600
_SUMMARY_WINDOW = 400


def _compile(patterns: Iterable[str], flags: int = re.IGNORECASE) -> List[re.Pattern]:
    return [re.compile(p, flags) for p in patterns]


def _host_matches(host: str, rule_host: str) -> bool:
    rule_host = rule_host.lower().lstrip(".")
    return host == rule_host or host.endswith("." + rule_host)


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
    """Render optional Flags: … suffix for a selection cluster line.

    Every flag is a deterministic red flag for the selector: ``low_consequence``
    (foreign official pay), ``press_release`` (wire dateline), ``service``
    (how-to / "cuándo cobro" title), ``affiliate_disclosure`` (commerce
    boilerplate in the body), a noise-section class when only *some* articles
    sit in a blocked section, a commercial class for mixed clusters, and
    ``sports_whitelisted`` when a sports-section item passed the exceptional
    events allow-list.
    """
    flags: List[str] = []
    if sig.get("low_consequence"):
        reason = sig.get("low_consequence_reason") or "foreign domestic trivia"
        flags.append(f"low_consequence ({reason})")
    total = int(sig.get("article_count") or 0)

    def _partial(n: Any) -> str:
        try:
            n = int(n)
        except (TypeError, ValueError):
            return ""
        if total and n and n < total:
            return f" ({n}/{total} articles)"
        return ""

    if sig.get("any_press_release"):
        flags.append(REJECT_PRESS_RELEASE + _partial(sig.get("press_release_count")))
    if sig.get("any_service"):
        flags.append(REJECT_SERVICE + _partial(sig.get("service_count")))
    if sig.get("affiliate_disclosure"):
        flags.append("affiliate_disclosure")
    if sig.get("any_noise") and sig.get("any_noise_class"):
        flags.append(str(sig["any_noise_class"]) + _partial(sig.get("noise_count")))
    if sig.get("any_advertorial") and not sig.get("advertorial"):
        label = sig.get("any_advertorial_class") or REJECT_DEAL
        flags.append(str(label) + _partial(sig.get("advertorial_count")))
    if sig.get("genre_reject_class") and not sig.get("genre_hard_drop"):
        conf = normalize_confidence(sig.get("genre_confidence"))
        flags.append(f"genre={sig.get('genre') or GENRE_OTHER} ({conf:.2f})")
    if sig.get("sports_whitelisted"):
        flags.append("sports_whitelisted (exceptional-event keywords)")
    if not flags:
        return ""
    return " | Flags: " + "; ".join(flags)


def format_selection_genre(sig: Dict[str, Any]) -> str:
    """Render the optional `` | Genre: …`` segment (positive genres only)."""
    genre = normalize_genre(sig.get("genre"))
    if genre in SELECTION_LINE_GENRES:
        return f" | Genre: {genre}"
    return ""


def url_section(url: Optional[str]) -> Optional[str]:
    """Return the first meaningful path segment of a URL (its 'section').

    Skips purely numeric / date-like segments (e.g. '2026') so we get the
    semantic section when outlets prefix dates.
    """
    segs = url_path_segments(url)
    return segs[0] if segs else None


def url_path_segments(url: Optional[str]) -> List[str]:
    """All meaningful (non-empty, non-numeric) lower-cased path segments.

    `perfil.com/noticias/deportes/nota.phtml` → ['noticias', 'deportes',
    'nota.phtml']. Noise-section matching uses every segment because the
    first one is often a generic vertical (`noticias`, `news`, `story`).
    """
    if not url:
        return []
    try:
        path = urlparse(url).path
    except Exception:
        return []
    out: List[str] = []
    for seg in path.split("/"):
        seg = seg.strip().lower()
        if not seg or seg.isdigit():
            continue
        out.append(seg)
    return out


def _url_host_path(url: str) -> Tuple[str, str]:
    try:
        parsed = urlparse(url)
        return (parsed.netloc or "").lower(), parsed.path or ""
    except Exception:
        return "", ""


def advertorial_reason_from_text(
    text: Optional[str],
    title_patterns: List[re.Pattern],
    *,
    label: str = "title",
) -> str:
    """Return a reason if `text` matches a compiled advertorial pattern."""
    if not text:
        return ""
    for pat in title_patterns:
        if pat.search(text):
            return f"{label} matches /{pat.pattern}/"
    return ""


def deal_price_reason_from_text(
    text: Optional[str],
    deal_patterns: List[re.Pattern],
    *,
    label: str = "title",
) -> str:
    """Deal / sale framing without "% off", guarded by the macro-context veto."""
    if not text:
        return ""
    if _MACRO_CONTEXT_RE.search(text):
        return ""
    for pat in deal_patterns:
        if pat.search(text):
            return f"{label} matches /{pat.pattern}/ (deal)"
    return ""


def _first_match_reason(
    text: Optional[str], patterns: List[re.Pattern], *, label: str
) -> str:
    if not text:
        return ""
    for pat in patterns:
        if pat.search(text):
            return f"{label} matches /{pat.pattern}/"
    return ""


def _class_for_title_pattern(pattern: str) -> str:
    if _SPONSORED_TITLE_HINT_RE.search(pattern):
        return REJECT_SPONSORED
    if _AFFILIATE_TITLE_HINT_RE.search(pattern):
        return REJECT_AFFILIATE_REVIEW
    return REJECT_DEAL


def _class_for_advertorial_section(seg: str) -> str:
    if seg in _SPONSORED_SECTIONS:
        return REJECT_SPONSORED
    if seg in _AFFILIATE_SECTIONS:
        return REJECT_AFFILIATE_REVIEW
    return REJECT_DEAL


class SignalConfig:
    """Resolved signal config (defaults, overridable via ``config.yaml > selection``).

    Every list/dict key accepts a full replacement (``<key>``) or an additive
    override (``<key>_extra``). Unknown keys are ignored. Regexes are compiled
    case-insensitively except ``press_wire_patterns`` (brand datelines).
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}

        # Legacy keys (PR #9 / #18): advertorial sections + title patterns.
        sections = cfg.get("advertorial_sections")
        self.sections: Set[str] = (
            set(s.lower() for s in sections) if sections else set(DEFAULT_ADVERTORIAL_SECTIONS)
        )
        self.sections |= set(s.lower() for s in (cfg.get("advertorial_sections_extra") or []))
        self.title_patterns = _compile(
            self._resolve_list(cfg, "advertorial_title_patterns", DEFAULT_ADVERTORIAL_TITLE_PATTERNS)
        )

        # S2 — noise sections by class, host rules, exemptions, sports allow-list.
        noise = cfg.get("noise_sections")
        base: Dict[str, Set[str]] = (
            {str(k): set(str(s).lower() for s in v or []) for k, v in noise.items()}
            if isinstance(noise, dict)
            else {k: set(v) for k, v in DEFAULT_NOISE_SECTIONS.items()}
        )
        extra = cfg.get("noise_sections_extra") or {}
        if isinstance(extra, dict):
            for k, v in extra.items():
                base.setdefault(str(k), set()).update(str(s).lower() for s in v or [])
        self.noise_sections: Dict[str, Set[str]] = base
        self.noise_section_class: Dict[str, str] = {}
        for cls, segs in self.noise_sections.items():
            for seg in segs:
                self.noise_section_class.setdefault(seg, cls)

        host_rules = cfg.get("noise_host_sections")
        self.noise_host_sections: Dict[str, Dict[str, str]] = (
            {str(h).lower(): {str(s).lower(): str(c) for s, c in (m or {}).items()} for h, m in host_rules.items()}
            if isinstance(host_rules, dict)
            else {h: dict(m) for h, m in DEFAULT_NOISE_HOST_SECTIONS.items()}
        )

        exempt = cfg.get("noise_exempt_categories")
        self.noise_exempt_categories: Dict[str, Set[str]] = (
            {str(k): set(str(c) for c in v or []) for k, v in exempt.items()}
            if isinstance(exempt, dict)
            else {k: set(v) for k, v in DEFAULT_NOISE_EXEMPT_CATEGORIES.items()}
        )
        self.exceptional_sports_patterns = _compile(
            self._resolve_list(cfg, "exceptional_sports_patterns", DEFAULT_EXCEPTIONAL_SPORTS_PATTERNS)
        )

        # S5 — deal framing without %, service titles, wires, sponsored, affiliate.
        self.deal_price_patterns = _compile(
            self._resolve_list(cfg, "deal_price_patterns", DEFAULT_DEAL_PRICE_PATTERNS)
        )
        dpe = cfg.get("deal_price_exempt_categories")
        self.deal_price_exempt_categories: Set[str] = (
            set(str(c) for c in dpe) if dpe is not None else {"actividades"}
        )
        self.service_title_patterns = _compile(
            self._resolve_list(cfg, "service_title_patterns", DEFAULT_SERVICE_TITLE_PATTERNS)
        )
        self.press_wire_patterns = _compile(
            self._resolve_list(cfg, "press_wire_patterns", DEFAULT_PRESS_WIRE_PATTERNS), flags=0
        )
        self.sponsored_marker_patterns = _compile(
            self._resolve_list(cfg, "sponsored_marker_patterns", DEFAULT_SPONSORED_MARKER_PATTERNS)
        )
        self.commercial_author_patterns = _compile(
            self._resolve_list(cfg, "commercial_author_patterns", DEFAULT_COMMERCIAL_AUTHOR_PATTERNS)
        )
        self.affiliate_disclosure_patterns = _compile(
            self._resolve_list(cfg, "affiliate_disclosure_patterns", DEFAULT_AFFILIATE_DISCLOSURE_PATTERNS)
        )
        self.affiliate_title_patterns = _compile(
            self._resolve_list(cfg, "affiliate_title_patterns", DEFAULT_AFFILIATE_TITLE_PATTERNS)
        )

        # S4 — genre from the naming call: which genres hard-drop, and the
        # confidence the model must report for a drop (below it: flag only).
        self.genre_hard_drop: Set[str] = {
            normalize_genre(g) for g in self._resolve_list(cfg, "genre_hard_drop", DEFAULT_GENRE_HARD_DROP)
        }
        try:
            threshold = float(cfg.get("genre_drop_min_confidence", DEFAULT_GENRE_DROP_MIN_CONFIDENCE))
        except (TypeError, ValueError):
            threshold = DEFAULT_GENRE_DROP_MIN_CONFIDENCE
        self.genre_drop_min_confidence: float = max(0.0, min(1.0, threshold))

    @staticmethod
    def _resolve_list(cfg: Dict[str, Any], key: str, default: Sequence[str]) -> List[str]:
        base = cfg.get(key)
        out = [str(p) for p in base] if base else list(default)
        out.extend(str(p) for p in (cfg.get(f"{key}_extra") or []))
        return out

    def is_exempt(self, reject_class: str, category: Optional[str]) -> bool:
        if not category:
            return False
        return category in self.noise_exempt_categories.get(reject_class, set())


_DEFAULT_CONFIG: Optional[SignalConfig] = None


def default_signal_config() -> SignalConfig:
    global _DEFAULT_CONFIG
    if _DEFAULT_CONFIG is None:
        _DEFAULT_CONFIG = SignalConfig()
    return _DEFAULT_CONFIG


@dataclass
class ArticleVerdict:
    """Deterministic per-article verdict, one field per signal family."""

    commercial_class: Optional[str] = None  # deal | affiliate_review | sponsored
    commercial_reason: str = ""
    noise_class: Optional[str] = None  # sports_routine | gossip | service | opinion | affiliate_review
    noise_reason: str = ""
    press_wire: bool = False
    press_reason: str = ""
    service: bool = False  # title-based service journalism
    service_reason: str = ""
    affiliate_disclosure: bool = False
    sports_whitelisted: bool = False

    @property
    def hard_reject_class(self) -> Optional[str]:
        if self.commercial_class:
            return self.commercial_class
        if self.noise_class:
            return self.noise_class
        if self.press_wire:
            return REJECT_PRESS_RELEASE
        return None

    @property
    def hard_reject_reason(self) -> str:
        if self.commercial_class:
            return self.commercial_reason
        if self.noise_class:
            return self.noise_reason
        if self.press_wire:
            return self.press_reason
        return ""


@dataclass
class GenreVerdict:
    """What the naming model's genre means for one cluster.

    ``reject_class`` is set for any negative genre that is not exempt for
    the cluster's category (it fails the strict min-fill bar and is shown as
    ``Flags: genre=…``). ``hard_drop`` additionally requires the genre to be
    in ``SignalConfig.genre_hard_drop`` and the confidence to reach
    ``genre_drop_min_confidence``, and is lifted for exceptional sports and
    for press releases carried by two or more outlets.
    """

    genre: str = GENRE_OTHER
    confidence: float = 0.0
    reject_class: Optional[str] = None
    hard_drop: bool = False
    reason: str = ""
    primary: bool = False
    sports_whitelisted: bool = False


def genre_verdict(
    genre: Any,
    confidence: Any,
    cfg: Optional[SignalConfig] = None,
    *,
    category: Optional[str] = None,
    source_count: int = 0,
    exceptional_sport: bool = False,
) -> GenreVerdict:
    """Translate a (genre, confidence) pair from the naming call into a verdict."""
    cfg = cfg or default_signal_config()
    g = normalize_genre(genre)
    conf = normalize_confidence(confidence)
    v = GenreVerdict(genre=g, confidence=conf, primary=g in PRIMARY_GENRES)
    cls = GENRE_REJECT_CLASS.get(g)
    if cls is None:
        return v
    if cfg.is_exempt(cls, category):
        v.reason = f"genre={g} exempt in {category}"
        return v
    if g == GENRE_DEAL and category and category in cfg.deal_price_exempt_categories:
        v.reason = f"genre={g} exempt in {category}"
        return v
    if g == GENRE_SPORTS and exceptional_sport:
        v.sports_whitelisted = True
        v.reason = "genre=sports, exceptional-event keywords"
        return v

    v.reject_class = cls
    v.reason = f"genre={g} ({conf:.2f})"
    confident = conf >= cfg.genre_drop_min_confidence
    v.hard_drop = g in cfg.genre_hard_drop and confident
    if g == GENRE_PRESS_RELEASE and source_count >= 2:
        v.hard_drop = False
        v.reason += f", {source_count} outlets"
    elif not confident and g in cfg.genre_hard_drop:
        v.reason += f", below {cfg.genre_drop_min_confidence:.2f}"
    return v


def _content_windows(article: Dict[str, Any]) -> str:
    """Head + tail of content_full where disclosures and wire datelines live."""
    body = article.get("content_full") or ""
    if not body:
        return ""
    if len(body) <= 2 * _CONTENT_WINDOW:
        return body
    return body[:_CONTENT_WINDOW] + "\n…\n" + body[-_CONTENT_WINDOW:]


def classify_commercial(
    article: Dict[str, Any],
    cfg: Optional[SignalConfig] = None,
    *,
    sections: Optional[Set[str]] = None,
    title_patterns: Optional[List[re.Pattern]] = None,
) -> Tuple[Optional[str], str]:
    """Return (reject_class, reason) for the commercial family, else (None, "").

    Checks, in order: advertorial URL sections (any segment), shopping-only
    hosts, deal slugs, gear-site `best-` slugs, title patterns, deal-price
    framing (macro-guarded), the summary snippet, sponsored body/byline
    markers, and affiliate disclosure combined with a price/review title.
    """
    cfg = cfg or default_signal_config()
    sections = cfg.sections if sections is None else sections
    title_patterns = cfg.title_patterns if title_patterns is None else title_patterns

    url = article.get("url") or ""
    category = (article.get("category") or "").strip() or None
    for seg in url_path_segments(url):
        if seg in sections:
            return _class_for_advertorial_section(seg), f"section '{seg}'"
    host, path = _url_host_path(url)
    if any(hint in host for hint in _DEAL_HOST_HINTS):
        return REJECT_AFFILIATE_REVIEW, f"host '{host}'"
    if path and _DEAL_URL_PATH_RE.search(path):
        return REJECT_DEAL, "url deal slug"
    if path and any(_host_matches(host, h) for h in _COMMERCE_SLUG_HOSTS) and _COMMERCE_HOST_SLUG_RE.search(path):
        return REJECT_AFFILIATE_REVIEW, f"url buying-guide slug on {host}"

    title = article.get("title") or ""
    for pat in title_patterns:
        if pat.search(title):
            return _class_for_title_pattern(pat.pattern), f"title matches /{pat.pattern}/"
    deal_exempt = category in cfg.deal_price_exempt_categories if category else False
    if not deal_exempt:
        reason = deal_price_reason_from_text(title, cfg.deal_price_patterns, label="title")
        if reason:
            return REJECT_DEAL, reason

    snippet = (article.get("summary") or "")[:240]
    for pat in title_patterns:
        if pat.search(snippet):
            return _class_for_title_pattern(pat.pattern), f"summary matches /{pat.pattern}/"
    if not deal_exempt:
        reason = deal_price_reason_from_text(snippet, cfg.deal_price_patterns, label="summary")
        if reason:
            return REJECT_DEAL, reason

    author = article.get("author") or ""
    reason = _first_match_reason(author, cfg.commercial_author_patterns, label="author")
    if reason:
        return REJECT_SPONSORED, reason
    body = _content_windows(article)
    reason = _first_match_reason(body, cfg.sponsored_marker_patterns, label="content")
    if reason:
        return REJECT_SPONSORED, reason

    if has_affiliate_disclosure(article, cfg):
        reason = _first_match_reason(title, cfg.affiliate_title_patterns, label="title")
        if reason:
            return REJECT_AFFILIATE_REVIEW, f"affiliate disclosure + {reason}"
    return None, ""


def has_affiliate_disclosure(article: Dict[str, Any], cfg: Optional[SignalConfig] = None) -> bool:
    cfg = cfg or default_signal_config()
    body = _content_windows(article)
    if not body:
        return False
    return any(p.search(body) for p in cfg.affiliate_disclosure_patterns)


def is_press_wire(article: Dict[str, Any], cfg: Optional[SignalConfig] = None) -> Tuple[bool, str]:
    """Wire dateline / byline in summary, body head or author."""
    cfg = cfg or default_signal_config()
    summary = (article.get("summary") or "")[:_SUMMARY_WINDOW]
    body = (article.get("content_full") or "")[:_CONTENT_WINDOW]
    author = article.get("author") or ""
    for label, text in (("summary", summary), ("content", body), ("author", author)):
        if not text:
            continue
        for pat in cfg.press_wire_patterns:
            if pat.search(text):
                return True, f"{label} matches /{pat.pattern}/ (press_release)"
    if author and _WIRE_AUTHOR_RE.search(author):
        return True, f"author '{author.strip()[:40]}' is a wire byline (press_release)"
    return False, ""


def is_exceptional_sport(*texts: str, cfg: Optional[SignalConfig] = None) -> bool:
    cfg = cfg or default_signal_config()
    blob = " ".join(t for t in texts if t)
    if not blob:
        return False
    return any(p.search(blob) for p in cfg.exceptional_sports_patterns)


def classify_noise_section(
    article: Dict[str, Any],
    cfg: Optional[SignalConfig] = None,
    topic_summary: str = "",
) -> Tuple[Optional[str], str, bool]:
    """Return (reject_class, reason, sports_whitelisted) from the URL sections.

    Every path segment is checked against host-scoped rules first, then the
    global class lists. Category exemptions skip a class; sports hits pass
    when title/summary/topic name an exceptional event.
    """
    cfg = cfg or default_signal_config()
    url = article.get("url") or ""
    segments = url_path_segments(url)
    if not segments:
        return None, "", False
    host, _ = _url_host_path(url)
    category = (article.get("category") or "").strip() or None
    whitelisted = False
    for seg in segments:
        cls: Optional[str] = None
        for rule_host, mapping in cfg.noise_host_sections.items():
            if _host_matches(host, rule_host) and seg in mapping:
                cls = mapping[seg]
                break
        if cls is None:
            cls = cfg.noise_section_class.get(seg)
        if cls is None:
            continue
        if cfg.is_exempt(cls, category):
            continue
        if cls == REJECT_SPORTS_ROUTINE and is_exceptional_sport(
            article.get("title") or "",
            (article.get("summary") or "")[:240],
            topic_summary or "",
            cfg=cfg,
        ):
            whitelisted = True
            continue
        return cls, f"section '{seg}' ({cls})", whitelisted
    return None, "", whitelisted


def service_reason_from_text(
    text: Optional[str], cfg: Optional[SignalConfig] = None, *, label: str = "title"
) -> str:
    cfg = cfg or default_signal_config()
    if not text:
        return ""
    for pat in cfg.service_title_patterns:
        if pat.search(text):
            return f"{label} matches /{pat.pattern}/ (service)"
    return ""


def classify_article(
    article: Dict[str, Any],
    cfg: Optional[SignalConfig] = None,
    topic_summary: str = "",
) -> ArticleVerdict:
    """Run every deterministic signal on one article."""
    cfg = cfg or default_signal_config()
    v = ArticleVerdict()
    v.commercial_class, v.commercial_reason = classify_commercial(article, cfg)
    v.noise_class, v.noise_reason, v.sports_whitelisted = classify_noise_section(
        article, cfg, topic_summary
    )
    v.press_wire, v.press_reason = is_press_wire(article, cfg)
    category = (article.get("category") or "").strip() or None
    if not cfg.is_exempt(REJECT_SERVICE, category):
        v.service_reason = service_reason_from_text(article.get("title") or "", cfg)
        v.service = bool(v.service_reason)
    v.affiliate_disclosure = has_affiliate_disclosure(article, cfg)
    return v


def is_advertorial(
    article: Dict[str, Any],
    sections: set,
    title_patterns: List[re.Pattern],
    *,
    config: Optional[SignalConfig] = None,
) -> Tuple[bool, str]:
    """Return (is_advertorial, reason) for a single article.

    Commercial family only (deal / affiliate_review / sponsored): URL
    sections, shopping-only hosts, deal-like slugs, title and summary
    patterns, deal-price framing, sponsored markers, affiliate disclosure
    with a price/review title. Noise sections (sports, gossip, opinion…) and
    press wires are separate signals — see `classify_article`.
    """
    cls, reason = classify_commercial(
        article, config, sections=set(sections), title_patterns=list(title_patterns)
    )
    return cls is not None, reason


def commercial_reason_from_text(
    text: Optional[str],
    cfg: Optional[SignalConfig] = None,
    *,
    label: str = "title",
    category: Optional[str] = None,
) -> str:
    """Title-pattern OR deal-price match on free text (topic summaries).

    ``category`` applies the same deal-price exemption as per-article checks
    (``actividades`` talks about tickets "on sale" legitimately).
    """
    cfg = cfg or default_signal_config()
    reason = advertorial_reason_from_text(text, cfg.title_patterns, label=label)
    if reason:
        return reason
    if category and category in cfg.deal_price_exempt_categories:
        return ""
    return deal_price_reason_from_text(text, cfg.deal_price_patterns, label=label)


def _majority_category(arts: Sequence[Dict[str, Any]]) -> Optional[str]:
    counts: Dict[str, int] = {}
    for a in arts:
        cat = (a.get("category") or "").strip()
        if cat:
            counts[cat] = counts.get(cat, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def cluster_signals(
    article_ids: Iterable[int],
    by_id: Dict[int, Dict[str, Any]],
    config: SignalConfig,
    topic_summary: str = "",
    genre: Any = None,
    genre_confidence: Any = None,
) -> Dict[str, Any]:
    """Compute provenance + reject + consequence signals for one cluster.

    Hard drop (``hard_drop``) happens only when *every* article in the
    cluster is rejected by a deterministic rule (commercial, noise section
    or press wire) — so a genuine story that merely got grouped with a stray
    promo item is not dropped from the LLM prompt — or when every article is
    a service title and the cluster has a single outlet, or when the naming
    model's ``genre`` is a confident hard-drop genre (see ``genre_verdict``).
    ``advertorial`` keeps the legacy meaning (every article commercial).

    ``fill_reject`` is the strict min-fill bar: true if *any* article, the
    topic summary or the genre trips *any* signal (including annotation-only
    ones such as ``affiliate_disclosure``, ``service``, ``low_consequence``
    and a low-confidence negative genre). Category floors are never padded
    with a cluster that has a red flag.

    `low_consequence` is an annotation, not a hard drop: the selector prompt
    treats it as a red flag for foreign domestic trivia.
    """
    arts = [by_id[i] for i in article_ids if i in by_id]
    sources = sorted({(a.get("source") or "").strip() for a in arts if a.get("source")})
    sections = sorted({s for s in (url_section(a.get("url")) for a in arts) if s})
    source_count = len(sources)
    article_count = len(arts)
    category = _majority_category(arts)

    verdicts = [classify_article(a, config, topic_summary) for a in arts]

    genre_norm = normalize_genre(genre)
    exceptional = False
    if genre_norm == GENRE_SPORTS:
        sport_texts = [topic_summary]
        for a in arts:
            sport_texts.append(a.get("title") or "")
            sport_texts.append((a.get("summary") or "")[:240])
        exceptional = is_exceptional_sport(*sport_texts, cfg=config)
    gv = genre_verdict(
        genre_norm,
        genre_confidence,
        config,
        category=category,
        source_count=source_count,
        exceptional_sport=exceptional,
    )

    adv_flags = [(v.commercial_class is not None, v.commercial_reason) for v in verdicts]
    all_adv = bool(arts) and all(ok for ok, _ in adv_flags)
    any_adv = any(ok for ok, _ in adv_flags)
    topic_adv = commercial_reason_from_text(
        topic_summary, config, label="topic", category=category
    )
    adv_reason = next((r for ok, r in adv_flags if ok), "") if all_adv else ""
    any_adv_reason = next((r for ok, r in adv_flags if ok), "") or topic_adv
    any_adv_class = next((v.commercial_class for v in verdicts if v.commercial_class), None)
    if any_adv_class is None and topic_adv:
        any_adv_class = REJECT_DEAL

    noise_hits = [v for v in verdicts if v.noise_class]
    all_noise = bool(arts) and len(noise_hits) == len(verdicts)
    any_noise = bool(noise_hits)
    noise_class = noise_hits[0].noise_class if noise_hits else None
    noise_reason = noise_hits[0].noise_reason if noise_hits else ""
    sports_whitelisted = (
        any(v.sports_whitelisted for v in verdicts) or gv.sports_whitelisted
    ) and not any_noise

    wire_hits = [v for v in verdicts if v.press_wire]
    all_wire = bool(arts) and len(wire_hits) == len(verdicts)
    any_wire = bool(wire_hits)
    wire_reason = wire_hits[0].press_reason if wire_hits else ""

    topic_service = (
        ""
        if config.is_exempt(REJECT_SERVICE, category)
        else service_reason_from_text(topic_summary, config, label="topic")
    )
    service_hits = [v for v in verdicts if v.service]
    all_service = bool(arts) and len(service_hits) == len(verdicts)
    any_service = bool(service_hits) or bool(topic_service)
    service_reason = service_hits[0].service_reason if service_hits else topic_service

    affiliate_any = any(v.affiliate_disclosure for v in verdicts)

    trivia_texts = [topic_summary]
    for a in arts:
        trivia_texts.append(a.get("title") or "")
        trivia_texts.append((a.get("summary") or "")[:240])
    low, low_reason = is_low_consequence_foreign_trivia(*trivia_texts)

    hard_all = bool(arts) and all(v.hard_reject_class for v in verdicts)
    service_drop = all_service and source_count <= 1
    hard_drop = hard_all or service_drop or gv.hard_drop
    if hard_all:
        first = next(v for v in verdicts if v.hard_reject_class)
        reject_class: Optional[str] = first.hard_reject_class
        hard_drop_reason = first.hard_reject_reason
    elif service_drop:
        reject_class = REJECT_SERVICE
        hard_drop_reason = f"{service_reason}; single outlet"
    elif gv.hard_drop:
        reject_class = gv.reject_class
        hard_drop_reason = gv.reason
    else:
        reject_class = None
        hard_drop_reason = ""

    fill_checks: List[Tuple[bool, Optional[str], str]] = [
        (hard_drop, reject_class, hard_drop_reason),
        (any_adv or bool(topic_adv), any_adv_class, any_adv_reason),
        (any_noise, noise_class, noise_reason),
        (any_wire, REJECT_PRESS_RELEASE, wire_reason),
        (any_service, REJECT_SERVICE, service_reason),
        (affiliate_any, REJECT_AFFILIATE_REVIEW, "affiliate disclosure in body"),
        (gv.reject_class is not None, gv.reject_class, gv.reason),
        (low, REJECT_FOREIGN_TRIVIA, low_reason),
    ]
    fill_reject = any(ok for ok, _, _ in fill_checks)
    fill_hit = next(((cls, r) for ok, cls, r in fill_checks if ok and r), (None, ""))
    fill_reject_class, fill_reject_reason = fill_hit

    return {
        "sources": sources,
        "source_count": source_count,
        "article_count": article_count,
        "sections": sections,
        # Legacy commercial-only signals (deal / affiliate / sponsored).
        "advertorial": all_adv,
        "advertorial_reason": adv_reason,
        # Stricter leftover signal: one Wired promo in a mixed cluster
        # (or a deal-framed topic summary) must not pad a category min.
        "any_advertorial": bool(any_adv or topic_adv),
        "any_advertorial_reason": any_adv_reason if (any_adv or topic_adv) else "",
        "any_advertorial_class": any_adv_class if (any_adv or topic_adv) else None,
        "advertorial_count": sum(1 for ok, _ in adv_flags if ok),
        # S2 — noise URL sections (sports / gossip / service / opinion / affiliate).
        "noise": all_noise,
        "noise_class": noise_class if all_noise else None,
        "noise_reason": noise_reason if all_noise else "",
        "any_noise": any_noise,
        "any_noise_class": noise_class,
        "any_noise_reason": noise_reason,
        "noise_count": len(noise_hits),
        "sports_whitelisted": sports_whitelisted,
        # S5 — wires, service titles, affiliate disclosure.
        "press_release": all_wire,
        "any_press_release": any_wire,
        "press_release_reason": wire_reason,
        "press_release_count": len(wire_hits),
        "service": all_service,
        "any_service": any_service,
        "service_reason": service_reason,
        "service_count": len(service_hits),
        "affiliate_disclosure": affiliate_any,
        # S4 — genre from the naming call.
        "genre": gv.genre,
        "genre_confidence": gv.confidence,
        "genre_reject_class": gv.reject_class,
        "genre_hard_drop": gv.hard_drop,
        "genre_reason": gv.reason,
        "genre_primary": gv.primary,
        # Aggregates consumed by the prompt builder and the min-fill bar.
        "hard_drop": hard_drop,
        "hard_drop_reason": hard_drop_reason,
        "reject_class": reject_class,
        "fill_reject": fill_reject,
        "fill_reject_class": fill_reject_class,
        "fill_reject_reason": fill_reject_reason,
        "low_consequence": low,
        "low_consequence_reason": low_reason,
    }
