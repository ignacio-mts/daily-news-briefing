"""Unit tests for selection interests, prompts, and low-consequence signals."""

import yaml

from src.core.llm_cluster_maker import (
    SELECTION_SYSTEM_PROMPT,
    SELECTION_USER_PROMPT,
    NewsCluster,
    iter_selection_cluster_lines,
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
    assert "Multi-source consensus" in combined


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
