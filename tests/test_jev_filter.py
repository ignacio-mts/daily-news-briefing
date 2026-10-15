"""Jev closed-ended filter. The TypeSafe client is always mocked — no live API."""

import logging
from datetime import date

import numpy as np
import pytest

from src.core.daily_quote import DailyQuote, select_daily_quote
from src.core.history import cosine_similarity_matrix
from src.core.jev_filter import (
    DESTRUCTIVE_NOUL,
    DUPLICATE_AMBIGUOUS_BAND,
    PINNED_JEV_MODEL,
    QUOTE_QUESTION_KEY,
    REVERSIBLE_CONFIDENCE,
    STORY_QUESTION_KEYS,
    JevSession,
    StoryJudgement,
    annotate_clusters,
    apply_story_judgement,
    ask_same_events,
    classify_story,
    duplicate_confirmed,
    open_jev_session,
    quote_blocked_by_jev,
    story_state,
)
from src.core.llm_cluster_maker import NewsCluster, SelectedStory, iter_selection_cluster_lines
from src.core.selection_limits import SelectionLimits, enforce_selection


class _Ans:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _Usage:
    input_tokens = 20
    output_tokens = 5


class _Response:
    def __init__(self, choices, nouls, model=PINNED_JEV_MODEL):
        self.model = model
        self.usage = _Usage()
        self.choices = choices
        self.nouls = nouls


class FakeClient:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []
        self.closed = False

    def system_one(self, *, state, questions, model):
        self.calls.append({"state": state, "questions": questions, "model": model})
        return self.responder(state, questions, model)

    def close(self):
        self.closed = True


def _cluster(cid="0001", topic="Rover offers 20% off pet sitting", genre="news", conf=0.7):
    return NewsCluster(
        id=cid,
        topic_summary=topic,
        article_ids=[1],
        genre=genre,
        genre_confidence=conf,
    )


def _article(**extra):
    base = {
        "temp_id": 1,
        "category": "technology",
        "title": "Get 20% off Rover pet sitting this week",
        "summary": "Promo code ROVER20 for new customers.",
        "source": "The Verge",
        "url": "https://www.theverge.com/2026/09/16/good-deals/rover",
        "content_full": "FULL BODY SHOULD NOT BE SENT " * 50,
        "published": "2026-09-16",
    }
    base.update(extra)
    return base


def _unit(*coords):
    vec = np.asarray(coords, dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-10)


def _story(cid, category):
    return SelectedStory(cluster_id=cid, category=category, reason="test")


def test_story_state_keeps_only_relevant_fields():
    state = story_state(_cluster(), {1: _article()})
    blob = str(state)
    assert "FULL BODY" not in blob
    assert "2026-09-16" not in blob
    assert "https://" not in blob
    assert state["articles"][0]["title"].startswith("Get 20%")
    assert "good-deals" in state["articles"][0]["sections"]
    assert "content_full" not in state["articles"][0]
    assert "published" not in state["articles"][0]
    assert "url" not in state["articles"][0]


def test_classify_batches_every_question_into_one_call(caplog):
    client = FakeClient(
        lambda state, questions, model: _Response(
            choices={
                "section": _Ans(choice="technology", confidence=0.42),
                "genre": _Ans(choice="news", confidence=0.40),
            },
            nouls={
                "is_consumer_deal": _Ans(noul=0.2),
                "is_lifestyle_noise": _Ans(noul=0.1),
            },
        )
    )
    session = JevSession(client, PINNED_JEV_MODEL)
    cluster = _cluster(genre="paper", conf=0.8)
    with caplog.at_level(logging.INFO, logger="news_briefing"):
        judgement = classify_story(
            session,
            cluster,
            {1: _article()},
            {"technology": "product news", "world_news": "international"},
        )
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == PINNED_JEV_MODEL
    assert tuple(call["questions"]) == STORY_QUESTION_KEYS
    kinds = {key: type(q).__name__ for key, q in call["questions"].items()}
    assert kinds["section"] == "Choice"
    assert kinds["genre"] == "Choice"
    assert kinds["is_consumer_deal"] == "Noul"
    assert kinds["is_lifestyle_noise"] == "Noul"
    assert "FULL BODY" not in str(call["state"])
    assert judgement is not None
    assert judgement.section_confidence < REVERSIBLE_CONFIDENCE
    apply_story_judgement(cluster, judgement, [_article()])
    assert cluster.genre == "paper"
    assert cluster.section_hint == ""
    assert cluster.jev_reject == ""
    assert cluster.jev_model == PINNED_JEV_MODEL
    assert "model=jev-1.13.0" in caplog.text
    assert "input_tokens=20" in caplog.text
    assert "output_tokens=5" in caplog.text


def test_destructive_deal_noul_overrides_a_news_genre():
    article = _article(
        title="Rover pet sitting update",
        summary="A short note about the company.",
        url="https://www.theverge.com/tech/rover-update",
    )
    cluster = _cluster(genre="news", conf=0.95)
    apply_story_judgement(
        cluster,
        StoryJudgement(
            model=PINNED_JEV_MODEL,
            section="technology",
            section_confidence=0.7,
            genre="news",
            genre_confidence=0.95,
            deal_noul=0.91,
            lifestyle_noul=0.1,
        ),
        [article],
    )
    assert cluster.section_hint == "technology"
    assert cluster.jev_reject == "deal"
    assert cluster.jev_reject_score >= DESTRUCTIVE_NOUL
    assert cluster.genre == "deal"
    lines, dropped = iter_selection_cluster_lines([cluster], articles_by_id={1: article})
    assert dropped == 1
    assert lines == []


def test_section_below_reversible_bar_keeps_the_harvest_label():
    cluster = NewsCluster(
        id="0008",
        topic_summary="A cyber incident",
        article_ids=[1],
        section_hint="ciberseguridad",
        section_confidence=0.4,
    )
    out = enforce_selection(
        [_story("0008", "world_news")],
        [cluster],
        limits=SelectionLimits(min_per_category=0, max_per_category=4, global_max=4, category_order=["world_news"]),
        articles_by_id={1: _article(category="world_news", title="Breach", url="https://www.bbc.com/news/breach")},
    )
    assert out[0].category == "world_news"


def test_confident_section_overrides_the_harvest_label():
    cluster = NewsCluster(
        id="0008",
        topic_summary="A cyber incident",
        article_ids=[1],
        section_hint="ciberseguridad",
        section_confidence=0.66,
    )
    out = enforce_selection(
        [_story("0008", "world_news")],
        [cluster],
        limits=SelectionLimits(
            min_per_category=0,
            max_per_category=4,
            global_max=4,
            category_order=["ciberseguridad", "world_news"],
        ),
        articles_by_id={1: _article(category="world_news", title="Breach", url="https://www.bbc.com/news/breach")},
    )
    assert out[0].category == "ciberseguridad"


def test_exceptional_sport_is_not_a_lifestyle_drop():
    cluster = _cluster(topic="Argentina campeón del mundial", genre="sports", conf=0.9)
    apply_story_judgement(
        cluster,
        StoryJudgement(
            model=PINNED_JEV_MODEL,
            genre="sports",
            genre_confidence=0.9,
            lifestyle_noul=0.95,
            deal_noul=0.0,
        ),
        [_article(title="Argentina campeón del mundial", category="world_news")],
    )
    assert cluster.jev_reject == ""


def test_actividades_deal_exemption_stays_in_code():
    cluster = _cluster(topic="Entradas para el recital", genre="event", conf=0.8)
    apply_story_judgement(
        cluster,
        StoryJudgement(
            model=PINNED_JEV_MODEL,
            genre="event",
            genre_confidence=0.8,
            deal_noul=0.96,
            lifestyle_noul=0.1,
        ),
        [_article(category="actividades", title="Entradas a la venta para el recital")],
    )
    assert cluster.jev_reject == ""


def test_actividades_lifestyle_gossip_is_exempt():
    cluster = _cluster(topic="Estreno de una obra", genre="event", conf=0.9)
    apply_story_judgement(
        cluster,
        StoryJudgement(
            model=PINNED_JEV_MODEL,
            genre="event",
            genre_confidence=0.9,
            lifestyle_noul=0.95,
        ),
        [_article(category="actividades", title="Estreno teatral en el San Martín")],
    )
    assert cluster.jev_reject == ""


def test_failed_call_leaves_the_cluster_unchanged():
    def boom(state, questions, model):
        raise RuntimeError("upstream down")

    session = JevSession(FakeClient(boom), PINNED_JEV_MODEL)
    cluster = _cluster(genre="paper", conf=0.8)
    assert classify_story(session, cluster, {1: _article()}, {"technology": "tech"}) is None
    annotate_clusters([cluster], {1: _article()}, session=session, categories={"technology": "tech"})
    assert cluster.genre == "paper"
    assert cluster.jev_model == ""
    assert cluster.jev_reject == ""


def test_missing_key_does_not_construct_a_client(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    def boom(*args, **kwargs):
        raise AssertionError("TypeSafeClient should not be constructed")

    import typesafe_sdk

    monkeypatch.setattr(typesafe_sdk, "TypeSafeClient", boom)
    assert open_jev_session() is None


def test_open_session_pins_the_model_and_reads_the_key(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key-not-live")
    monkeypatch.delenv("JEV_MODEL", raising=False)
    created = {}

    class _Client:
        def __init__(self, *, api_key=None, model=None, **kwargs):
            created["api_key"] = api_key
            created["model"] = model

        def close(self):
            created["closed"] = True

    import typesafe_sdk

    monkeypatch.setattr(typesafe_sdk, "TypeSafeClient", _Client)
    session = open_jev_session()
    assert session is not None
    assert created["api_key"] == "test-key-not-live"
    assert created["model"] == PINNED_JEV_MODEL
    session.close()
    assert created["closed"] is True

    monkeypatch.setenv("JEV_MODEL", "jev-latest")
    open_jev_session()
    assert created["model"] == "jev-latest"


def test_same_event_questions_share_one_call():
    client = FakeClient(
        lambda state, questions, model: _Response(
            choices={},
            nouls={name: _Ans(noul=0.9) for name in questions},
        )
    )
    session = JevSession(client, PINNED_JEV_MODEL)
    anchor = _cluster("W", topic="Model hit an Australian site")
    left = NewsCluster(id="C", topic_summary="Model breached an Australian org", article_ids=[2])
    right = NewsCluster(id="T", topic_summary="Unrelated French election", article_ids=[3])
    articles = {
        1: _article(),
        2: _article(title="Breach", url="https://krebsonsecurity.com/breach"),
        3: _article(title="Election", url="https://www.bbc.com/news/france"),
    }
    scores = ask_same_events(session, anchor, [left, right], articles)
    assert len(client.calls) == 1
    assert set(client.calls[0]["questions"]) == {"same_as_C", "same_as_T"}
    assert "anchor" in client.calls[0]["state"]
    assert "content_full" not in str(client.calls[0]["state"])
    assert scores["C"] == pytest.approx(0.9)
    assert scores["T"] == pytest.approx(0.9)


def test_duplicate_band_is_code_for_clear_cosine_and_jev_inside_the_band():
    assert duplicate_confirmed(0.9, 0.75, None)
    assert not duplicate_confirmed(0.5, 0.75, 0.99)
    assert duplicate_confirmed(0.70, 0.75, 0.9)
    assert not duplicate_confirmed(0.70, 0.75, 0.4)
    assert not duplicate_confirmed(0.70, 0.75, None)

    incident = _unit(1, 0, 0)
    other = _unit(0, 1, 0)
    calls = []

    def scores(anchor, ids):
        calls.append((anchor, list(ids)))
        return {cid: 0.99 for cid in ids}

    limits = SelectionLimits(
        min_per_category=0,
        max_per_category=4,
        global_max=10,
        category_order=["ciberseguridad", "world_news"],
        cross_section_similarity_threshold=0.75,
    )
    clusters = [
        NewsCluster(id="W", topic_summary="OpenAI model hit an Australian site", article_ids=[1]),
        NewsCluster(id="C", topic_summary="OpenAI model breached an Australian org", article_ids=[2]),
    ]
    articles = {
        1: _article(category="world_news", title="Hit", url="https://www.bbc.com/news/x"),
        2: _article(category="ciberseguridad", title="Breach", url="https://krebsonsecurity.com/x"),
    }
    selected = [_story("W", "world_news"), _story("C", "ciberseguridad")]
    out = enforce_selection(
        selected,
        clusters,
        limits=limits,
        articles_by_id=articles,
        embeddings={"W": incident, "C": incident.copy()},
        same_event_scores=scores,
    )
    assert calls == []
    assert {s.cluster_id for s in out} == {"C"}

    band = _unit(0.70, (1 - 0.70**2) ** 0.5, 0)
    sim = float(cosine_similarity_matrix(incident.reshape(1, -1), band.reshape(1, -1))[0, 0])
    assert 0.75 - DUPLICATE_AMBIGUOUS_BAND <= sim < 0.75
    calls.clear()
    kept = enforce_selection(
        selected,
        clusters,
        limits=limits,
        articles_by_id=articles,
        embeddings={"W": incident, "C": band},
        same_event_scores=scores,
    )
    assert len(calls) == 1
    assert {s.cluster_id for s in kept} == {"C"}

    calls.clear()

    def unsure(anchor, ids):
        calls.append((anchor, list(ids)))
        return {cid: 0.2 for cid in ids}

    both = enforce_selection(
        selected,
        clusters,
        limits=limits,
        articles_by_id=articles,
        embeddings={"W": incident, "C": band},
        same_event_scores=unsure,
    )
    assert {s.cluster_id for s in both} == {"W", "C"}


def test_quote_eligibility_ignores_dates_and_fails_open():
    quotes = (
        DailyQuote("a", "First line.", "Author A", "Book of Life, 1901"),
        DailyQuote("b", "Second line.", "Author B", "Essays"),
    )
    seen = []

    def blocked(quote):
        seen.append(quote.id)
        return quote.id == "a"

    on = date(2026, 10, 15)
    chosen = select_daily_quote(on, [], quotes=quotes, blocked=blocked)
    assert chosen.id == "b"
    assert seen == ["a", "b"]

    client = FakeClient(
        lambda state, questions, model: _Response(
            choices={},
            nouls={QUOTE_QUESTION_KEY: _Ans(noul=0.95)},
        )
    )
    session = JevSession(client, PINNED_JEV_MODEL)
    assert quote_blocked_by_jev(session, quotes[0]) is True
    state = client.calls[0]["state"]
    assert set(state) == {"text", "author"}
    assert "1901" not in str(state)
    assert "Book of Life" not in str(state)
    assert set(client.calls[0]["questions"]) == {QUOTE_QUESTION_KEY}

    def down(state, questions, model):
        raise TimeoutError("nope")

    assert quote_blocked_by_jev(JevSession(FakeClient(down), PINNED_JEV_MODEL), quotes[0]) is False


def test_annotate_is_a_no_op_without_a_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    cluster = _cluster(genre="paper", conf=0.8)
    annotate_clusters([cluster], {1: _article()})
    assert cluster.jev_model == ""
    assert cluster.genre == "paper"
