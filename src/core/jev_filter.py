"""Closed-ended briefing decisions via TypeSafe Jev.

Jev does not write prose. One ``system_one`` call takes a single state and
every question about that state (speculative fan-out): section, genre, and
the deal / lifestyle rejects for a story; or same-event checks for one
anchor against its ambiguous cross-section neighbours. Drafting, TTS, and
ranking stay on the existing LLM path.

Counts, dates, and numeric comparisons stay in code. Cosine similarity
decides obvious duplicates and obvious non-duplicates; Jev is asked only
inside ``DUPLICATE_AMBIGUOUS_BAND``. Quote reuse windows stay in
``daily_quote``. Confidence thresholds live here:

* ``REVERSIBLE_CONFIDENCE`` (0.50) — section label and genre annotation.
  A wrong label is corrected by the other copy of the story, or ignored
  when the call is uncertain.
* ``DESTRUCTIVE_NOUL`` (0.80) — dropping a cluster or refusing to air a
  quote. A Noul has no separate confidence; the probability is the gate.
  Choice hard-drops still go through ``genre_drop_min_confidence`` (0.80)
  once the genre is written onto the cluster.

If ``TYPESAFE_API_KEY`` is missing, or a call fails, callers keep the
current LLM and deterministic behaviour.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.core.story_signals import (
    GENRE_GOSSIP,
    GENRE_OPINION,
    GENRE_OTHER,
    GENRE_REJECT_CLASS,
    GENRE_SPORTS,
    GENRES,
    REJECT_DEAL,
    REJECT_GOSSIP,
    default_signal_config,
    is_exceptional_sport,
    normalize_confidence,
    normalize_genre,
    url_path_segments,
)

logger = logging.getLogger("news_briefing")

# Pinned so a threshold tuned against 1.13 does not silently track an alias.
# ``JEV_MODEL=jev-latest`` opts into the alias (it points at jev-1.13.0 today).
PINNED_JEV_MODEL = "jev-1.13.0"

REVERSIBLE_CONFIDENCE = 0.50
DESTRUCTIVE_NOUL = 0.80
# Pairs at or above the cosine threshold are duplicates in code. Pairs below
# threshold - band are different in code. Only the band is a Jev question.
DUPLICATE_AMBIGUOUS_BAND = 0.12

STORY_QUESTION_KEYS = ("section", "genre", "is_consumer_deal", "is_lifestyle_noise")
QUOTE_QUESTION_KEY = "blocked_for_air"

_MAX_ARTICLES = 6
_TITLE_CHARS = 180
_SUMMARY_CHARS = 240
_TOPIC_CHARS = 400
_CRITERION_CHARS = 240

_GENRE_GLOSS = {
    "news": "Factual reporting of something that happened",
    "paper": "Scientific paper or study",
    "advisory": "Security advisory, CVE, or CISA alert",
    "investigation": "Investigative journalism with findings",
    "analysis": "Reported explanatory analysis of a real event",
    "event": "Concert, show, exhibition, or festival listing",
    "deal": "Consumer discount, coupon, price drop, promo code, or referral",
    "review": "Product test, hands-on, or buying guide",
    "howto": "Tutorial, explainer, or service piece",
    "press_release": "Wire-distributed corporate announcement",
    "sponsored": "Paid, branded, or advertorial content",
    "sports": "Match report, fixture, transfer, or other sports item",
    "gossip": "Celebrity, reality TV, or lifestyle filler",
    "opinion": "Op-ed, column, or editorial",
    "other": "None of the other genres",
}

_SECTION_INSTRUCTIONS = (
    "Which briefing section should this story be filed under, based on the "
    "event itself? Pick the most specific section that fits. A cyber incident "
    "belongs in ciberseguridad, a scientific paper in science, a product in "
    "technology, high-impact Argentine news in argentina, and general "
    "international news in world_news."
)
_GENRE_INSTRUCTIONS = (
    "What is the genre of this story, judged from the raw titles and short "
    "summaries? A consumer discount, coupon, price drop, promo code, or "
    "referral is deal even when it is phrased as company news. A product "
    "test or best-of list is review. A tutorial or service explainer is "
    "howto. A wire corporate announcement is press_release. Paid or branded "
    "content is sponsored. A match, fixture, or transfer is sports. Celebrity "
    "or lifestyle filler is gossip. A column is opinion. Ordinary factual "
    "reporting is news."
)
_DEAL_INSTRUCTIONS = (
    "Is this a consumer deal, coupon, promo code, price drop, or lifestyle-app "
    "promotion such as pet sitting, food delivery, or a retail discount? "
    "A merger, funding round, or acquisition is not a consumer deal."
)
_LIFESTYLE_INSTRUCTIONS = (
    "Is this lifestyle or entertainment noise for a serious news briefing: "
    "celebrity gossip, horoscope, recipes, fashion, routine league sports, "
    "or human-interest filler with no wider consequence? A World Cup, Olympic, "
    "or other exceptional sporting result is not noise."
)
_SAME_EVENT_INSTRUCTIONS = (
    "Candidate `{cid}` and the anchor are two news items. Do they report the "
    "SAME underlying event — the same incident, paper, announcement, or "
    "decision — even if the headlines differ? The same broad topic, or two "
    "related but distinct events, is not the same event."
)
_QUOTE_INSTRUCTIONS = (
    "Would reading this quotation aloud be inappropriate for a general-audience "
    "morning news briefing because of graphic violence, sexual content, "
    "self-harm, or slurs?"
)


def resolved_model() -> str:
    """Model id sent on every call. Defaults to the pinned 1.13 release."""
    raw = (os.environ.get("JEV_MODEL") or "").strip()
    return raw or PINNED_JEV_MODEL


def jev_configured() -> bool:
    return bool((os.environ.get("TYPESAFE_API_KEY") or "").strip())


class JevSession:
    """One TypeSafe client, many ``system_one`` calls. Never raises to callers."""

    def __init__(self, client: Any, model: str) -> None:
        self.client = client
        self.model = model
        self.calls = 0
        self.failures = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def system_one(self, state: Any, questions: Mapping[str, Any]) -> Any:
        """Ask every question about ``state`` in one call. ``None`` on failure."""
        try:
            response = self.client.system_one(
                state=state,
                questions=questions,
                model=self.model,
            )
        except Exception as exc:
            self.failures += 1
            logger.warning("Jev system_one failed (%s); keeping the existing decision", exc)
            print(
                f"[jev] call failed model={self.model} error={type(exc).__name__}: {exc}",
                flush=True,
            )
            return None
        model, in_tok, out_tok = _usage(response, self.model)
        self.calls += 1
        self.input_tokens += in_tok or 0
        self.output_tokens += out_tok or 0
        line = (
            f"[jev] model={model} input_tokens={in_tok} output_tokens={out_tok} "
            f"questions={list(questions)}"
        )
        logger.info(line)
        print(line, flush=True)
        return response

    def close(self) -> None:
        if self.calls or self.failures:
            summary = (
                f"[jev] session model={self.model} calls={self.calls} "
                f"failures={self.failures} input_tokens={self.input_tokens} "
                f"output_tokens={self.output_tokens}"
            )
            logger.info(summary)
            print(summary, flush=True)
        closer = getattr(self.client, "close", None)
        if not callable(closer):
            return
        try:
            closer()
        except Exception as exc:
            logger.warning("Jev client close failed: %s", exc)


def open_jev_session() -> Optional[JevSession]:
    """Return a session, or ``None`` when the key is absent or init fails."""
    key = (os.environ.get("TYPESAFE_API_KEY") or "").strip()
    if not key:
        return None
    try:
        from typesafe_sdk import TypeSafeClient
    except ImportError:
        logger.warning("typesafe-sdk is not installed; Jev decisions are skipped")
        print("[jev] typesafe-sdk is not installed; using the existing decision path", flush=True)
        return None
    model = resolved_model()
    try:
        client = TypeSafeClient(api_key=key, model=model)
    except Exception as exc:
        logger.warning("Jev client init failed (%s); using the existing decision path", exc)
        print(f"[jev] client init failed: {type(exc).__name__}", flush=True)
        return None
    return JevSession(client, model)


@dataclass(frozen=True)
class StoryJudgement:
    model: str
    section: Optional[str] = None
    section_confidence: float = 0.0
    genre: Optional[str] = None
    genre_confidence: float = 0.0
    deal_noul: Optional[float] = None
    lifestyle_noul: Optional[float] = None


def story_state(cluster: Any, articles_by_id: Mapping[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Fields a closed-ended question needs. No body, URL, or dates."""
    articles: List[Dict[str, Any]] = []
    for aid in list(getattr(cluster, "article_ids", []) or [])[:_MAX_ARTICLES]:
        article = articles_by_id.get(aid)
        if not article:
            continue
        item: Dict[str, Any] = {}
        title = (article.get("title") or "").strip()
        summary = (article.get("summary") or "").strip()
        source = (article.get("source") or "").strip()
        sections = url_path_segments(article.get("url"))[:4]
        if title:
            item["title"] = title[:_TITLE_CHARS]
        if summary:
            item["summary"] = summary[:_SUMMARY_CHARS]
        if source:
            item["source"] = source[:80]
        if sections:
            item["sections"] = sections
        if item:
            articles.append(item)
    state: Dict[str, Any] = {"id": getattr(cluster, "id", "")}
    topic = (getattr(cluster, "topic_summary", "") or "").strip()
    if topic:
        state["topic"] = topic[:_TOPIC_CHARS]
    if articles:
        state["articles"] = articles
    return state


def section_override(cluster: Any) -> Optional[str]:
    """Jev section when the choice clears the reversible bar, else ``None``."""
    hint = (getattr(cluster, "section_hint", "") or "").strip()
    try:
        conf = float(getattr(cluster, "section_confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    if hint and conf >= REVERSIBLE_CONFIDENCE:
        return hint
    return None


def _category_criteria(categories: Optional[Mapping[str, str]]) -> Dict[str, str]:
    if categories:
        out = {
            str(key): ((str(value) if value else str(key))[:_CRITERION_CHARS])
            for key, value in categories.items()
            if str(key).strip()
        }
        if out:
            return out
    try:
        from src.core.harvest_utils import load_config

        config = load_config() or {}
        loaded: Dict[str, str] = {}
        for key, data in (config.get("categories") or {}).items():
            interests = ""
            if isinstance(data, dict):
                interests = str(data.get("interests") or "")
            loaded[str(key)] = (interests or str(key))[:_CRITERION_CHARS]
        if loaded:
            return loaded
    except Exception as exc:
        logger.warning("Jev section list fell back to defaults (%s)", exc)
    from src.core.selection_limits import DEFAULT_CROSS_SECTION_PRIORITY

    return {key: key for key in DEFAULT_CROSS_SECTION_PRIORITY}


def _genre_criteria() -> Dict[str, str]:
    return {genre: _GENRE_GLOSS.get(genre, genre) for genre in GENRES}


def _story_questions(section_criteria: Mapping[str, str]) -> Dict[str, Any]:
    from typesafe_sdk import Choice, Noul

    return {
        "section": Choice(instructions=_SECTION_INSTRUCTIONS, criteria=dict(section_criteria)),
        "genre": Choice(instructions=_GENRE_INSTRUCTIONS, criteria=_genre_criteria()),
        "is_consumer_deal": Noul(instructions=_DEAL_INSTRUCTIONS),
        "is_lifestyle_noise": Noul(instructions=_LIFESTYLE_INSTRUCTIONS),
    }


def classify_story(
    session: JevSession,
    cluster: Any,
    articles_by_id: Mapping[int, Dict[str, Any]],
    section_criteria: Mapping[str, str],
) -> Optional[StoryJudgement]:
    """One call: section, genre, deal, lifestyle. ``None`` if Jev fails."""
    try:
        questions = _story_questions(section_criteria)
    except Exception as exc:
        logger.warning("Jev question build failed (%s)", exc)
        return None
    response = session.system_one(story_state(cluster, articles_by_id), questions)
    if response is None:
        return None
    allowed = set(section_criteria)
    section, section_conf = _choice(response, "section")
    if section not in allowed:
        section, section_conf = None, 0.0
    genre, genre_conf = _choice(response, "genre")
    model, _, _ = _usage(response, session.model)
    return StoryJudgement(
        model=model,
        section=section,
        section_confidence=section_conf,
        genre=genre,
        genre_confidence=genre_conf,
        deal_noul=_noul(response, "is_consumer_deal"),
        lifestyle_noul=_noul(response, "is_lifestyle_noise"),
    )


def _majority_category(articles: Sequence[Mapping[str, Any]]) -> Optional[str]:
    counts: Dict[str, int] = {}
    for article in articles:
        category = (article.get("category") or "").strip()
        if category:
            counts[category] = counts.get(category, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda item: item[1])[0]


def apply_story_judgement(
    cluster: Any,
    judgement: StoryJudgement,
    articles: Sequence[Mapping[str, Any]],
    signal_config: Any = None,
) -> None:
    """Write a judgement onto the cluster. Thresholds and exemptions stay here."""
    cfg = signal_config or default_signal_config()
    cluster.jev_model = judgement.model or PINNED_JEV_MODEL
    if judgement.section and judgement.section_confidence >= REVERSIBLE_CONFIDENCE:
        cluster.section_hint = judgement.section
        cluster.section_confidence = judgement.section_confidence

    genre = normalize_genre(judgement.genre) if judgement.genre else ""
    if genre and judgement.genre_confidence >= REVERSIBLE_CONFIDENCE:
        if genre != GENRE_OTHER or str(judgement.genre).strip().lower() == GENRE_OTHER:
            cluster.genre = genre
            cluster.genre_confidence = judgement.genre_confidence

    category = _majority_category(articles)
    deal = judgement.deal_noul
    deal_exempt = bool(category) and (
        category in cfg.deal_price_exempt_categories or cfg.is_exempt(REJECT_DEAL, category)
    )
    if deal is not None and deal >= DESTRUCTIVE_NOUL and not deal_exempt:
        cluster.jev_reject = REJECT_DEAL
        cluster.jev_reject_score = deal
        cluster.genre = "deal"
        cluster.genre_confidence = max(float(cluster.genre_confidence or 0.0), deal)
        return

    lifestyle = judgement.lifestyle_noul
    if lifestyle is None or lifestyle < DESTRUCTIVE_NOUL:
        return
    texts = [getattr(cluster, "topic_summary", "") or ""]
    for article in articles:
        texts.append(article.get("title") or "")
        texts.append((article.get("summary") or "")[:240])
    if cluster.genre == GENRE_SPORTS and is_exceptional_sport(*texts, cfg=cfg):
        return
    reject = REJECT_GOSSIP
    if (
        cluster.genre in GENRE_REJECT_CLASS
        and float(cluster.genre_confidence or 0.0) >= REVERSIBLE_CONFIDENCE
    ):
        reject = GENRE_REJECT_CLASS[cluster.genre]
    elif cluster.genre == GENRE_OPINION:
        reject = "opinion"
    if cfg.is_exempt(reject, category):
        return
    cluster.jev_reject = reject
    cluster.jev_reject_score = lifestyle
    if reject == REJECT_GOSSIP and cluster.genre not in (GENRE_GOSSIP, GENRE_SPORTS, GENRE_OPINION):
        cluster.genre = GENRE_GOSSIP
        cluster.genre_confidence = max(float(cluster.genre_confidence or 0.0), lifestyle)
    elif float(cluster.genre_confidence or 0.0) < lifestyle:
        cluster.genre_confidence = lifestyle


def annotate_clusters(
    clusters: Sequence[Any],
    articles_by_id: Mapping[int, Dict[str, Any]],
    session: Optional[JevSession] = None,
    categories: Optional[Mapping[str, str]] = None,
) -> None:
    """Classify each unmarked cluster. No-op without a key. Never raises."""
    own_session = session is None
    if session is None:
        session = open_jev_session()
    if session is None:
        return
    try:
        criteria = _category_criteria(categories)
        for cluster in clusters:
            if getattr(cluster, "jev_model", ""):
                continue
            try:
                judgement = classify_story(session, cluster, articles_by_id, criteria)
            except Exception as exc:
                logger.warning("Jev classify failed for %s (%s)", getattr(cluster, "id", "?"), exc)
                continue
            if judgement is None:
                continue
            articles = [
                articles_by_id[aid]
                for aid in (cluster.article_ids or [])
                if aid in articles_by_id
            ]
            apply_story_judgement(cluster, judgement, articles)
    finally:
        if own_session:
            session.close()


def ask_same_events(
    session: JevSession,
    anchor: Any,
    candidates: Sequence[Any],
    articles_by_id: Mapping[int, Dict[str, Any]],
) -> Dict[str, float]:
    """One call: is each candidate the same event as ``anchor``?

    Returns candidate id → Noul probability. Empty when Jev fails; the
    caller then keeps the cosine decision.
    """
    pending = [c for c in candidates if getattr(c, "id", None) and c.id != anchor.id]
    if not pending:
        return {}
    try:
        from typesafe_sdk import Noul
    except ImportError:
        logger.warning("typesafe-sdk is not installed; skipping same-event questions")
        return {}
    state = {
        "anchor": story_state(anchor, articles_by_id),
        "candidates": {c.id: story_state(c, articles_by_id) for c in pending},
    }
    questions = {
        f"same_as_{c.id}": Noul(instructions=_SAME_EVENT_INSTRUCTIONS.format(cid=c.id))
        for c in pending
    }
    response = session.system_one(state, questions)
    if response is None:
        return {}
    scores: Dict[str, float] = {}
    for candidate in pending:
        score = _noul(response, f"same_as_{candidate.id}")
        if score is not None:
            scores[candidate.id] = score
    return scores


def quote_blocked_by_jev(session: JevSession, quote: Any) -> bool:
    """True only when Jev is sure the line should not be read aloud.

    The quote's bibliographic source and the briefing date are not sent.
    A failure leaves the quote eligible.
    """
    try:
        from typesafe_sdk import Noul, NoulCriteria
    except ImportError:
        return False
    state = {
        "text": (getattr(quote, "text", "") or "").strip(),
        "author": (getattr(quote, "author", "") or "").strip(),
    }
    questions = {
        QUOTE_QUESTION_KEY: Noul(
            instructions=_QUOTE_INSTRUCTIONS,
            criteria=NoulCriteria(
                true="Unsafe to read aloud on a morning news briefing",
                false="Appropriate to read aloud",
            ),
        )
    }
    response = session.system_one(state, questions)
    if response is None:
        return False
    score = _noul(response, QUOTE_QUESTION_KEY)
    return score is not None and score >= DESTRUCTIVE_NOUL


def _choice(response: Any, name: str) -> tuple[Optional[str], float]:
    item = _answer(response, "choices", name)
    if item is None:
        return None, 0.0
    label = getattr(item, "choice", None)
    if label is None and isinstance(item, dict):
        label = item.get("choice")
    if not label:
        return None, 0.0
    confidence = getattr(item, "confidence", None)
    if confidence is None and isinstance(item, dict):
        confidence = item.get("confidence")
    return str(label), normalize_confidence(confidence)


def _noul(response: Any, name: str) -> Optional[float]:
    item = _answer(response, "nouls", name)
    if item is None:
        return None
    value = getattr(item, "noul", None)
    if value is None and isinstance(item, dict):
        value = item.get("noul")
    if value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if score != score:  # NaN
        return None
    return max(0.0, min(1.0, score))


def _answer(response: Any, bucket: str, name: str) -> Any:
    grouped = getattr(response, bucket, None)
    if isinstance(grouped, Mapping) and name in grouped:
        return grouped[name]
    answers = getattr(response, "answers", None)
    if isinstance(answers, Mapping):
        return answers.get(name)
    return None


def _usage(response: Any, fallback_model: str) -> tuple[str, Optional[int], Optional[int]]:
    model = getattr(response, "model", None) or fallback_model
    usage = getattr(response, "usage", None)
    if isinstance(usage, Mapping):
        return str(model), _as_int(usage.get("input_tokens")), _as_int(usage.get("output_tokens"))
    return (
        str(model),
        _as_int(getattr(usage, "input_tokens", None)),
        _as_int(getattr(usage, "output_tokens", None)),
    )


def _as_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def duplicate_confirmed(similarity: float, threshold: float, noul: Optional[float]) -> bool:
    """Cosine owns the clear cases. Jev can only add a duplicate inside the band."""
    if similarity >= threshold:
        return True
    if noul is None or similarity < threshold - DUPLICATE_AMBIGUOUS_BAND:
        return False
    return noul >= DESTRUCTIVE_NOUL
