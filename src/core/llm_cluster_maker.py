import os
import logging
import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, field_validator
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import time
import numpy as np
import random
import concurrent.futures
from sklearn.cluster import AgglomerativeClustering
from rich.console import Console as RichConsole
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

from src.core.provider_pool import ProviderEntry, ProviderPool, is_rate_limit_error, build_provider_pool, recommended_max_workers
from src.core.story_signals import (
    GENRES,
    GENRE_OTHER,
    normalize_confidence,
    normalize_genre,
)

# Setup logging
logger = logging.getLogger("news_briefing")

_GENRE_FIELD_DESCRIPTION = (
    "Coarse genre of the cluster, one of: " + ", ".join(GENRES) + ". "
    "`deal` = consumer discount / coupon / price drop / promo code / referral bonus, even if phrased as news; "
    "`review` = product test, hands-on, buying guide or 'best X' list; "
    "`howto` = tutorial, explainer, 'how to' / 'cuándo cobro' / 'todo lo que tenés que saber' service piece; "
    "`press_release` = wire-distributed corporate announcement (PRNewswire, GlobeNewswire, Business Wire) with no independent reporting; "
    "`sponsored` = paid / branded / partner content or advertorial; "
    "`sports` = match report, fixture, transfer or any sports item; "
    "`gossip` = celebrity, reality TV, farándula, human-interest filler; "
    "`opinion` = op-ed, column, editorial; "
    "`analysis` = reported explanatory analysis of a real event; "
    "`paper` = scientific paper or study; `advisory` = security advisory / CVE / CISA alert; "
    "`investigation` = investigative journalism with findings; "
    "`event` = concert, show, exhibition or festival announcement (including ticket dates); "
    "`news` = ordinary factual reporting of something that happened; `other` = none of the above."
)
_GENRE_CONFIDENCE_DESCRIPTION = (
    "Your confidence in `genre` as a number from 0.0 to 1.0. Use >= 0.8 only when the titles make the genre obvious."
)

# --- Data Models ---
class ArticleRef(BaseModel):
    id: int = Field(description="The numeric ID of the article")
    title: str = Field(description="The title of the article")

class NewsCluster(BaseModel):
    id: str = Field(description="Unique 4-digit ID for the cluster (e.g., '0001')")
    topic_summary: str = Field(description="Brief 1-sentence summary of what this group of articles is about")
    article_ids: List[int] = Field(description="List of article IDs belonging to this cluster")
    # S4 — genre captured in the naming call, before the summary is laundered.
    # Defaults keep clusters.json files written before this field loadable.
    genre: str = Field(default=GENRE_OTHER, description=_GENRE_FIELD_DESCRIPTION)
    genre_confidence: float = Field(default=0.0, ge=0.0, le=1.0, description=_GENRE_CONFIDENCE_DESCRIPTION)
    # Jev closed-ended decisions. Empty defaults keep older clusters.json files loadable.
    section_hint: str = Field(default="", description="Section chosen by Jev when confidence clears the reversible bar")
    section_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    jev_reject: str = Field(default="", description="Reject class when Jev's destructive bar fired")
    jev_reject_score: float = Field(default=0.0, ge=0.0, le=1.0)
    jev_model: str = Field(default="", description="Versioned Jev model that classified this cluster; empty means not classified")

    @field_validator("genre", mode="before")
    @classmethod
    def _norm_genre(cls, v: Any) -> str:
        return normalize_genre(v)

    @field_validator("genre_confidence", "section_confidence", "jev_reject_score", mode="before")
    @classmethod
    def _norm_conf(cls, v: Any) -> float:
        return normalize_confidence(v)

class ClusterList(BaseModel):
    clusters: List[NewsCluster] = Field(description="List of identified news clusters")

class ClusterSummaryItem(BaseModel):
    cluster_label: int = Field(description="The integer label of the cluster")
    topic_summary: str = Field(description="Clear, factual 1-sentence summary without clickbait")
    genre: str = Field(default=GENRE_OTHER, description=_GENRE_FIELD_DESCRIPTION)
    genre_confidence: float = Field(default=0.0, ge=0.0, le=1.0, description=_GENRE_CONFIDENCE_DESCRIPTION)

    @field_validator("genre", mode="before")
    @classmethod
    def _norm_genre(cls, v: Any) -> str:
        return normalize_genre(v)

    @field_validator("genre_confidence", mode="before")
    @classmethod
    def _norm_conf(cls, v: Any) -> float:
        return normalize_confidence(v)

class BatchClusterSummaries(BaseModel):
    summaries: List[ClusterSummaryItem] = Field(description="Summaries for each cluster in the batch")


# Naming prompt (S4). Exposed so tests can assert the genre instructions
# without a live LLM. Keep in sync with _get_batch_cluster_summaries.
NAMING_SYSTEM_PROMPT = (
    "You are an expert News Editor. For each cluster below, write a clear, factual "
    "1-sentence summary of what the story is about. Remove all clickbait language, "
    "vague teasers, and sensationalism. Use the cluster_label exactly as provided.\n\n"
    "Also classify the GENRE of each cluster from the RAW titles and summaries, BEFORE "
    "you neutralise them — the summary must not hide what kind of item this is. "
    "A deal / coupon / price-drop / promo-code / referral post is `deal` even if it is phrased "
    "as company news; a product test, hands-on or 'best X' list is `review`; a tutorial or "
    "'how to' / 'everything you need to know' / 'cuándo cobro' piece is `howto`; a wire-service "
    "corporate announcement is `press_release`; paid or branded content is `sponsored`; a league "
    "match report, fixture or transfer item is `sports`; celebrity / reality / farándula filler is "
    "`gossip`; an op-ed or column is `opinion`. Real reporting of an event is `news`; a scientific "
    "paper is `paper`; a security advisory or CVE alert is `advisory`; investigative journalism with "
    "findings is `investigation`; a concert / show / exhibition announcement (ticket dates included) "
    "is `event`. Report `genre_confidence` from 0.0 to 1.0 and use 0.8 or more only when the raw "
    "titles make the genre obvious."
)

class SelectedStory(BaseModel):
    cluster_id: str = Field(description="The ID of the selected cluster")
    category: str = Field(description="The best matching category for this story (e.g. 'argentina', 'technology')")
    reason: str = Field(description="Why this story was selected (matches interest X, major event, etc.)")

class SelectionOutput(BaseModel):
    selected_stories: List[SelectedStory] = Field(description="List of selected stories, ordered by importance")

# Prompts extracted so tests can assert editorial reject language without
# constructing a live LLM. Keep in sync with select_top_stories.
SELECTION_SYSTEM_PROMPT = (
    "You are an expert Editor-in-Chief for a premium daily briefing. "
    "Your reader is an informed adult in Argentina (tech/finance) who wants to understand what genuinely matters in the world and in their country. "
    "They value substance, consequence and analysis. They want FACTS, not opinions. They have ZERO interest in service/utility journalism, "
    "opinion/editorial content, filler or clickbait. Be a strict, discerning editor: relevance and impact for THIS reader come first. "
    "Apply a consequence test: if a story cannot explain why it matters to this Argentine reader, to Argentina, or to the world order/markets they follow, it does not belong in the briefing. "
    "Diversify the briefing across the configured categories; do not collapse everything into argentina."
)

SELECTION_USER_PROMPT = """Here is a list of news clusters (stories). Each line shows the ClusterID, how many distinct outlets cover it (Outlets(N) with their names), the URL sections, optional Flags (e.g. low_consequence), an optional Genre (paper, advisory, investigation, analysis, event — classified from the raw headlines before they were summarised), and a Topic summary.

            Task:
            1. **Per-category bounds + a hard global ceiling of {global_max} stories**: walk {category_order} and select stories in every category that has worthy clusters. Target at least {min_per_category} stories per category when worthy clusters exist; hard cap at most {max_per_category} per category (some categories may allow a slightly higher override). Do not pad a category with junk just to hit the minimum. Do NOT dump everything into `argentina` to hit a total — later categories must not be starved. If the worthy pool would exceed {global_max}, keep the per-category floors and drop surplus from later/lower-priority categories first.
            2. **Assign a Category by content affinity**: For each selected story, assign it to one of {categories_list} based on which interests_map key the CONTENT matches — not the reader's nationality, not the outlet's country.
               - Briefing category order: {category_order}.
               - **Diversify across those categories.** Do NOT dump the briefing into `argentina`.
               - World / technology / ciberseguridad / science / business / investigacion stories must NOT be labeled `argentina` just because the reader is Argentine or an Argentine outlet also covered them.
               - `argentina` is ONLY for high-impact national Argentine news (macro, hard politics, consequential justice). Farándula, reality TV, recetas, clima, policiales locales and chimento do not qualify.
               - Hard cap: at most {max_per_category} stories per category.
               - Soft floor: at least {min_per_category} per category when worthy clusters exist.
            3. **Prioritize Interests**: Use the following interests map to decide what is important for each category:
            {interests_json}

            Editorial criteria — judge every story by these:
            - **Consequence test for THIS reader (Argentina, informed tech/finance adult)**: every selected story must answer "why does this matter to me / to Argentina / to the world order or markets I care about?". If the only hook is "interesting abroad", reject.
            - **REJECT foreign domestic trivia (ALL categories, including business)**: salary/compensation/pay packages of foreign officials and ministers are not "economics" just because they have a dollar figure. Also reject local bureaucratic HR, municipal politics abroad, and celebrity politicians' personal finances — unless the event itself moves markets, FX, diplomacy, or has clear Argentina/global consequence.
            - **Prefer high Outlets(N)** as the strongest importance signal. For Outlets(1) on foreign domestic topics, hard reject unless extraordinary (the event itself clearly moves markets, diplomacy, or regional stability).
            - **Flags: low_consequence** is a deterministic red flag (typically foreign official pay/HR). Reject unless the event itself clearly moves markets, diplomacy, or regional stability.
            - **Other Flags are deterministic red flags too**: `press_release` (wire-distributed corporate PR), `service` (how-to / "cuándo cobro" / explainer title), `affiliate_disclosure` (commerce boilerplate in the body), `deal` / `affiliate_review` / `sponsored` (a commercial article inside a mixed cluster), `sports_routine` / `gossip` / `opinion` (some articles come from a noise URL section), `sports_whitelisted` (sports section, but the text names an exceptional event — judge it strictly against the sports rules below), `genre=deal|review|howto|press_release|sponsored|sports|gossip|opinion (confidence)` (the editor that read the RAW headlines classified the cluster as that genre; the Topic summary may read like news anyway — trust the genre). Reject flagged clusters unless the underlying event is clearly major and independently reported by several outlets.
            - **Genre: paper / advisory / investigation are primary sources**: a Nature paper, a CISA advisory or an ICIJ investigation is Outlets(1) by nature. Do not apply Outlets(1) skepticism to them — judge them on substance and novelty for this reader. `Genre: analysis` is reported analysis (acceptable if factual); `Genre: event` is a cultural listing (only for `actividades`).
            - **Multi-source consensus is the strongest importance signal**: a real, important event is independently reported by SEVERAL distinct outlets (high Outlets(N)). Treat single-outlet items (Outlets(1)) with strong skepticism — they are far more likely to be advertorials, PR, niche or filler. A single-outlet story must clear a high bar (genuinely major and hard news) to be selected.
            - **REJECT advertorial / branded / PR content**: discard product launches and commercial announcements dressed as news ("empresa X lanzó/presentó el nuevo modelo Y"), car/gadget test-drives and reviews, price guides and "cuánto cuesta/sale" service pieces, branded content, publinotas and sponsored posts. HARD REJECT consumer deals, discounts, coupons, % off, promo codes, affiliate shopping, Wirecutter/Verge-style deal posts, and lifestyle-app promos (pet sitting like Rover, food delivery, Uber Eats/PedidosYa). A consumer brand in a real M&A or funding story is fine — reject the *deal/discount* framing, not every mention of the brand. Section hints like `autos`, `branded-content`, `publinota`, `moda`, `lifestyle`, `promociones`, `deals`, `coupons` are red flags.
            - **NO duplicate events (one section only)**: if several clusters cover the SAME underlying event — different headlines, outlets, or feeds still count — select only ONE, in the most specific section. A cyber incident belongs in ciberseguridad, not world_news or technology; a paper belongs in science, not technology; product news belongs in technology, not world_news. Do not return that event under two categories.
            - **Facts, not opinion (applies to ALL categories)**: Select reporting on events and facts. REJECT opinion pieces, editorials, op-eds, columns, analysis whose value is the author's viewpoint, hot-takes and commentary. Report what happened, not what someone thinks about it.
            - **Sports — only exceptional events (ALL categories, HARD REJECT league football)**: Include sports ONLY for truly exceptional events already in interests: World Cups, Copa Libertadores finals, key national-team results, major international club finals, Grand Slam results, Olympics, world championships. Explicit REJECT (sports noise, not a major event): local-league matches (liga local, Liga Profesional, Premier, La Liga, Serie A, Bundesliga), minor leagues, routine fixtures, match chronicles, Champions League routine summaries if not exceptional (not a final or historic milestone), transfer rumors and routine signings, Messi/CR7 filler and star gossip. If it is sports noise rather than a truly exceptional event, REJECT it — even if an Argentine club or star is involved.
            - **Impact & relevance**: Prefer stories with real significance and consequences for the reader. A story's importance is about WHAT happened and WHY it matters, not raw article count.
            - **REJECT service / utility journalism**: discard "how-to" and "where/when" pieces — e.g. where or how to vote, electoral-roll lookups, how to do paperwork, schedules, holidays, payment calendars, step-by-step guides, "everything you need to know" explainers. For an election, the relevant story is the RESULT and its consequences, never the voting logistics.
            - **REJECT filler**: celebrity gossip, soft human-interest with no wider significance, virals, curiosities, horoscopes, weather, clickbait listicles, and routine police-blotter items without national relevance.
            - **Avoid niche-audience pieces** whose only value is to a small specific group (e.g. logistics for a diaspora in another country) — unless the underlying event has broad importance.
            - For each selected story, your `reason` should state concisely why it matters for the reader.

            Clusters:
            {clusters_text}

            {format_instructions}
            """

# --- Curator Implementation ---

def iter_selection_cluster_lines(
    clusters: List[NewsCluster],
    articles_by_id: Optional[Dict[int, Dict[str, Any]]] = None,
    signal_config=None,
    drop_advertorials: bool = True,
    console: Optional["RichConsole"] = None,
    drop_stats: Optional[Dict[str, int]] = None,
) -> tuple[List[str], int]:
    """Build annotated cluster lines for the selector prompt.

    Returns (lines, clusters_dropped). When `drop_advertorials` is True a
    cluster is omitted from `lines` if every article is rejected by a
    deterministic rule (consumer deal / affiliate / sponsored, noise URL
    section such as league football, farándula, horoscope or opinion, wire
    press release), if it is a single-outlet service piece, or if the naming
    model classified it with a confident hard-drop genre (S4: deal, review,
    howto, sponsored, gossip; sports unless exceptional; press_release unless
    two or more outlets). Remaining lines may carry a `Genre:` segment for
    primary-source / analysis / event genres and a `Flags:` suffix
    (low_consequence, press_release, service, affiliate_disclosure, partial
    noise/deal hits, `genre=…` for a negative genre that was not dropped). If
    `drop_stats` is given it receives per-reject-class drop counts.
    """
    from src.core.jev_filter import DESTRUCTIVE_NOUL
    from src.core.story_signals import (
        REJECT_DEAL,
        SignalConfig,
        cluster_signals,
        commercial_reason_from_text,
        format_selection_flags,
        format_selection_genre,
        genre_verdict,
        is_exceptional_sport,
        is_low_consequence_foreign_trivia,
        service_reason_from_text,
    )

    cfg = signal_config or SignalConfig()
    by_id = articles_by_id or {}
    lines: List[str] = []
    dropped = 0

    def _record_drop(cluster: NewsCluster, reject_class: str, reason: str) -> None:
        nonlocal dropped
        dropped += 1
        if drop_stats is not None:
            drop_stats[reject_class] = drop_stats.get(reject_class, 0) + 1
        logger.info(
            f"Dropping {reject_class} cluster {cluster.id} ({reason}): {cluster.topic_summary[:70]}"
        )
        if console:
            from rich.markup import escape

            console.print(
                f"  [yellow]✕ {reject_class} dropped[/yellow] "
                f"[dim]({escape(reason)}): {escape(cluster.topic_summary[:70])}[/dim]"
            )

    for c in clusters:
        if drop_advertorials and c.jev_reject and c.jev_reject_score >= DESTRUCTIVE_NOUL:
            _record_drop(
                c,
                c.jev_reject,
                f"jev {c.jev_reject} {c.jev_reject_score:.2f}",
            )
            continue
        if by_id:
            sig = cluster_signals(
                c.article_ids,
                by_id,
                cfg,
                topic_summary=c.topic_summary,
                genre=c.genre,
                genre_confidence=c.genre_confidence,
            )
            if drop_advertorials and sig["hard_drop"]:
                _record_drop(c, sig.get("reject_class") or REJECT_DEAL, sig["hard_drop_reason"])
                continue
            outlets = sig["sources"] or ["desconocido"]
            outlets_str = ", ".join(outlets[:6]) + (" …" if len(outlets) > 6 else "")
            sections_str = ", ".join(sig["sections"][:4]) if sig["sections"] else "—"
            lines.append(
                f"ClusterID: {c.id} | Outlets({sig['source_count']}): {outlets_str} "
                f"| Sections: {sections_str}{format_selection_genre(sig)}{format_selection_flags(sig)} "
                f"| Topic: {c.topic_summary}"
            )
        else:
            topic_adv = commercial_reason_from_text(c.topic_summary, cfg, label="title")
            if drop_advertorials and topic_adv:
                _record_drop(c, REJECT_DEAL, topic_adv)
                continue
            gv = genre_verdict(
                c.genre,
                c.genre_confidence,
                cfg,
                source_count=0,
                exceptional_sport=is_exceptional_sport(c.topic_summary, cfg=cfg),
            )
            if drop_advertorials and gv.hard_drop and gv.reject_class:
                _record_drop(c, gv.reject_class, gv.reason)
                continue
            low, reason = is_low_consequence_foreign_trivia(c.topic_summary)
            topic_service = service_reason_from_text(c.topic_summary, cfg, label="title")
            sig_lite = {
                "low_consequence": low,
                "low_consequence_reason": reason,
                "any_service": bool(topic_service),
                "genre": gv.genre,
                "genre_confidence": gv.confidence,
                "genre_reject_class": gv.reject_class,
                "genre_hard_drop": gv.hard_drop,
                "sports_whitelisted": gv.sports_whitelisted,
            }
            lines.append(
                f"ClusterID: {c.id} | Outlets(?): ?{format_selection_genre(sig_lite)}"
                f"{format_selection_flags(sig_lite)} | Topic: {c.topic_summary} "
                f"(articles: {len(c.article_ids)})"
            )
    return lines, dropped


def summaries_from_batch_result(
    result: BatchClusterSummaries, batch: Dict[int, Any]
) -> Dict[int, ClusterSummaryItem]:
    """Keep only the labels we asked for; first answer per label wins."""
    out: Dict[int, ClusterSummaryItem] = {}
    for item in result.summaries:
        if item.cluster_label in batch and item.cluster_label not in out:
            out[item.cluster_label] = item
    return out


def fallback_summary_item(label: int, articles: List[Dict[str, Any]]) -> ClusterSummaryItem:
    """Title-based fallback when the naming call failed twice: genre unknown."""
    raw_title = (articles[0].get("title") or "").strip() if articles else ""
    return ClusterSummaryItem(
        cluster_label=label,
        topic_summary=raw_title[:160] if raw_title else "Noticia sin título",
        genre=GENRE_OTHER,
        genre_confidence=0.0,
    )


def load_all_articles(base_path: str) -> List[Dict[str, Any]]:
    """Loads all JSON articles from all categories, returning them with a temporary numeric ID.

    Only ``<category>/<source>/*.json`` files are articles; the pipeline's own
    state files at the root of the run dir are skipped so a resumed
    ``select`` / ``redact`` (or the labelling tool) sees the same ``temp_id``
    numbering the ``cluster`` stage used (``weather.json`` used to shift every
    id by one — docs/IMPROVEMENT_REVIEW.md D6).
    """
    articles = []
    if not os.path.exists(base_path):
        logger.warning(f"Base path not found: {base_path}")
        return []

    id_counter = 1
    ignore_files = {"clusters.json", "selections.json", "redactions.json", "weather.json", "run_report.json"}
    for root, _, files in os.walk(base_path):
        for file in files:
            if file.endswith(".json") and file not in ignore_files:
                try:
                    with open(os.path.join(root, file), 'r') as f:
                        data = json.load(f)
                        data['temp_id'] = id_counter
                        articles.append(data)
                        id_counter += 1
                except Exception as e:
                    logger.error(f"Error loading {file}: {e}")
    return articles

class LLMClusterMaker:
    def __init__(self, model_name: str = "gemini-flash-latest", embedding_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        self._embedding_model_name = embedding_model_name
        self.embeddings_model = None  # lazy-loaded when local_embeddings strategy is used
        # Routes through OpenRouter chain: Qwen3 → DeepSeek → Gemini Flash → GPT-4o-mini.
        self._pool = build_provider_pool()
        # Keep a direct reference to the primary LLM for the llm-strategy code path
        self.llm = self._pool._providers[0].llm

    def _retry_with_backoff(self, func, **kwargs):
        max_retries = 5
        base_delay = 10
        
        for attempt in range(max_retries):
            try:
                return func(**kwargs)
            except Exception as e:
                # Check for 429 or ResourceExhausted
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    delay = (base_delay * (2 ** attempt)) + random.uniform(1, 5)
                    logger.warning(f"Rate limited (429). Retrying in {delay:.2f}s... (Attempt {attempt+1}/{max_retries})")
                    time.sleep(delay)
                else:
                    raise e
        raise Exception("Max retries exceeded for rate limit.")

    def _get_batch_cluster_summaries(
        self, batch: Dict[int, List[Dict[str, Any]]]
    ) -> Dict[int, ClusterSummaryItem]:
        """Name + classify a batch of clusters in a single LLM call.

        Returns ``{cluster_label: ClusterSummaryItem}`` — the 1-sentence
        ``topic_summary`` plus the S4 ``genre`` / ``genre_confidence`` read
        from the raw titles before they were neutralised.

        Routing via _ProviderPool:
          - Try the active provider. On 429 → rotate to the next one immediately.
          - If all providers are exhausted → wait for RPM window reset (60s) and
            retry the full rotation once.
          - If all fail again after recovery → raise (daily quota exhausted).

        Raises on unrecoverable failure. Never returns clickbait original titles.
        """
        parser = PydanticOutputParser(pydantic_object=BatchClusterSummaries)
        prompt = ChatPromptTemplate.from_messages([
            ("system", NAMING_SYSTEM_PROMPT),
            ("user", (
                "Here are the clusters:\n\n"
                "{clusters_text}\n\n"
                "{format_instructions}"
            ))
        ])

        clusters_lines = []
        for label, arts in batch.items():
            cluster_text = f"Cluster {label}:"
            for a in arts:
                summary_snippet = a.get("summary", "")[:200]
                cluster_text += f"\n  Title: {a.get('title', '')}\n  Summary: {summary_snippet}"
            clusters_lines.append(cluster_text)

        invoke_input = {
            "clusters_text": "\n\n---\n\n".join(clusters_lines),
            "format_instructions": parser.get_format_instructions(),
        }

        def _invoke(provider: ProviderEntry) -> Dict[int, ClusterSummaryItem]:
            result = (prompt | provider.llm | parser).invoke(invoke_input)
            return summaries_from_batch_result(result, batch)

        return self._pool.invoke(_invoke, error_prefix="Batch cluster summaries: ")

    def cluster_articles(self, articles: List[Dict[str, Any]], strategy: str = "local_embeddings", console: Optional["RichConsole"] = None) -> List[NewsCluster]:
        """Routes cluster article execution based on the chosen strategy."""
        
        if strategy == "local_embeddings":
            return self._cluster_articles_local_embeddings(articles, console)
        elif strategy == "llm":
            return self._cluster_articles_llm(articles, console)
        else:
            if console:
                console.print(f"[bold red]Unknown clustering strategy '{strategy}'. Defaulting to local_embeddings.[/bold red]")
            return self._cluster_articles_local_embeddings(articles, console)
            
    def _cluster_articles_llm(self, articles: List[Dict[str, Any]], console: Optional["RichConsole"] = None) -> List[NewsCluster]:
        """Clusters articles into stories using LLM chunking, batched to avoid context limits."""
        if not articles:
            return []

        BATCH_SIZE = 150
        all_clusters = []
        
        parser = PydanticOutputParser(pydantic_object=ClusterList)
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert News Editor. Your task is to group a list of raw news articles into distinct 'Stories' or 'Clusters'."),
            ("user", """Here is a list of news articles. Many cover the same event.
            Group them into clusters where each cluster represents a SINGLE specific event or news story.
            Ignore completely irrelevant or junk articles.
            
            Input Articles:
            {articles_text}
            
            {format_instructions}
            """)
        ])

        # Chunk articles
        chunks = [articles[i:i + BATCH_SIZE] for i in range(0, len(articles), BATCH_SIZE)]
        
        logger.info(f"Clustering {len(articles)} articles using 'llm' strategy in {len(chunks)} batches...")
        if console:
            console.print(f"[bold cyan]  📦 LLM Clustering [yellow]{len(articles)}[/yellow] articles across [yellow]{len(chunks)}[/yellow] batch(es) of up to {BATCH_SIZE} each.[/bold cyan]")
        
        for i, chunk in enumerate(chunks):
            articles_input = []
            for a in chunk:
                summary = a.get("summary", "")[:200]
                category = a.get("category", "general")
                articles_input.append(f"ID: {a['temp_id']}\\nCategory: {category}\\nTitle: {a.get('title')}\\nSource: {a.get('source')}\\nSummary: {summary}\\n")
            
            articles_text = "\\n---\\n".join(articles_input)

            if console:
                console.rule(f"[bold cyan]Batch {i+1}/{len(chunks)}[/bold cyan] — {len(chunk)} articles")
            
            try:
                logger.info(f"Clustering articles batch {i+1}/{len(chunks)}...")
                if console:
                    with console.status(f"[bold green]  🤖 Asking LLM to cluster batch {i+1}...[/bold green]"):
                        result = self._retry_with_backoff(
                            (prompt | self.llm | parser).invoke, 
                            input={
                                "articles_text": articles_text,
                                "format_instructions": parser.get_format_instructions()
                            }
                        )
                else:
                    result = self._retry_with_backoff(
                        (prompt | self.llm | parser).invoke, 
                        input={
                            "articles_text": articles_text,
                            "format_instructions": parser.get_format_instructions()
                        }
                    )
                all_clusters.extend(result.clusters)
                if console:
                    console.print(f"  ✅ Batch {i+1} done — [green]{len(result.clusters)} clusters[/green] found. Running total: [yellow]{len(all_clusters)}[/yellow]")
                    # Preview the discovered cluster topics
                    for c in result.clusters:
                        console.print(f"     [dim]• {c.topic_summary[:80]}[/dim]")
            except Exception as e:
                logger.error(f"Batch {i+1} failed: {e}")
                if console:
                    console.print(f"  [bold red]❌ Batch {i+1} failed:[/bold red] {e}")

        # Sanitize IDs to 4-digit format sequentially
        for idx, cluster in enumerate(all_clusters, start=1):
            cluster.id = f"{idx:04d}"

        if console:
            console.rule("[bold green]LLM Clustering Complete[/bold green]")
            console.print(f"  🎉 Total clusters found: [bold green]{len(all_clusters)}[/bold green]")

        self._annotate_with_jev(all_clusters, articles)
        return all_clusters

    def _cluster_articles_local_embeddings(self, articles: List[Dict[str, Any]], console: Optional["RichConsole"] = None) -> List[NewsCluster]:
        """Clusters articles using Vector Embeddings and structural clustering."""
        from sentence_transformers import SentenceTransformer  # lazy import — not needed for llm strategy
        if self.embeddings_model is None:
            self.embeddings_model = SentenceTransformer(self._embedding_model_name, device="cpu")
        if not articles:
            return []

        all_clusters = []
        
        if console:
            console.print(f"[bold cyan]  🧠 Preparing [yellow]{len(articles)}[/yellow] articles for Structural Clustering...[/bold cyan]")
            
        # Group articles by category first to prevent cross-category merging.
        # The same event can still be harvested into two categories as two
        # clusters; selection keeps a single copy in the more specific section.
        articles_by_category = {}
        for a in articles:
            cat = a.get("category", "general")
            if cat not in articles_by_category:
                articles_by_category[cat] = []
            articles_by_category[cat].append(a)
            
        for category, cat_articles in articles_by_category.items():
            if not cat_articles:
                continue
                
            logger.info(f"Clustering {len(cat_articles)} articles in category '{category}'...")
            if console:
                console.rule(f"[bold cyan]Category: {category}[/bold cyan] — {len(cat_articles)} articles")

            # AgglomerativeClustering requires >= 2 samples; handle single-article categories directly
            if len(cat_articles) == 1:
                logger.info(f"Category '{category}' has only 1 article, skipping AgglomerativeClustering.")
                if console:
                    console.print(f"  ⚠️ Only 1 article in '{category}', creating single cluster.")
                clusters_dict = {0: cat_articles}
            else:
                # 1. Embeddings Generation
                texts_to_embed = []
                for a in cat_articles:
                    # Combine title (weighted by repetition) with more of the
                    # summary so the same event reported by different outlets
                    # embeds close together and clusters into ONE group instead
                    # of fragmenting into many single-source clusters.
                    title = a.get("title", "")
                    text = f"{title}. {title}. {a.get('summary', '')[:400]}"
                    texts_to_embed.append(text)

                if console:
                    with console.status(f"[bold green]  📈 Generating local embeddings for {len(cat_articles)} articles...[/bold green]"):
                        embeddings = self.embeddings_model.encode(texts_to_embed)
                else:
                    embeddings = self.embeddings_model.encode(texts_to_embed)

                # 2. Mathematical Clustering
                if console:
                    with console.status(f"[bold green]  🧮 Running Agglomerative Clustering...[/bold green]"):
                        # Cosine distance threshold of 0.40 groups articles with
                        # similarity > 0.60. Raised from 0.30 to merge the same
                        # event across outlets (less fragmentation / fewer
                        # near-duplicate single-source clusters). Lower it for
                        # tighter clusters, raise it for looser grouping.
                        clustering = AgglomerativeClustering(
                            n_clusters=None,
                            metric="cosine",
                            linkage="average",
                            distance_threshold=0.40
                        )
                        labels = clustering.fit_predict(np.array(embeddings))
                else:
                    clustering = AgglomerativeClustering(
                        n_clusters=None,
                        metric="cosine",
                        linkage="average",
                        distance_threshold=0.40
                    )
                    labels = clustering.fit_predict(np.array(embeddings))

                # Group articles by their predicted cluster label
                clusters_dict = {}
                for idx, label in enumerate(labels):
                    if label not in clusters_dict:
                        clusters_dict[label] = []
                    clusters_dict[label].append(cat_articles[idx])
                
            if console:
                 console.print(f"  ✅ Mathematical clustering found [green]{len(clusters_dict)}[/green] distinct groups.")

            # 3. LLM Naming (batch all clusters into few calls instead of 1 call per cluster)
            BATCH_SIZE = 20
            labels_list = list(clusters_dict.keys())
            batches = [
                {label: clusters_dict[label] for label in labels_list[i:i + BATCH_SIZE]}
                for i in range(0, len(labels_list), BATCH_SIZE)
            ]
            n_batches = len(batches)
            if console:
                console.print(
                    f"  🤖 Generating topic summaries: [yellow]{len(clusters_dict)}[/yellow] clusters "
                    f"→ [yellow]{n_batches}[/yellow] batch(es) of up to {BATCH_SIZE}"
                )

            # Dict to collect label → (summary, genre) across all batches
            summaries_map: Dict[int, ClusterSummaryItem] = {}

            # Size concurrency to the key's OpenRouter allowance (~1 req/s per
            # USD of balance) instead of a fixed 3, falling back to 3 if it
            # can't be read. Keeps us within rate limits — the whole pipeline
            # fires many concurrent LLM calls across categories.
            name_workers = recommended_max_workers(default=3, cap=8)
            with concurrent.futures.ThreadPoolExecutor(max_workers=name_workers) as executor:
                future_to_batch_idx = {
                    executor.submit(self._get_batch_cluster_summaries, batch): idx
                    for idx, batch in enumerate(batches)
                }
                for future in concurrent.futures.as_completed(future_to_batch_idx):
                    batch_idx = future_to_batch_idx[future]
                    # Resilient: a failed batch (rate limit, parse error) doesn't
                    # kill the stage — its clusters become "missing" and are
                    # retried below, then fall back to a cleaned title if needed.
                    try:
                        batch_summaries = future.result()
                        summaries_map.update(batch_summaries)
                        if console:
                            console.print(f"     [dim]✓ Batch {batch_idx + 1}/{n_batches} done[/dim]")
                    except Exception as e:
                        logger.warning(f"Batch {batch_idx + 1}/{n_batches} in '{category}' failed: {str(e)[:120]}")
                        if console:
                            console.print(f"     [yellow]⚠ Batch {batch_idx + 1}/{n_batches} failed, will retry its clusters[/yellow]")

            # Retry any clusters the LLM omitted or that came from a failed batch.
            # One retry pass with smaller batches.
            missing_labels = [label for label in clusters_dict if label not in summaries_map]
            if missing_labels:
                logger.warning(
                    f"{len(missing_labels)} cluster(s) missing from LLM responses in '{category}' — retrying."
                )
                if console:
                    console.print(
                        f"  [yellow]⚠ Retrying {len(missing_labels)} missing cluster(s)...[/yellow]"
                    )
                RETRY_BATCH_SIZE = 10
                retry_batches = [
                    {label: clusters_dict[label] for label in missing_labels[i:i + RETRY_BATCH_SIZE]}
                    for i in range(0, len(missing_labels), RETRY_BATCH_SIZE)
                ]
                with concurrent.futures.ThreadPoolExecutor(max_workers=name_workers) as executor:
                    retry_futures = {
                        executor.submit(self._get_batch_cluster_summaries, b): b
                        for b in retry_batches
                    }
                    for future in concurrent.futures.as_completed(retry_futures):
                        try:
                            summaries_map.update(future.result())
                        except Exception as e:
                            logger.warning(f"Retry batch in '{category}' failed: {str(e)[:120]}")

                # Final fallback: for any cluster still without a summary, use a
                # cleaned version of its first article title. Losing a few summary
                # rewrites is far better than failing the entire daily briefing.
                still_missing = [label for label in clusters_dict if label not in summaries_map]
                if still_missing:
                    logger.warning(
                        f"{len(still_missing)} cluster(s) in '{category}' still missing after retry "
                        f"— falling back to article titles."
                    )
                    if console:
                        console.print(
                            f"  [yellow]⚠ {len(still_missing)} cluster(s) using fallback titles[/yellow]"
                        )
                    for label in still_missing:
                        summaries_map[label] = fallback_summary_item(label, clusters_dict[label])

            for label, cluster_arts in clusters_dict.items():
                art_ids = [a['temp_id'] for a in cluster_arts]
                item = summaries_map[label]
                nc = NewsCluster(
                    id="TEMP",
                    topic_summary=item.topic_summary,
                    article_ids=art_ids,
                    genre=item.genre,
                    genre_confidence=item.genre_confidence,
                )
                all_clusters.append(nc)
                if console:
                    genre_txt = f" [{item.genre} {item.genre_confidence:.1f}]" if item.genre != GENRE_OTHER else ""
                    console.print(
                        f"     [dim]• {item.topic_summary[:80]} ({len(art_ids)} articles){genre_txt}[/dim]"
                    )
                
        # 4. Sanitize IDs to 4-digit format sequentially across ALL categories
        for idx, cluster in enumerate(all_clusters, start=1):
            cluster.id = f"{idx:04d}"

        if console:
            console.rule("[bold green]Local Embedding Clustering Complete[/bold green]")
            console.print(f"  🎉 Total structural clusters found: [bold green]{len(all_clusters)}[/bold green]")

        self._annotate_with_jev(all_clusters, articles)
        return all_clusters

    def _annotate_with_jev(self, clusters: List[NewsCluster], articles: List[Dict[str, Any]]) -> None:
        """Classify section / genre / deal / lifestyle when a Jev key is set.

        Missing key or a failed call leaves the naming-model genre in place.
        """
        from src.core.jev_filter import annotate_clusters

        articles_by_id = {
            a["temp_id"]: a for a in articles if a.get("temp_id") is not None
        }
        annotate_clusters(clusters, articles_by_id)

    def select_top_stories(
        self,
        clusters: List[NewsCluster],
        max_stories: int = 25,
        interests_map: Dict[str, str] = {},
        articles_by_id: Optional[Dict[int, Dict[str, Any]]] = None,
        signal_config=None,
        drop_advertorials: bool = True,
        console: Optional["RichConsole"] = None,
        limits=None,
    ) -> List[SelectedStory]:
        """Selects the top N most important stories from the clusters, based on interests.

        When `articles_by_id` is provided, each cluster is enriched with
        provenance signals (distinct outlets, URL sections), advertorial
        detection, and a low_consequence flag for foreign official pay trivia.
        Advertorial/branded/product-PR clusters are hard-dropped before the
        LLM ever sees them (when `drop_advertorials`). Remaining clusters are
        annotated with outlet count and optional Flags so the model can prefer
        corroborated stories and skip near-duplicate or low-consequence events.

        When ``TYPESAFE_API_KEY`` is set, Jev classifies section, genre, and
        deal/lifestyle in one call per story before this prompt, and confirms
        cross-section duplicates only in the cosine band under the threshold.
        A missing key or a failed call leaves this path unchanged.

        After the LLM returns, ``enforce_selection`` hard-caps per category,
        collapses near-duplicate events into the most specific section
        (topic-summary embeddings, same cosine threshold as cross-day dedup),
        fills category mins from leftover harvest-category clusters that are
        not the same event, then trims to ``global_max`` without dropping
        below those mins when possible. Prompts alone are not trusted (models
        have collapsed everything into ``argentina``, and have narrated one
        incident under both Mundo and Ciberseguridad).
        """
        if not clusters:
            return []

        from src.core.jev_filter import annotate_clusters, ask_same_events, open_jev_session

        session = open_jev_session()
        try:
            return self._select_top_stories_with_jev(
                clusters,
                interests_map=interests_map,
                articles_by_id=articles_by_id,
                signal_config=signal_config,
                drop_advertorials=drop_advertorials,
                console=console,
                limits=limits,
                session=session,
                annotate_clusters=annotate_clusters,
                ask_same_events=ask_same_events,
            )
        finally:
            if session is not None:
                session.close()

    def _select_top_stories_with_jev(
        self,
        clusters,
        *,
        interests_map,
        articles_by_id,
        signal_config,
        drop_advertorials,
        console,
        limits,
        session,
        annotate_clusters,
        ask_same_events,
    ) -> List[SelectedStory]:
        if session is not None:
            try:
                annotate_clusters(
                    clusters,
                    articles_by_id or {},
                    session=session,
                    categories=interests_map or None,
                )
            except Exception as exc:
                logger.warning("Jev annotation failed (%s); keeping the existing filter", exc)

        drop_stats: Dict[str, int] = {}
        clusters_input, dropped = iter_selection_cluster_lines(
            clusters,
            articles_by_id=articles_by_id,
            signal_config=signal_config,
            drop_advertorials=drop_advertorials,
            console=console,
            drop_stats=drop_stats,
        )
        if dropped:
            breakdown = ", ".join(f"{k}={v}" for k, v in sorted(drop_stats.items()))
            logger.info(f"Dropped {dropped} cluster(s) before selection ({breakdown})")
            if console:
                console.print(
                    f"  [yellow]Dropped {dropped} noise cluster(s) before selection[/yellow] "
                    f"[dim]({breakdown})[/dim]"
                )

        clusters_text = "\\n".join(clusters_input)
        interests_json = json.dumps(interests_map, indent=2, ensure_ascii=False)
        
        parser = PydanticOutputParser(pydantic_object=SelectionOutput)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", SELECTION_SYSTEM_PROMPT),
            ("user", SELECTION_USER_PROMPT),
        ])

        from src.core.selection_limits import (
            SelectionLimits,
            embeddings_by_cluster_id,
            enforce_selection,
            infer_cluster_category,
        )

        effective = limits or SelectionLimits(
            category_order=list(interests_map.keys()),
        )
        # Same MiniLM space as cross-day dedup. Empty dict → quota logic only.
        # Instances built with __new__ (unit-test doubles) have no model name
        # and must not download MiniLM just to enforce the category cap.
        model_name = getattr(self, "_embedding_model_name", None)
        story_embeddings = (
            embeddings_by_cluster_id(clusters, model_name=model_name)
            if model_name
            else {}
        )
        same_event_scores = None
        if session is not None:
            by_id = {c.id: c for c in clusters}

            def same_event_scores(anchor_id, candidate_ids, _by_id=by_id, _session=session):
                anchor = _by_id.get(anchor_id)
                if anchor is None:
                    return {}
                cands = [_by_id[cid] for cid in candidate_ids if cid in _by_id]
                return ask_same_events(_session, anchor, cands, articles_by_id or {})

        invoke_input = {
            "categories_list": list(interests_map.keys()),
            "category_order": ", ".join(effective.category_order or list(interests_map.keys())),
            "max_per_category": effective.max_per_category,
            "min_per_category": effective.min_per_category,
            "global_max": effective.prompt_ceiling(),
            "interests_json": interests_json,
            "clusters_text": clusters_text,
            "format_instructions": parser.get_format_instructions(),
        }

        try:
            logger.info(
                f"Selecting stories from {len(clusters)} clusters "
                f"(min {effective.min_per_category} / max {effective.max_per_category} "
                f"per category; global_max={effective.prompt_ceiling()})..."
            )
            result = self._pool.invoke(
                lambda p: (prompt | p.llm | parser).invoke(invoke_input),
                error_prefix="Story selection: ",
            )
            selected = result.selected_stories
            selected = enforce_selection(
                selected,
                clusters,
                limits=effective,
                articles_by_id=articles_by_id,
                signal_config=signal_config,
                embeddings=story_embeddings,
                same_event_scores=same_event_scores,
            )
            hist = {}
            for s in selected:
                hist[s.category] = hist.get(s.category, 0) + 1
            logger.info(f"Selection after caps/mins: n={len(selected)} {hist}")
            return selected
        except Exception as e:
            logger.error(f"Selection failed: {e}")
            sorted_clusters = sorted(clusters, key=lambda x: len(x.article_ids), reverse=True)
            fallback = [
                SelectedStory(
                    cluster_id=c.id,
                    category=infer_cluster_category(c, articles_by_id) or "general",
                    reason="Fallback",
                )
                for c in sorted_clusters
            ]
            return enforce_selection(
                fallback,
                clusters,
                limits=effective,
                articles_by_id=articles_by_id,
                signal_config=signal_config,
                embeddings=story_embeddings,
                same_event_scores=same_event_scores,
            )

    def get_articles_for_cluster(self, cluster: NewsCluster, all_articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Helper to retrieve full article objects for a cluster."""
        cluster_articles = []
        for art in all_articles:
            if art['temp_id'] in cluster.article_ids:
                cluster_articles.append(art)
        return cluster_articles
