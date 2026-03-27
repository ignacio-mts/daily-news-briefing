import os
import logging
import json
import threading
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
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

# Setup logging
logger = logging.getLogger("news_briefing")


# ---------------------------------------------------------------------------
# Provider pool — extensible circuit breaker with time-based recovery
# ---------------------------------------------------------------------------

class _ProviderEntry:
    """One LLM provider tracked by the pool."""

    def __init__(self, llm, name: str):
        self.llm = llm
        self.name = name
        self._failed_at: Optional[float] = None

    @property
    def is_available(self) -> bool:
        return self._failed_at is None

    @property
    def failed_at(self) -> Optional[float]:
        return self._failed_at

    def mark_failed(self):
        self._failed_at = time.time()

    def recover(self):
        self._failed_at = None


class _ProviderPool:
    """Thread-safe provider pool with circuit breaker and RPM recovery.

    Rotation policy:
      1. Try the active provider.
      2. On 429: mark it failed, advance to the next available provider.
      3. If all providers are failed: wait until RECOVERY_WAIT seconds have
         elapsed since the *earliest* failure (RPM window resets), then mark
         all as recovered and allow one more full rotation.
      4. If all providers fail again after recovery: raise — daily quota hit.

    To add a new provider: append a _ProviderEntry to the list passed at init.
    """

    RECOVERY_WAIT = 60  # seconds — typical RPM window

    def __init__(self, providers: List["_ProviderEntry"]):
        self._providers = providers
        self._lock = threading.Lock()
        self._active_idx = 0

    def get_active(self) -> Optional["_ProviderEntry"]:
        """Return the current active provider, or None if all are failed."""
        with self._lock:
            for i in range(len(self._providers)):
                idx = (self._active_idx + i) % len(self._providers)
                if self._providers[idx].is_available:
                    self._active_idx = idx
                    return self._providers[idx]
            return None

    def on_rate_limit(self, failed: "_ProviderEntry") -> Optional["_ProviderEntry"]:
        """Mark *failed* as rate-limited and return the next available provider.

        If another thread already marked it failed, just return whatever is
        currently active. Returns None when all providers are exhausted.
        """
        with self._lock:
            if not failed.is_available:
                # Another thread already handled this — return current active
                for i in range(len(self._providers)):
                    idx = (self._active_idx + i) % len(self._providers)
                    if self._providers[idx].is_available:
                        self._active_idx = idx
                        return self._providers[idx]
                return None

            failed.mark_failed()
            logger.warning(f"Circuit breaker: {failed.name} rate limited.")
            for i in range(1, len(self._providers) + 1):
                idx = (self._active_idx + i) % len(self._providers)
                if self._providers[idx].is_available:
                    self._active_idx = idx
                    logger.warning(f"  → Switching to {self._providers[idx].name} for remaining batches.")
                    return self._providers[idx]
            return None

    def wait_for_recovery(self):
        """Block until ALL providers' RPM windows have reset, then mark all as recovered.

        Waits from the LATEST failure so every provider gets the full RECOVERY_WAIT
        before being retried. (Waiting from the earliest would leave the last-failed
        provider with less than its full window.)
        """
        with self._lock:
            if any(p.is_available for p in self._providers):
                return
            latest = max(p.failed_at for p in self._providers if p.failed_at is not None)

        elapsed = time.time() - latest
        wait = self.RECOVERY_WAIT - elapsed
        if wait > 0:
            logger.warning(f"All LLM providers rate limited. Waiting {wait:.0f}s for RPM window reset...")
            time.sleep(wait)

        with self._lock:
            for p in self._providers:
                p.recover()
            self._active_idx = 0
        logger.info("Recovery complete — retrying all providers.")

# --- Data Models ---
class ArticleRef(BaseModel):
    id: int = Field(description="The numeric ID of the article")
    title: str = Field(description="The title of the article")

class NewsCluster(BaseModel):
    id: str = Field(description="Unique 4-digit ID for the cluster (e.g., '0001')")
    topic_summary: str = Field(description="Brief 1-sentence summary of what this group of articles is about")
    article_ids: List[int] = Field(description="List of article IDs belonging to this cluster")

class ClusterList(BaseModel):
    clusters: List[NewsCluster] = Field(description="List of identified news clusters")

class ClusterSummaryItem(BaseModel):
    cluster_label: int = Field(description="The integer label of the cluster")
    topic_summary: str = Field(description="Clear, factual 1-sentence summary without clickbait")

class BatchClusterSummaries(BaseModel):
    summaries: List[ClusterSummaryItem] = Field(description="Summaries for each cluster in the batch")

class SelectedStory(BaseModel):
    cluster_id: str = Field(description="The ID of the selected cluster")
    category: str = Field(description="The best matching category for this story (e.g. 'argentina', 'technology')")
    reason: str = Field(description="Why this story was selected (matches interest X, major event, etc.)")

class SelectionOutput(BaseModel):
    selected_stories: List[SelectedStory] = Field(description="List of selected stories, ordered by importance")

# --- Curator Implementation ---

def load_all_articles(base_path: str) -> List[Dict[str, Any]]:
    """Loads all JSON articles from all categories, returning them with a temporary numeric ID."""
    articles = []
    if not os.path.exists(base_path):
        logger.warning(f"Base path not found: {base_path}")
        return []

    id_counter = 1
    ignore_files = {"clusters.json", "selections.json", "redactions.json"}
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
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.0
        )
        self._embedding_model_name = embedding_model_name
        self.embeddings_model = None  # lazy-loaded when local_embeddings strategy is used

        # Build the provider pool. Add more providers here to extend routing.
        providers: List[_ProviderEntry] = [_ProviderEntry(self.llm, "Gemini")]
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            providers.append(_ProviderEntry(
                ChatOpenAI(model="gpt-4o-mini", api_key=openai_key, temperature=0.0),
                "OpenAI",
            ))
        self._pool = _ProviderPool(providers)

    @staticmethod
    def _is_rate_limit_error(e: Exception) -> bool:
        s = str(e).upper()
        return "429" in s or "RESOURCE_EXHAUSTED" in s or "TOO MANY REQUESTS" in s or "RATE_LIMIT" in s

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

    def _get_batch_cluster_summaries(self, batch: Dict[int, List[Dict[str, Any]]]) -> Dict[int, str]:
        """Generate 1-sentence summaries for a batch of clusters in a single LLM call.

        Routing via _ProviderPool:
          - Try the active provider. On 429 → rotate to the next one immediately.
          - If all providers are exhausted → wait for RPM window reset (60s) and
            retry the full rotation once.
          - If all fail again after recovery → raise (daily quota exhausted).

        Raises on unrecoverable failure. Never returns clickbait original titles.
        """
        parser = PydanticOutputParser(pydantic_object=BatchClusterSummaries)
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an expert News Editor. For each cluster below, write a clear, factual "
                "1-sentence summary of what the story is about. Remove all clickbait language, "
                "vague teasers, and sensationalism. Use the cluster_label exactly as provided."
            )),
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

        def _invoke(provider: _ProviderEntry) -> Dict[int, str]:
            result = (prompt | provider.llm | parser).invoke(invoke_input)
            return {
                item.cluster_label: item.topic_summary
                for item in result.summaries
                if item.cluster_label in batch
            }

        # Each recovery cycle waits 60s and retries ALL providers. Allow up to
        # len(pool) cycles so every provider gets at least one retry-after-60s.
        # Only raise if all fail again after the maximum number of recovery attempts.
        MAX_RECOVERIES = len(self._pool._providers)
        recovery_count = 0
        while True:
            provider = self._pool.get_active()

            if provider is None:
                if recovery_count >= MAX_RECOVERIES:
                    raise Exception(
                        f"All LLM providers exhausted after {recovery_count} recovery attempt(s) — "
                        "daily quota likely reached."
                    )
                self._pool.wait_for_recovery()
                recovery_count += 1
                continue

            try:
                return _invoke(provider)
            except Exception as e:
                if self._is_rate_limit_error(e):
                    self._pool.on_rate_limit(provider)
                    # Loop: get_active() will return next provider or None
                else:
                    raise Exception(f"{provider.name} batch failed (non-rate-limit): {e}")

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
            
        # Group articles by category first to prevent cross-category merging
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
            
            # 1. Embeddings Generation
            texts_to_embed = []
            for a in cat_articles:
                # Combine title and a bit of the summary for the embedding text
                text = f"{a.get('title', '')}. {a.get('summary', '')[:200]}"
                texts_to_embed.append(text)
                
            if console:
                with console.status(f"[bold green]  📈 Generating local embeddings for {len(cat_articles)} articles...[/bold green]"):
                    embeddings = self.embeddings_model.encode(texts_to_embed)
            else:
                embeddings = self.embeddings_model.encode(texts_to_embed)
                
            # 2. Mathematical Clustering
            if console:
                with console.status(f"[bold green]  🧮 Running Agglomerative Clustering...[/bold green]"):
                    # Use cosine distance. Distance threshold of 0.3 means similarity > 0.7 are grouped. 
                    # Tweak `distance_threshold` to make clusters tighter (lower number) or looser (higher number)
                    clustering = AgglomerativeClustering(
                        n_clusters=None,
                        metric="cosine",
                        linkage="average",
                        distance_threshold=0.30 
                    )
                    labels = clustering.fit_predict(np.array(embeddings))
            else:
                clustering = AgglomerativeClustering(
                    n_clusters=None,
                    metric="cosine",
                    linkage="average",
                    distance_threshold=0.30 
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

            # Dict to collect label → summary across all batches
            summaries_map: Dict[int, str] = {}

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
                future_to_batch_idx = {
                    executor.submit(self._get_batch_cluster_summaries, batch): idx
                    for idx, batch in enumerate(batches)
                }
                for future in concurrent.futures.as_completed(future_to_batch_idx):
                    batch_idx = future_to_batch_idx[future]
                    # Let the exception propagate — no fallback to original titles
                    batch_summaries = future.result()
                    summaries_map.update(batch_summaries)
                    if console:
                        console.print(f"     [dim]✓ Batch {batch_idx + 1}/{n_batches} done[/dim]")

            # Retry any clusters the LLM omitted from its responses (model sometimes
            # drops items from large batches). One retry pass with smaller batches.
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
                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
                    retry_futures = {
                        executor.submit(self._get_batch_cluster_summaries, b): b
                        for b in retry_batches
                    }
                    for future in concurrent.futures.as_completed(retry_futures):
                        summaries_map.update(future.result())

                still_missing = [label for label in clusters_dict if label not in summaries_map]
                if still_missing:
                    raise Exception(
                        f"LLM response still missing summaries for {len(still_missing)} cluster(s) "
                        f"in category '{category}' after retry. Cannot fall back to original titles."
                    )

            for label, cluster_arts in clusters_dict.items():
                art_ids = [a['temp_id'] for a in cluster_arts]
                summary = summaries_map[label]
                nc = NewsCluster(
                    id="TEMP",
                    topic_summary=summary,
                    article_ids=art_ids
                )
                all_clusters.append(nc)
                if console:
                    console.print(f"     [dim]• {summary[:80]} ({len(art_ids)} articles)[/dim]")
                
        # 4. Sanitize IDs to 4-digit format sequentially across ALL categories
        for idx, cluster in enumerate(all_clusters, start=1):
            cluster.id = f"{idx:04d}"

        if console:
            console.rule("[bold green]Local Embedding Clustering Complete[/bold green]")
            console.print(f"  🎉 Total structural clusters found: [bold green]{len(all_clusters)}[/bold green]")
            
        return all_clusters

    def select_top_stories(self, clusters: List[NewsCluster], max_stories: int = 25, interests_map: Dict[str, str] = {}) -> List[SelectedStory]:
        """Selects the top N most important stories from the clusters, based on interests."""
        if not clusters:
            return []
        
        clusters_input = []
        for c in clusters:
            clusters_input.append(f"ClusterID: {c.id}\\nTopic: {c.topic_summary}\\nArticle Count: {len(c.article_ids)}")
            
        clusters_text = "\\n".join(clusters_input)
        interests_json = json.dumps(interests_map, indent=2, ensure_ascii=False)
        
        parser = PydanticOutputParser(pydantic_object=SelectionOutput)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert Editor-in-Chief. Your task is to select the most important stories for a daily briefing."),
            ("user", """Here is a list of news clusters (stories).
            
            Task:
            1. You MUST select EXACTLY {max_stories} stories total from the provided list. If you are provided fewer than {max_stories} stories, return all of them.
            2. **Assign a Category**: For each selected story, assign it to one of the following categories based on its content: {categories_list}.
            3. **Prioritize Interests**: Use the following interests map to decide what is important for each category:
            {interests_json}
            
            Clusters:
            {clusters_text}
            
            {format_instructions}
            """)
        ])

        chain = prompt | self.llm | parser

        try:
            logger.info(f"Selecting top {max_stories} stories from {len(clusters)} clusters...")
            result = self._retry_with_backoff(
                chain.invoke,
                input={
                    "max_stories": max_stories,
                    "categories_list": list(interests_map.keys()),
                    "interests_json": interests_json,
                    "clusters_text": clusters_text,
                    "format_instructions": parser.get_format_instructions()
                }
            )
            
            return result.selected_stories
        except Exception as e:
            logger.error(f"Selection failed: {e}")
            sorted_clusters = sorted(clusters, key=lambda x: len(x.article_ids), reverse=True)
            # Fallback: just return top N by size, assigned to 'general'
            return [SelectedStory(cluster_id=c.id, category="general", reason="Fallback") for c in sorted_clusters[:max_stories]]

    def get_articles_for_cluster(self, cluster: NewsCluster, all_articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Helper to retrieve full article objects for a cluster."""
        cluster_articles = []
        for art in all_articles:
            if art['temp_id'] in cluster.article_ids:
                cluster_articles.append(art)
        return cluster_articles
