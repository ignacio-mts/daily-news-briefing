import os
import logging
import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import time
from rich.console import Console as RichConsole
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

# Setup logging
logger = logging.getLogger("news_briefing")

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
    def __init__(self, model_name: str = "gemini-flash-latest"):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")
        
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.0
        )

    import time
    import random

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

    def cluster_articles(self, articles: List[Dict[str, Any]], console: Optional["RichConsole"] = None) -> List[NewsCluster]:
        """Clusters articles into stories using LLM, batched to avoid rate limits."""
        if not articles:
            return []

        BATCH_SIZE = 40
        COOLDOWN_SECS = 10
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
        
        logger.info(f"Clustering {len(articles)} articles in {len(chunks)} batches...")
        if console:
            console.print(f"[bold cyan]  📦 Clustering [yellow]{len(articles)}[/yellow] articles across [yellow]{len(chunks)}[/yellow] batch(es) of up to {BATCH_SIZE} each.[/bold cyan]")
        
        for i, chunk in enumerate(chunks):
            articles_input = []
            for a in chunk:
                summary = a.get("summary", "")[:200]
                category = a.get("category", "general")
                articles_input.append(f"ID: {a['temp_id']}\nCategory: {category}\nTitle: {a.get('title')}\nSource: {a.get('source')}\nSummary: {summary}\n")
            
            articles_text = "\n---\n".join(articles_input)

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

            # Cooldown between batches (skip after the last one)
            if i < len(chunks) - 1:
                if console:
                    with Progress(
                        SpinnerColumn(),
                        TextColumn("[cyan]  ⏳ Cooldown before next batch..."),
                        BarColumn(),
                        TextColumn("[cyan]{task.completed}s / {task.total}s"),
                        transient=True,
                        console=console,
                    ) as progress:
                        task = progress.add_task("", total=COOLDOWN_SECS)
                        for _ in range(COOLDOWN_SECS):
                            time.sleep(1)
                            progress.advance(task)
                else:
                    time.sleep(COOLDOWN_SECS)
                
        # Sanitize IDs to 4-digit format sequentially
        for idx, cluster in enumerate(all_clusters, start=1):
            cluster.id = f"{idx:04d}"

        if console:
            console.rule("[bold green]Clustering Complete[/bold green]")
            console.print(f"  🎉 Total clusters found: [bold green]{len(all_clusters)}[/bold green]")
            
        return all_clusters

    def select_top_stories(self, clusters: List[NewsCluster], max_stories: int = 25, interests_map: Dict[str, str] = {}) -> List[SelectedStory]:
        """Selects the top N most important stories from the clusters, based on interests."""
        if not clusters:
            return []
        
        clusters_input = []
        for c in clusters:
            clusters_input.append(f"ClusterID: {c.id}\nTopic: {c.topic_summary}\nArticle Count: {len(c.article_ids)}")
            
        clusters_text = "\n".join(clusters_input)
        interests_json = json.dumps(interests_map, indent=2, ensure_ascii=False)
        
        parser = PydanticOutputParser(pydantic_object=SelectionOutput)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert Editor-in-Chief. Your task is to select the most important stories for a daily briefing."),
            ("user", """Here is a list of news clusters (stories) from multiple batches, so there may be DUPLICATES (same story appeared in different batches).
            
            Task:
            1. Consolidate duplicates: If multiple clusters refer to the exact same event, treat them as one.
            2. You MUST select EXACTLY {max_stories} stories total.
            3. **Assign a Category**: For each selected story, assign it to one of the following categories based on its content: {categories_list}.
            4. **Prioritize Interests**: Use the following interests map to decide what is important for each category:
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
