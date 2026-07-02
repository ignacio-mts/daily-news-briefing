import argparse
import os
import json
import logging
import time
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.live import Live

from src.core.llm_editor import LLMEditor, BriefingItem
from src.core.llm_cluster_maker import load_all_articles, NewsCluster, SelectedStory
from src.core.harvest_utils import load_config
from src.core.provider_pool import recommended_max_workers

logger = logging.getLogger("news_briefing")
console = Console()

def get_latest_harvest_dir():
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None

def run_redact(target_dir: str = None):
    """
    Runs the redact stage specifically.
    """
    load_dotenv()
    
    if not target_dir:
        target_dir = get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None
    
    console.print(Panel(f"[bold blue]Starting Redact Stage[/bold blue]\nTarget: [yellow]{target_dir}[/yellow]", title="News Briefing"))
    
    # Load required previous states
    clusters_file = os.path.join(target_dir, "clusters.json")
    selections_file = os.path.join(target_dir, "selections.json")
    
    if not os.path.exists(clusters_file) or not os.path.exists(selections_file):
        console.print("[bold red]Missing previous state files (clusters.json or selections.json)[/bold red]")
        console.print("Please run the cluster and select stages first.")
        return None
        
    try:
        with open(clusters_file, "r") as f:
            clusters = [NewsCluster(**c) for c in json.load(f)]
        with open(selections_file, "r") as f:
            selected_stories = [SelectedStory(**s) for s in json.load(f)]
    except Exception as e:
        console.print(f"[bold red]Failed to load state files: {e}[/bold red]")
        return None

    # Load All Articles to retrieve raw context
    articles = load_all_articles(target_dir)
    if not articles:
        console.print(f"[bold red]No articles found in {target_dir}[/bold red]")
        return None

    config = load_config()
    project_config = config.get("project", {})
    categories_config = config.get("categories", {})
    language = project_config.get("language", "English")
    reader_profile = project_config.get("reader_profile", "")

    editor = LLMEditor()
    
    # Needs LLMClusterMaker method, so let's import the helper function or LLMClusterMaker
    from src.core.llm_cluster_maker import LLMClusterMaker
    curator = LLMClusterMaker()
    
    total_to_write = len(selected_stories)
    console.rule(f"[bold cyan]Step 4: Writing Briefing ({total_to_write} stories)[/bold cyan]")
    
    final_content = {}
    
    project_order = project_config.get("category_order", [])
    if not project_order:
        project_order = list(categories_config.keys())
        
    for cat in project_order:
        final_content[cat] = []
        
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # State tracking
    stories_state = {
        i: {
            "status": "pending",
            "category": sel_story.category,
            "topic": next((c.topic_summary[:60] + "..." for c in clusters if c.id == sel_story.cluster_id), "Unknown"),
            "cluster_id": sel_story.cluster_id,
            "error": None,
            "briefing_item": None,
            "sel_story": sel_story
        }
        for i, sel_story in enumerate(selected_stories)
    }

    def generate_table():
        table = Table(title="Live Redaction Status")
        table.add_column("#", justify="right", style="dim")
        table.add_column("Category", style="cyan")
        table.add_column("Topic", style="yellow")
        table.add_column("Status", style="white")

        for i in range(total_to_write):
            st = stories_state[i]
            
            status_text = ""
            if st["status"] == "pending":
                status_text = "[dim]Pending...[/dim]"
            elif st["status"] == "writing":
                status_text = "[blue]Writing...[/blue]"
            elif st["status"] == "done":
                status_text = "[green]✅ Done[/green]"
            elif st["status"] == "error":
                status_text = f"[red]❌ Error: {st['error'][:30]}...[/red]"
                
            table.add_row(str(i+1), st["category"], st["topic"], status_text)
            
        return table

    def _write_single_story(i):
        st = stories_state[i]
        sel_story = st["sel_story"]
        cluster = next((c for c in clusters if c.id == sel_story.cluster_id), None)
        if not cluster:
            st["status"] = "error"
            st["error"] = "Cluster not found"
            return i
            
        cluster_arts = curator.get_articles_for_cluster(cluster, articles)
        
        try:
            briefing_item = editor.write_story(
                cluster_arts, language=language, reader_profile=reader_profile
            )
            st["briefing_item"] = briefing_item
            st["status"] = "done"
        except Exception as e:
            logger.error(f"Error writing story for {sel_story.cluster_id}: {e}")
            st["status"] = "error"
            st["error"] = str(e)
            
        return i

    with Live(generate_table(), refresh_per_second=4, console=console) as live:
        # Every worker fires an OpenRouter LLM call. OpenRouter caps a key's
        # rate at ~1 req/s per USD of balance, so size the pool to the account's
        # actual allowance (falling back to 4 if it can't be read). Bursts of 15
        # used to trip 429 storms that cascaded into pool rotation + backoff,
        # ballooning this stage from ~12 min to 40-70 min on throttled days.
        workers = recommended_max_workers(default=4, cap=8)
        logger.info(f"Redact: writing {total_to_write} stories with {workers} concurrent workers.")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for i in range(total_to_write):
                stories_state[i]["status"] = "writing"
                future = executor.submit(_write_single_story, i)
                futures[future] = i
                
            live.update(generate_table())
                
            for future in as_completed(futures):
                future.result() # This updates the state dict
                live.update(generate_table())
                
    # Reconstruct results in original order
    for i in range(total_to_write):
        st = stories_state[i]
        if st["briefing_item"]:
            display_category = st["category"]
            if display_category not in final_content:
                final_content[display_category] = []
            final_content[display_category].append(st["briefing_item"])

    # Save Redactions state
    output_path = os.path.join(target_dir, "redactions.json")
    try:
        # Convert dictionary format to JSON-serializable
        serializable_content = {k: [item.model_dump() for item in v] for k, v in final_content.items()}
        with open(output_path, "w") as f:
            json.dump(serializable_content, f, indent=2, ensure_ascii=False)
        console.print(f"[bold green]Saved redactions to:[/bold green] [underline]{output_path}[/underline]")
    except Exception as e:
        logger.error(f"Failed to save redactions.json: {e}")
        console.print(f"[bold red]Failed to save redactions.json: {e}[/bold red]")
        return None

    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the news redact stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    args = parser.parse_args()
    
    run_redact(args.dir)
