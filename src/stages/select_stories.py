import argparse
import os
import json
import logging
from collections import Counter
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel

from src.core.llm_cluster_maker import LLMClusterMaker, load_all_articles
from src.core.harvest_utils import load_config
from src.core.llm_cluster_maker import NewsCluster
from src.core.selection_limits import load_selection_limits
from src.core.story_signals import SignalConfig

logger = logging.getLogger("news_briefing")
console = Console()

def get_latest_harvest_dir():
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None

def run_select(target_dir: str = None):
    """
    Runs the selection stage specifically.
    """
    load_dotenv()
    
    if not target_dir:
        target_dir = get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None
    
    console.print(Panel(f"[bold blue]Starting Select Stage[/bold blue]\nTarget: [yellow]{target_dir}[/yellow]", title="News Briefing"))
    
    clusters_file = os.path.join(target_dir, "clusters.json")
    if not os.path.exists(clusters_file):
        console.print(f"[bold red]Clusters file not found: {clusters_file}[/bold red]")
        console.print("Please run the cluster stage first.")
        return None
        
    try:
        with open(clusters_file, "r") as f:
            clusters_data = json.load(f)
        clusters = [NewsCluster(**c) for c in clusters_data]
    except Exception as e:
        console.print(f"[bold red]Failed to load clusters.json: {e}[/bold red]")
        return None

    config = load_config()
    categories_config = config.get("categories", {})
    limits = load_selection_limits(config)

    # Build Interests Map
    interests_map = {}
    for cat_key, cat_data in categories_config.items():
        interests = cat_data.get("interests")
        if interests:
            interests_map[cat_key] = interests

    # Load raw articles to derive per-cluster provenance signals (distinct
    # outlets, URL sections) and detect advertorial/branded content. The
    # temp_id assignment is deterministic for a given harvest dir, so it lines
    # up with the article_ids stored in clusters.json.
    articles = load_all_articles(target_dir)
    articles_by_id = {a["temp_id"]: a for a in articles}
    signal_config = SignalConfig(config.get("selection", {}))

    curator = LLMClusterMaker()

    # 3. Select Globally
    console.rule("[bold cyan]Step 3: Selecting Top Stories[/bold cyan]")
    console.print(
        f"Selecting stories "
        f"(≥{limits.min_per_category} / ≤{limits.max_per_category} per category; "
        f"global_max={limits.prompt_ceiling()})..."
    )

    selected_stories = curator.select_top_stories(
        clusters,
        limits.prompt_ceiling(),
        interests_map,
        articles_by_id=articles_by_id,
        signal_config=signal_config,
        console=console,
        limits=limits,
    )
    hist = Counter(s.category for s in selected_stories)
    hist_txt = ", ".join(f"{k}={v}" for k, v in hist.items()) or "none"
    console.print(f"Selected {len(selected_stories)} stories for the briefing ({hist_txt}).")
    
    # Save the intermediate state
    output_path = os.path.join(target_dir, "selections.json")
    try:
        data = [s.model_dump() for s in selected_stories]
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        console.print(f"[bold green]Saved selections to:[/bold green] [underline]{output_path}[/underline]")
    except Exception as e:
        logger.error(f"Failed to save selections.json: {e}")
        console.print(f"[bold red]Failed to save selections.json: {e}[/bold red]")
        return None

    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the news selection stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    args = parser.parse_args()
    
    run_select(args.dir)
