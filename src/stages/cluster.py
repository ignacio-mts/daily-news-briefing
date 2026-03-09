import argparse
import os
import json
import logging
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel

from src.core.llm_cluster_maker import LLMClusterMaker, load_all_articles

logger = logging.getLogger("news_briefing")
console = Console()

def get_latest_harvest_dir():
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None

def run_cluster(target_dir: str = None, strategy: str = "local_embeddings"):
    """
    Runs the clustering stage specifically.
    """
    load_dotenv()
    
    if not target_dir:
        target_dir = get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None
    
    console.print(Panel(f"[bold blue]Starting Cluster Stage[/bold blue]\nTarget: [yellow]{target_dir}[/yellow]", title="News Briefing"))
    
    curator = LLMClusterMaker()
    
    # 1. Load ALL Articles
    console.rule("[bold cyan]Step 1: Loading Articles[/bold cyan]")
    articles = load_all_articles(target_dir)
    if not articles:
        console.print(f"[bold red]No articles found in {target_dir}[/bold red]")
        return None
        
    console.print(f"Loaded {len(articles)} articles from all categories.")
    
    # 2. Cluster Globally
    console.rule(f"[bold cyan]Step 2: Clustering globally (Strategy: {strategy})[/bold cyan]")
    clusters = curator.cluster_articles(articles, strategy, console=console)
    
    console.print(f"Found [bold green]{len(clusters)}[/bold green] unique event clusters.")
    
    # Save the intermediate state
    output_path = os.path.join(target_dir, "clusters.json")
    try:
        data = [c.model_dump() for c in clusters]
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        console.print(f"[bold green]Saved clusters to:[/bold green] [underline]{output_path}[/underline]")
    except Exception as e:
        logger.error(f"Failed to save clusters.json: {e}")
        console.print(f"[bold red]Failed to save clusters.json: {e}[/bold red]")
        return None

    return target_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the news clustering stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    parser.add_argument("--strategy", type=str, default="local_embeddings", choices=["local_embeddings", "llm"], help="The clustering strategy to use.")
    args = parser.parse_args()
    
    run_cluster(args.dir, args.strategy)
