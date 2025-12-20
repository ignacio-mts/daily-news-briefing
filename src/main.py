import argparse
import os
import logging
from datetime import datetime
from dotenv import load_dotenv
from src.tools.harvest import fetch_category_news, load_config
from src.curator import Curator, load_category_articles
from src.editor import Editor
from src.publisher import Publisher

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress

# Configure rich logging
logging.basicConfig(
    level=logging.ERROR, # Only show errors in logs to keep console clean
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)]
)
logger = logging.getLogger("news_briefing")
console = Console()

def run_harvester():
    """
    Runs the harvester programmatically.
    """
    # Generate and set timestamp
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    os.environ["HARVEST_TIMESTAMP"] = timestamp
    
    console.print(Panel(f"[bold green]Starting Harvester[/bold green]\nTimestamp: [blue]{timestamp}[/blue]", title="News Briefing"))
    
    config = load_config()
    rss_config = config.get("rss_sources", {})
    categories = list(rss_config.keys())
    
    if not categories:
        console.print("[bold red]No categories found in config.yaml![/bold red]")
        return

    total_articles = 0
    stats = []

    with console.status("[bold green]Harvesting news...[/bold green]") as status:
        for category in categories:
            status.update(f"[bold green]Harvesting category: {category}...[/bold green]")
            try:
                count = fetch_category_news(category)
                total_articles += count
                stats.append((category, count))
                console.print(f"✅ [bold]{category}[/bold]: {count} articles")
            except Exception as e:
                console.print(f"❌ [bold red]{category}[/bold]: Failed ({e})")
                stats.append((category, "Error"))

    # Summary Table
    table = Table(title="Harvest Summary")
    table.add_column("Category", style="cyan")
    table.add_column("Articles Fetched", justify="right", style="magenta")

    for cat, count in stats:
        table.add_row(cat, str(count))

    table.add_section()
    table.add_row("Total", str(total_articles))

    console.print("\n")
    console.print(table)
    console.print(f"\n[bold]News saved to:[/bold] [underline]workspace/raw_news/{timestamp}/[/underline]")

def get_latest_harvest_dir():
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None

def run_curator(target_dir: str = None):
    """
    Runs the curator pipeline: Cluster -> Select -> Write -> Publish.
    """
    if not target_dir:
        target_dir = get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return
    
    console.print(Panel(f"[bold blue]Starting Curator[/bold blue]\nTarget: [yellow]{target_dir}[/yellow]", title="News Briefing"))
    
    config = load_config()
    categories = config.get("project", {}).get("category_order", [])
    max_stories = config.get("project", {}).get("max_news_per_category", 7)
    
    language = config.get("project", {}).get("language", "English")

    if not categories:
        # Fallback to keys if order not specified
        categories = list(config.get("rss_sources", {}).keys())

    curator = Curator()
    editor = Editor()
    publisher = Publisher()
    
    final_content = {}
    
    import time

    for category in categories:
        console.rule(f"[bold cyan]Processing Category: {category}[/bold cyan]")
        
        # 1. Load Articles
        articles = load_category_articles(target_dir, category)
        if not articles:
            console.print(f"[yellow]No articles found for {category}[/yellow]")
            continue
            
        # 2. Cluster
        console.print(f"[bold]Step 1: Clustering[/bold] {len(articles)} articles...")
        clusters = curator.cluster_articles(articles)
        console.print(f"  • Found {len(clusters)} clusters.")
        
        # 3. Select
        console.print(f"[bold]Step 2: Selecting[/bold] top {max_stories} stories...")
        top_cluster_ids = curator.select_top_stories(clusters, max_stories)
        
        # 4. Write
        console.print(f"[bold]Step 3: Writing[/bold] stories...")
        stories = []
        for i, cid in enumerate(top_cluster_ids):
            cluster = next((c for c in clusters if c.id == cid), None)
            if not cluster: 
                continue
            
            cluster_arts = curator.get_articles_for_cluster(cluster, articles)
            console.print(f"  • Writing story {i+1}/{len(top_cluster_ids)} (Cluster {cid}) with {len(cluster_arts)} sources...")
            
            try:
                story = editor.write_story(cluster_arts, language=language)
                stories.append(story)
                # Rate limit spacing for writing
                time.sleep(10) 
            except Exception as e:
                logger.error(f"Error writing story for {cid}: {e}")

        final_content[category] = stories

    # 5. Publish
    timestamp_str = os.path.basename(target_dir) # YYYYMMDD-HHMMSS
    # Format to YYYYMMDD-HHMM
    ts_formatted = timestamp_str[:13] 
    output_filename = f"briefing_{ts_formatted}.pdf"
    output_path = os.path.join(target_dir, output_filename)
    
    console.print(f"\n[bold green]Generating PDF: {output_path}[/bold green]")
    if publisher.generate_pdf(final_content, output_path):
        console.print(Panel(f"[bold green]Briefing Ready![/bold green]\nPath: [blue]{output_path}[/blue]", title="Success"))
    else:
        console.print("[bold red]Failed to generate PDF.[/bold red]")

def main():
    # Load environment variables
    load_dotenv()
    
    parser = argparse.ArgumentParser(description="News Briefing CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Harvester command
    harvest_parser = subparsers.add_parser("harvest", help="Run the news harvester")
    
    # Curator command
    curate_parser = subparsers.add_parser("curate", help="Run the curator/editor pipeline")
    curate_parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    
    args = parser.parse_args()
    
    if args.command == "harvest":
        run_harvester()
    elif args.command == "curate":
        run_curator(args.dir)

if __name__ == "__main__":
    main()
