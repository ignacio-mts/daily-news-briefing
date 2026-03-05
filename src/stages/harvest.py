import os
import argparse
import logging
from datetime import datetime
from dotenv import load_dotenv

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, MofNCompleteColumn, TimeElapsedColumn, SpinnerColumn, TextColumn, BarColumn
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

from src.core.harvest_utils import fetch_category_news, load_config

# Configure rich logging
logging.basicConfig(
    level=logging.ERROR,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)]
)
logger = logging.getLogger("news_briefing")
logging.getLogger("trafilatura").setLevel(logging.CRITICAL)
console = Console()

def run_harvester(sources: List[str] = None):
    """
    Runs the harvester programmatically.
    """
    load_dotenv()
            
    # Generate and set timestamp
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    os.environ["HARVEST_TIMESTAMP"] = timestamp
    
    if sources:
        console.print(f"[bold yellow]Running with specific sources: {', '.join(sources)}[/bold yellow]")
        
    console.print(Panel(f"[bold green]Starting Harvester[/bold green]\nTimestamp: [blue]{timestamp}[/blue]", title="News Briefing"))
    
    config = load_config()
    
    # Support both new 'categories' and old 'rss_sources'
    categories_config = config.get("categories", {})
    rss_config = config.get("rss_sources", {})
    
    # 1. Try to get explicit order from project config
    categories = config.get("project", {}).get("category_order", [])
    
    # 2. If not found, fall back to merging keys
    if not categories:
        categories = list(set(list(categories_config.keys()) + list(rss_config.keys())))
    
    if not categories:
        console.print("[bold red]No categories found in config.yaml![/bold red]")
        return None

    # 3. Compile a master list of all (category, source) mappings to respect global filter
    all_sources = []
    
    # Pre-process sources list for faster case-insensitive lookup
    lower_sources = [s.lower() for s in sources] if sources else None
    
    for cat in categories:
        feeds = categories_config.get(cat, {}).get("feeds", [])
        if not feeds:
            feeds = rss_config.get(cat, [])
        for feed in feeds:
            if lower_sources and feed["name"].lower() not in lower_sources:
                continue
            all_sources.append({"category": cat, "source_config": feed})

    total_sources = len(all_sources)
    
    if total_sources == 0:
        console.print("[bold red]No RSS sources found to harvest![/bold red]")
        return None

    # Group back by category for threaded execution
    categories_to_fetch = {}
    for item in all_sources:
        cat = item["category"]
        if cat not in categories_to_fetch:
            categories_to_fetch[cat] = []
        categories_to_fetch[cat].append(item["source_config"])

    console.print(f"Harvesting {total_sources} sources from {len(categories_to_fetch)} categories...")

    # Define progress layout
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        expand=True
    )

    overall_task = progress.add_task("[bold green]Harvesting...", total=total_sources)
    def process_category(category, specific_sources):
        display_name = categories_config.get(category, {}).get("display_name", category)
        
        def on_source_done(source_name, count, error_msg=None):
             progress.advance(overall_task)
             if error_msg:
                 short_err = (error_msg[:50] + '...') if len(error_msg) > 50 else error_msg
                 progress.console.print(f"[red]❌ {source_name}[/red] ({display_name}): {short_err}")
             else:
                 progress.console.print(f"[green]✅ {source_name}[/green] ({display_name}): [bold]{count}[/bold] articles")
        
        try:
            results = fetch_category_news(category, sources_override=specific_sources, on_progress=on_source_done)
            count = sum(r['count'] for r in results)
            return category, count, results
        except Exception as e:
            logger.error(f"Failed to harvest {category}: {e}")
            return category, 0, []

    # Run in parallel
    total_articles = 0
    results_map = {}
    all_issues = []
    
    with progress:
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {executor.submit(process_category, cat, sources): cat for cat, sources in categories_to_fetch.items()}
            
            for future in as_completed(futures):
                cat, count, res_list = future.result()
                total_articles += count
                results_map[cat] = count
                
                # Collect issues
                for r in res_list:
                    # Feed errors
                    if r.get('error'):
                        all_issues.append({
                            "category": categories_config.get(cat, {}).get("display_name", cat),
                            "source": r['source'],
                            "error": r['error']
                        })
                    
                    # Article errors
                    if r.get('article_errors'):
                        for ae in r['article_errors']:
                            all_issues.append({
                                "category": categories_config.get(cat, {}).get("display_name", cat),
                                "source": r['source'],
                                "error": ae
                            })

    # Summary Table
    table = Table(title="Harvest Summary")
    table.add_column("Category", style="cyan")
    table.add_column("Articles", justify="right", style="magenta")

    for cat in categories:
        display_name = categories_config.get(cat, {}).get("display_name", cat)
        count = results_map.get(cat, 0)
        table.add_row(display_name, str(count))

    table.add_section()
    table.add_row("Total", str(total_articles))

    console.print("\n")
    console.print(table)
    
    # Issues Table
    if all_issues:
        console.print("\n")
        issue_table = Table(title="Harvest Issues", style="red")
        issue_table.add_column("Category", style="cyan")
        issue_table.add_column("Source", style="yellow")
        issue_table.add_column("Error", style="red")
        
        for issue in all_issues:
            issue_table.add_row(issue["category"], issue["source"], issue["error"])
        
        console.print(issue_table)
        
    target_dir = f"workspace/raw_news/{timestamp}"
    console.print(f"\n[bold]News saved to:[/bold] [underline]{target_dir}[/underline]")
    return target_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the news harvester stage directly.")
    parser.add_argument("--sources", nargs='+', help="Optional specific source exact names to harvest.")
    args = parser.parse_args()
    
    run_harvester(args.sources)
