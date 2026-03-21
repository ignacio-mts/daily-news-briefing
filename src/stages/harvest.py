import os
import argparse
import logging
from datetime import datetime
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, MofNCompleteColumn, TimeElapsedColumn, SpinnerColumn, TextColumn, BarColumn
from rich.live import Live
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

from src.core.harvest_utils import fetch_source, fetch_category_news, load_config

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
    timestamp = datetime.now(ZoneInfo("America/Buenos_Aires")).strftime("%Y%m%d-%H%M%S")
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

    console.print(f"Harvesting {total_sources} sources in parallel...")

    # State tracking
    sources_state = {
        item["source_config"]["name"]: {
            "status": "pending",
            "count": 0,
            "error": None,
            "category": item["category"],
            "category_display": categories_config.get(item["category"], {}).get("display_name", item["category"])
        }
        for item in all_sources
    }

    def generate_table():
        table = Table(title="Live Harvest Status")
        table.add_column("Category", style="cyan")
        table.add_column("Source", style="yellow")
        table.add_column("Status", style="white")
        table.add_column("Count/Error", style="magenta")

        # Sort by category_display, then source name for consistent view
        sorted_sources = sorted(all_sources, key=lambda x: (categories_config.get(x["category"], {}).get("display_name", x["category"]), x["source_config"]["name"]))
        
        for item in sorted_sources:
            name = item["source_config"]["name"]
            st = sources_state[name]
            
            status_text = ""
            if st["status"] == "pending":
                status_text = "[dim]Pending...[/dim]"
            elif st["status"] == "fetching":
                status_text = "[blue]Fetching...[/blue]"
            elif st["status"] == "done":
                status_text = "[green]✅ Done[/green]"
            elif st["status"] == "error":
                status_text = "[red]❌ Error[/red]"
                
            info_text = ""
            if st["status"] == "done":
                info_text = f"[bold]{st['count']}[/bold] articles"
            elif st["status"] == "error":
                short_err = (st['error'][:50] + '...') if len(st['error']) > 50 else st['error']
                info_text = f"[red]{short_err}[/red]"
                
            table.add_row(st["category_display"], name, status_text, info_text)
            
        return table

    # Run in parallel
    total_articles = 0
    results_map = {}
    all_issues = []
    
    with Live(generate_table(), refresh_per_second=4, console=console) as live:
        with ThreadPoolExecutor(max_workers=50) as executor:
            futures = {}
            for item in all_sources:
                name = item["source_config"]["name"]
                sources_state[name]["status"] = "fetching"
                future = executor.submit(fetch_source, item["category"], item["source_config"])
                futures[future] = item
                
            # Initial update to show everything as fetching
            live.update(generate_table())
                
            for future in as_completed(futures):
                item = futures[future]
                name = item["source_config"]["name"]
                cat = item["category"]
                
                try:
                    res = future.result()
                    sources_state[name]["count"] = res.get("count", 0)
                    if res.get("error"):
                        sources_state[name]["status"] = "error"
                        sources_state[name]["error"] = res["error"]
                        all_issues.append({
                            "category": sources_state[name]["category_display"],
                            "source": name,
                            "error": res["error"]
                        })
                    else:
                        sources_state[name]["status"] = "done"
                        
                    total_articles += res.get("count", 0)
                    results_map[cat] = results_map.get(cat, 0) + res.get("count", 0)
                    
                    if res.get('article_errors'):
                        for ae in res['article_errors']:
                            all_issues.append({
                                "category": sources_state[name]["category_display"],
                                "source": name,
                                "error": ae
                            })
                            
                except Exception as e:
                    sources_state[name]["status"] = "error"
                    sources_state[name]["error"] = str(e)
                    all_issues.append({
                        "category": sources_state[name]["category_display"],
                        "source": name,
                        "error": str(e)
                    })
                    
                live.update(generate_table())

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
