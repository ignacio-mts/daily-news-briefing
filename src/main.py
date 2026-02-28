import argparse
import os
import logging
from datetime import datetime
from dotenv import load_dotenv
from src.tools.harvest import fetch_category_news, load_config
from src.curator import Curator, load_all_articles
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
        return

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
        return

    from concurrent.futures import ThreadPoolExecutor, as_completed
    from rich.progress import MofNCompleteColumn, TimeElapsedColumn, SpinnerColumn, TextColumn, BarColumn
    
    # Calculate total sources for progress bar
    total_sources = 0
    for cat in categories:
        feeds = categories_config.get(cat, {}).get("feeds", [])
        if not feeds:
            feeds = rss_config.get(cat, [])
        total_sources += len(feeds)

    console.print(f"Harvesting {total_sources} sources from {len(categories)} categories...")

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
    
    def process_category(category):
        display_name = categories_config.get(category, {}).get("display_name", category)
        
        def on_source_done(source_name, count, error_msg=None):
             progress.advance(overall_task)
             if error_msg:
                 # Truncate error for one-line display
                 short_err = (error_msg[:50] + '...') if len(error_msg) > 50 else error_msg
                 progress.console.print(f"[red]❌ {source_name}[/red] ({display_name}): {short_err}")
             else:
                 progress.console.print(f"[green]✅ {source_name}[/green] ({display_name}): [bold]{count}[/bold] articles")
        
        try:
            results = fetch_category_news(category, on_progress=on_source_done)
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
            futures = {executor.submit(process_category, cat): cat for cat in categories}
            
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
    Runs the curator pipeline: Global Cluster -> Global Select -> Write -> Publish.
    """
    if not target_dir:
        target_dir = get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return
    
    console.print(Panel(f"[bold blue]Starting Curator (Global Pipeline)[/bold blue]\nTarget: [yellow]{target_dir}[/yellow]", title="News Briefing"))
    
    config = load_config()
    
    # Prepare Config Data
    project_config = config.get("project", {})
    categories_config = config.get("categories", {})
    global_max_stories = project_config.get("global_max_stories", 25)
    language = project_config.get("language", "English")
    
    # Build Interests Map
    interests_map = {}
    for cat_key, cat_data in categories_config.items():
        interests = cat_data.get("interests")
        if interests:
            interests_map[cat_key] = interests

    curator = Curator()
    editor = Editor()
    publisher = Publisher()
    
    import time
    
    # 1. Load ALL Articles
    console.rule("[bold cyan]Step 1: Loading & Clustering[/bold cyan]")
    articles = load_all_articles(target_dir)
    if not articles:
        console.print(f"[bold red]No articles found in {target_dir}[/bold red]")
        return
        
    console.print(f"Loaded {len(articles)} articles from all categories.")
    
    # 2. Cluster Globally
    with console.status("[bold green]Clustering globally...[/bold green]"):
        clusters = curator.cluster_articles(articles)
    console.print(f"Found {len(clusters)} unique event clusters.")
    
    # 3. Select Globally
    console.rule("[bold cyan]Step 2: Selecting Top Stories[/bold cyan]")
    console.print(f"Selecting top {global_max_stories} stories based on interests...")
    
    selected_stories = curator.select_top_stories(clusters, global_max_stories, interests_map)
    
    console.print(f"Selected {len(selected_stories)} stories for the briefing.")
    
    # 4. Write Stories
    console.rule("[bold cyan]Step 3: Writing Briefing[/bold cyan]")
    
    final_content = {}
    
    # Group selected stories by assigned category
    # Initialize with all categories so they appear in order even if empty
    project_order = project_config.get("category_order", [])
    if not project_order:
        project_order = list(categories_config.keys())
        
    for cat in project_order:
        final_content[cat] = []
        
    # Also handle 'general' or others if LLM invents them
    # We will map unknown categories to 'world_news' or create new keys
    
    total_to_write = len(selected_stories)
    
    for i, sel_story in enumerate(selected_stories):
        cluster = next((c for c in clusters if c.id == sel_story.cluster_id), None)
        if not cluster:
            continue
            
        cluster_arts = curator.get_articles_for_cluster(cluster, articles)
        display_category = sel_story.category
        
        # Verify category exists in config, otherwise default or add
        if display_category not in final_content:
             # Try to normalize or fuzzy match? For now, just add it if missing from order list
             if display_category not in final_content:
                 final_content[display_category] = []
        
        console.print(f"  • Writing story {i+1}/{total_to_write} ([magenta]{display_category}[/magenta]): {cluster.topic_summary[:60]}...")
        
        try:
            briefing_item = editor.write_story(cluster_arts, language=language)
            final_content[display_category].append(briefing_item)
            # Rate limit spacing
            time.sleep(5) 
        except Exception as e:
            logger.error(f"Error writing story for {sel_story.cluster_id}: {e}")

    # 5. Publish
    console.rule("[bold cyan]Step 4: Publishing[/bold cyan]")
    timestamp_str = os.path.basename(target_dir) # YYYYMMDD-HHMMSS
    ts_formatted = timestamp_str[:13] 
    output_filename = f"briefing_{ts_formatted}.pdf"
    output_path = os.path.join(target_dir, output_filename)
    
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
