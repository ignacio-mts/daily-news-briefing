import argparse
import os
import json
import logging
import time
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel

from src.core.llm_editor import LLMEditor, BriefingItem
from src.core.llm_cluster_maker import load_all_articles, NewsCluster, SelectedStory
from src.core.harvest_utils import load_config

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

    editor = LLMEditor()
    
    # Needs LLMClusterMaker method, so let's import the helper function or LLMClusterMaker
    from src.core.llm_cluster_maker import LLMClusterMaker
    curator = LLMClusterMaker()
    
    console.rule("[bold cyan]Step 4: Writing Briefing[/bold cyan]")
    
    final_content = {}
    
    project_order = project_config.get("category_order", [])
    if not project_order:
        project_order = list(categories_config.keys())
        
    for cat in project_order:
        final_content[cat] = []
        
    total_to_write = len(selected_stories)
    from concurrent.futures import ThreadPoolExecutor

    def _write_single_story(arg):
        i, sel_story = arg
        cluster = next((c for c in clusters if c.id == sel_story.cluster_id), None)
        if not cluster:
            return None
            
        cluster_arts = curator.get_articles_for_cluster(cluster, articles)
        display_category = sel_story.category
        
        console.print(f"  • Writing story {i+1}/{total_to_write} ([magenta]{display_category}[/magenta]): {cluster.topic_summary[:60]}...")
        
        try:
            briefing_item = editor.write_story(cluster_arts, language=language)
            return display_category, briefing_item
        except Exception as e:
            logger.error(f"Error writing story for {sel_story.cluster_id}: {e}")
            return None

    # Use max_workers=5 and executor.map to guarantee results are returned in original input order
    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(_write_single_story, enumerate(selected_stories)))
        
    for res in results:
        if res:
            display_category, briefing_item = res
            if display_category not in final_content:
                final_content[display_category] = []
            final_content[display_category].append(briefing_item)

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
