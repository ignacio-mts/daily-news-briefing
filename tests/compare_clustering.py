import os
import json
import time
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from src.core.llm_cluster_maker import LLMClusterMaker, load_all_articles
from src.stages.cluster import get_latest_harvest_dir

console = Console()

def run_comparison():
    load_dotenv()
    
    target_dir = get_latest_harvest_dir()
    if not target_dir:
        console.print("[bold red]No harvest directory found to run comparison on![/bold red]")
        return
        
    console.print(Panel(f"[bold blue]Clustering Strategy Comparison[/bold blue]\nTarget: [yellow]{target_dir}[/yellow]"))
    
    articles = load_all_articles(target_dir)
    if not articles:
        console.print(f"[bold red]No articles found in {target_dir}[/bold red]")
        return
        
    console.print(f"Loaded [bold yellow]{len(articles)}[/bold yellow] articles.")
    
    curator = LLMClusterMaker()
    
    # 1. Run Local Embeddings Strategy
    console.rule("[bold cyan]Strategy: Local Embeddings (SentenceTransformers + AgglomerativeClustering)[/bold cyan]")
    start_time = time.time()
    local_clusters = curator.cluster_articles(articles, strategy="local_embeddings", console=console)
    local_duration = time.time() - start_time
    
    # 2. Run Old LLM Strategy
    console.rule("[bold cyan]Strategy: LLM Chunking (Gemini Prompting - Batches of 150)[/bold cyan]")
    start_time = time.time()
    llm_clusters = curator.cluster_articles(articles, strategy="llm", console=console)
    llm_duration = time.time() - start_time
    
    # --- Print Results ---
    console.rule("[bold magenta]Comparison Results[/bold magenta]")
    
    summary_table = Table(title="Performance Summary")
    summary_table.add_column("Strategy", style="cyan")
    summary_table.add_column("Time Taken", style="green", justify="right")
    summary_table.add_column("Total Clusters Found", style="yellow", justify="right")
    
    summary_table.add_row("Local Embeddings", f"{local_duration:.2f}s", str(len(local_clusters)))
    summary_table.add_row("LLM Chunking", f"{llm_duration:.2f}s", str(len(llm_clusters)))
    
    console.print(summary_table)
    
    def print_strategy_output(name: str, clusters):
        table = Table(title=f"{name} Discovered Clusters")
        table.add_column("Cluster ID", style="magenta")
        table.add_column("Topic Summary", style="white")
        table.add_column("Articles", style="yellow", justify="right")
        
        # Sort by biggest cluster first
        sorted_clusters = sorted(clusters, key=lambda c: len(c.article_ids), reverse=True)
        
        for c in sorted_clusters[:15]: # Show top 15
            table.add_row(c.id, c.topic_summary, str(len(c.article_ids)))
            
        if len(sorted_clusters) > 15:
            table.add_row("...", f"... {len(sorted_clusters)-15} more clusters omitted", "")
            
        console.print(table)
        console.print()

    print_strategy_output("Local Embeddings", local_clusters)
    print_strategy_output("LLM Chunking", llm_clusters)

if __name__ == "__main__":
    run_comparison()
