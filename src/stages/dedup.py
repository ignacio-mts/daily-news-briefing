"""Deduplication stage — filters out clusters already covered in recent briefings.

Sits between Cluster and Select in the pipeline.  Uses sentence-transformer
embeddings (same model as clustering) to compare today's cluster summaries
against the stored history.  Clusters whose similarity exceeds the threshold
are removed from clusters.json before selection.
"""

import json
import logging
import os
from datetime import datetime
from typing import List

import numpy as np
from rich.console import Console
from rich.panel import Panel

from src.core.history import (
    HISTORY_PATH,
    DEFAULT_SIMILARITY_THRESHOLD,
    append_history,
    find_duplicates,
    load_history,
    _entry,
)
from src.core.llm_cluster_maker import NewsCluster

logger = logging.getLogger("news_briefing")
console = Console()


def run_dedup(
    target_dir: str,
    history_path: str = HISTORY_PATH,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    embedding_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
) -> str | None:
    """Remove duplicate clusters and return *target_dir* on success, None on failure."""
    from sentence_transformers import SentenceTransformer

    console.print(Panel(
        f"[bold blue]Starting Dedup Stage[/bold blue]\nTarget: [yellow]{target_dir}[/yellow]",
        title="News Briefing",
    ))

    # --- Load clusters ---
    clusters_file = os.path.join(target_dir, "clusters.json")
    if not os.path.exists(clusters_file):
        console.print(f"[bold red]Clusters file not found: {clusters_file}[/bold red]")
        return None

    with open(clusters_file, "r") as f:
        clusters = [NewsCluster(**c) for c in json.load(f)]

    if not clusters:
        console.print("[yellow]No clusters to deduplicate.[/yellow]")
        return target_dir

    # --- Load history ---
    history = load_history(history_path)
    if not history:
        console.print("[dim]No previous history found — skipping dedup (first run?).[/dim]")
        return target_dir

    console.print(f"Loaded [cyan]{len(history)}[/cyan] history entries, comparing against [cyan]{len(clusters)}[/cyan] clusters (threshold={threshold}).")

    # --- Embed current cluster summaries ---
    model = SentenceTransformer(embedding_model_name, device="cpu")
    summaries = [c.topic_summary for c in clusters]
    embeddings = model.encode(summaries)

    # --- Find duplicates ---
    dup_mask = find_duplicates(summaries, np.array(embeddings), history, threshold)

    n_dups = sum(dup_mask)
    if n_dups == 0:
        console.print("[green]No duplicates found — all clusters are fresh.[/green]")
        return target_dir

    # --- Filter and rewrite clusters.json ---
    filtered = [c for c, is_dup in zip(clusters, dup_mask) if not is_dup]
    removed = [c for c, is_dup in zip(clusters, dup_mask) if is_dup]

    console.print(f"[yellow]Removing {n_dups} duplicate cluster(s):[/yellow]")
    for c in removed:
        console.print(f"  [dim]✕ {c.topic_summary[:90]}[/dim]")

    # Re-assign sequential IDs
    for idx, c in enumerate(filtered, start=1):
        c.id = f"{idx:04d}"

    with open(clusters_file, "w") as f:
        json.dump([c.model_dump() for c in filtered], f, indent=2, ensure_ascii=False)

    console.print(f"[green]Kept {len(filtered)} clusters (removed {n_dups}).[/green]")
    return target_dir


def save_briefing_to_history(
    target_dir: str,
    history_path: str = HISTORY_PATH,
    embedding_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
) -> None:
    """After a successful pipeline run, save today's selected clusters to history."""
    from sentence_transformers import SentenceTransformer

    selections_file = os.path.join(target_dir, "selections.json")
    clusters_file = os.path.join(target_dir, "clusters.json")

    if not os.path.exists(selections_file) or not os.path.exists(clusters_file):
        logger.warning("Cannot save history — missing selections.json or clusters.json")
        return

    with open(selections_file, "r") as f:
        selections = json.load(f)
    with open(clusters_file, "r") as f:
        clusters = {c["id"]: c for c in json.load(f)}

    selected_ids = {s["cluster_id"] for s in selections}
    selected_clusters = [clusters[cid] for cid in selected_ids if cid in clusters]

    if not selected_clusters:
        return

    summaries = [c["topic_summary"] for c in selected_clusters]
    model = SentenceTransformer(embedding_model_name, device="cpu")
    embeddings = model.encode(summaries)

    today = datetime.utcnow().strftime("%Y-%m-%d")
    new_entries = [
        _entry(today, summary, emb.tolist())
        for summary, emb in zip(summaries, embeddings)
    ]

    append_history(new_entries, history_path)
    console.print(f"[green]Saved {len(new_entries)} stories to briefing history.[/green]")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the dedup stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD,
                        help=f"Cosine similarity threshold (default: {DEFAULT_SIMILARITY_THRESHOLD})")
    args = parser.parse_args()

    target = args.dir
    if not target:
        base = "workspace/raw_news"
        if os.path.exists(base):
            dirs = sorted(
                [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))],
                key=os.path.getmtime, reverse=True,
            )
            target = dirs[0] if dirs else None
    if not target:
        console.print("[bold red]No harvest directory found![/bold red]")
    else:
        run_dedup(target, threshold=args.threshold)
