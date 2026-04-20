"""Briefing history management for cross-day deduplication.

Stores embeddings of previously published cluster summaries and compares
new clusters against them using cosine similarity.  History is persisted
as a JSONL file (one JSON object per line) so it can be cached cheaply
in GitHub Actions.
"""

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("news_briefing")

HISTORY_PATH = "workspace/briefing_history.jsonl"
DEFAULT_SIMILARITY_THRESHOLD = 0.75
DEFAULT_HISTORY_DAYS = 14


# ---------- Data helpers ----------

def _entry(date: str, topic_summary: str, embedding: List[float]) -> dict:
    return {"date": date, "topic_summary": topic_summary, "embedding": embedding}


# ---------- I/O ----------

def load_history(path: str = HISTORY_PATH, max_age_days: int = DEFAULT_HISTORY_DAYS) -> List[dict]:
    """Load history entries, discarding anything older than *max_age_days*."""
    if not os.path.exists(path):
        return []

    cutoff = (datetime.utcnow() - timedelta(days=max_age_days)).strftime("%Y-%m-%d")
    entries: List[dict] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if entry.get("date", "") >= cutoff:
                    entries.append(entry)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed history line")
    return entries


def save_history(entries: List[dict], path: str = HISTORY_PATH) -> None:
    """Overwrite the history file with *entries* (already filtered)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.info("Saved %d entries to %s", len(entries), path)


def append_history(new_entries: List[dict], path: str = HISTORY_PATH, max_age_days: int = DEFAULT_HISTORY_DAYS) -> None:
    """Load existing history, append *new_entries*, prune old ones, and save."""
    entries = load_history(path, max_age_days=max_age_days)
    entries.extend(new_entries)
    save_history(entries, path)


# ---------- Embedding comparison ----------

def find_duplicates(
    cluster_summaries: List[str],
    cluster_embeddings: np.ndarray,
    history: List[dict],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> List[bool]:
    """Return a boolean mask — True means the cluster is a duplicate.

    Uses cosine similarity between each new cluster embedding and every
    embedding stored in *history*.  If the best match exceeds *threshold*
    the cluster is flagged as duplicate.
    """
    n = len(cluster_summaries)
    if not history or n == 0:
        return [False] * n

    history_embeddings = np.array([h["embedding"] for h in history], dtype=np.float32)

    # Normalise for cosine similarity via dot product
    cluster_norms = cluster_embeddings / (np.linalg.norm(cluster_embeddings, axis=1, keepdims=True) + 1e-10)
    history_norms = history_embeddings / (np.linalg.norm(history_embeddings, axis=1, keepdims=True) + 1e-10)

    # similarity matrix: (n_clusters, n_history)
    sim_matrix = cluster_norms @ history_norms.T
    max_sims = sim_matrix.max(axis=1)

    duplicates: List[bool] = []
    for i in range(n):
        is_dup = float(max_sims[i]) >= threshold
        if is_dup:
            best_idx = int(sim_matrix[i].argmax())
            logger.info(
                "Duplicate (%.2f): '%s' ≈ '%s'",
                max_sims[i],
                cluster_summaries[i][:80],
                history[best_idx]["topic_summary"][:80],
            )
        duplicates.append(is_dup)

    return duplicates
