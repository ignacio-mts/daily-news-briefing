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
# Same model clustering and cross-day dedup already use. Within-briefing
# cross-section dedupe reuses it so "same event, different headline" matches
# the history stage instead of growing a second similarity stack.
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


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

def _as_2d(embeddings: np.ndarray) -> np.ndarray:
    mat = np.asarray(embeddings, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    return mat


def cosine_similarity_matrix(queries: np.ndarray, references: np.ndarray) -> np.ndarray:
    """Cosine similarity with shape ``(n_queries, n_references)``.

    Both sides are L2-normalised. Empty inputs yield an empty 2-d array.
    Cross-day history dedup and within-briefing cross-section dedupe both
    use this so the threshold means the same thing in both places.
    """
    q = _as_2d(queries)
    r = _as_2d(references)
    if q.shape[0] == 0 or r.shape[0] == 0 or q.shape[1] == 0 or r.shape[1] == 0:
        return np.zeros((q.shape[0], r.shape[0]), dtype=np.float32)
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-10)
    rn = r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-10)
    return qn @ rn.T


def best_cosine_matches(
    queries: np.ndarray,
    references: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(max_cosine, argmax_index)`` for each query row."""
    sims = cosine_similarity_matrix(queries, references)
    n = sims.shape[0]
    if n == 0 or sims.shape[1] == 0:
        return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.int64)
    return sims.max(axis=1), sims.argmax(axis=1)


def embed_texts(
    texts: List[str],
    model_name: str = EMBEDDING_MODEL_NAME,
) -> Optional[np.ndarray]:
    """Embed *texts* with the shared MiniLM model.

    Returns ``None`` when the model cannot be loaded so callers can skip
    near-duplicate detection instead of failing the briefing. An empty
    *texts* list returns an empty array (no model load).
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.warning(
            "sentence-transformers is not installed; skipping embedding comparison"
        )
        return None
    try:
        model = SentenceTransformer(model_name, device="cpu")
        return np.asarray(model.encode(list(texts)), dtype=np.float32)
    except Exception as exc:
        logger.warning("Embedding failed (%s); skipping near-duplicate comparison", exc)
        return None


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
    max_sims, best_idxs = best_cosine_matches(cluster_embeddings, history_embeddings)

    duplicates: List[bool] = []
    for i in range(n):
        is_dup = float(max_sims[i]) >= threshold
        if is_dup:
            best_idx = int(best_idxs[i])
            logger.info(
                "Duplicate (%.2f): '%s' ≈ '%s'",
                max_sims[i],
                cluster_summaries[i][:80],
                history[best_idx]["topic_summary"][:80],
            )
        duplicates.append(is_dup)

    return duplicates
