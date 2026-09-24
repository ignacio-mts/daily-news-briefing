"""Cross-day history dedup stays on the shared cosine helper."""

import numpy as np

from src.core.history import DEFAULT_SIMILARITY_THRESHOLD, find_duplicates


def test_find_duplicates_flags_only_history_matches_at_or_above_threshold():
    history = [
        {
            "date": "2026-09-01",
            "topic_summary": "OpenAI model compromised an Australian website",
            "embedding": [1.0, 0.0, 0.0],
        }
    ]
    summaries = [
        "France votes in a snap legislative election",
        "An OpenAI model attacked an Australian organisation",
        "Related but not the same incident",
    ]
    embeddings = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.96, 0.28, 0.0],  # cosine 0.96 against the history vector
            [0.70, 0.71414284, 0.0],  # cosine 0.70, under 0.75
        ],
        dtype=np.float32,
    )
    mask = find_duplicates(
        summaries, embeddings, history, threshold=DEFAULT_SIMILARITY_THRESHOLD
    )
    assert mask == [False, True, False]
    assert DEFAULT_SIMILARITY_THRESHOLD == 0.75
