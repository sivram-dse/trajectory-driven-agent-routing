"""Chronological, task-grouped 60/20/20 split (proposal 8; milestone M9). REVIEW(siv)."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def chronological_split(stream_position: Dict[str, int], fractions=(0.6, 0.2, 0.2)
                        ) -> Tuple[List[str], List[str], List[str]]:
    """Return (train, val, test) lists of task_ids in stream order.

    Split is by task (all records of a task go to one segment) and by time
    (train < val < test in stream position). 1,200 tasks -> 720 / 240 / 240.
    """
    ids = sorted(stream_position, key=lambda t: stream_position[t])
    n = len(ids)
    n_train = int(round(n * fractions[0]))
    n_val = int(round(n * fractions[1]))
    train, val, test = ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    return train, val, test
