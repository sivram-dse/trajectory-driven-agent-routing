"""Offline replay of the task stream (proposal 5.1, 6; milestone M11). REVIEW(siv).

At step t a policy sees the task's features and a HistoryStore holding only tasks before t.
After the decision, the chosen workflow's logged outcome is realised and the store is updated:
  mode="full"     -> all three logged outcomes are appended (full-information log, as in 5.1)
  mode="deployed" -> only the chosen workflow's outcome is appended (what a live router would see)
Full mode is optimistic relative to deployment; report both where history is used.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .data import Task
from .features import HistoryStore, features_at
from .outcomes import WF, Norm, Outcome, realised_utility
from .policies import Ctx


def replay(tasks: Sequence[Task], positions: Dict[str, int], outcomes: Dict[str, Dict[str, Outcome]], policy,
           norm: Norm, lam: float, mu: float, nlp, w: int, warm: Optional[Sequence[Dict[str, Outcome]]] = None,
           mode: str = "full", degrade: Optional[Callable[[int, str, Outcome], Outcome]] = None) -> pd.DataFrame:
    """Replay `tasks` (stream order). `warm` = earlier tasks' outcomes (pilot + preceding segments).
    `degrade(step, wf, outcome)` lets E5 modify the realised outcome of a workflow (no extra LLM runs)."""
    assert mode in ("full", "deployed")
    store = HistoryStore(warm)
    rows = []
    for step, t in enumerate(tasks):
        truth = outcomes[t.task_id]
        if degrade:
            truth = {wf: degrade(step, wf, o) for wf, o in truth.items()}
        full_x = features_at(t, store, w, nlp, True)
        n_task = len(full_x) - len(store.features(w))
        c = Ctx(t.task_id, positions[t.task_id], full_x[:n_task], full_x, store, w, truth)
        i = int(policy.choose(c))
        o = truth[WF[i]]
        rows.append({"task_id": t.task_id, "step": step, "choice": WF[i], "success": o.success, "f1": o.f1,
                     "em": o.em, "tokens": o.tokens, "latency": o.latency, "failed": o.failed,
                     "utility": realised_utility(o, norm, lam, mu)})
        store.append(truth, only=WF[i] if mode == "deployed" else None)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> Dict[str, float]:
    return {"utility": df.utility.mean(), "success": df.success.mean(), "f1": df.f1.mean(),
            "em": df.em.mean(), "tokens": df.tokens.mean(), "latency": df.latency.mean(),
            "failure_rate": df.failed.mean(), **{f"share_{w}": (df.choice == w).mean() for w in WF}}
