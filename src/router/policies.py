"""Routing policies: proposed router and the Section 6 baselines (milestone M11). REVIEW(siv).

A policy picks a workflow index (0,1,2 = P1,P2,P3) for the current task from information
available at decision time ONLY: the task's question features and the HistoryStore.
Oracle is the exception: it reads the logged outcomes of the current task (upper bound only).
"""
from __future__ import annotations

import random
from typing import Dict, Optional, Sequence

import numpy as np

from .features import TASK_FEATURES, HistoryStore
from .outcomes import WF, Norm, Outcome, realised_utility

I_ENT, I_LEN, I_CUE = (TASK_FEATURES.index(n) for n in ("n_entities", "q_len", "cue_comparison"))


class Ctx:
    """Decision-time context for one task."""
    def __init__(self, task_id: str, position: int, task_x: np.ndarray, full_x: np.ndarray,
                 store: HistoryStore, w: int, truth: Dict[str, Outcome]):
        self.task_id, self.position, self.task_x, self.full_x = task_id, position, task_x, full_x
        self.store, self.w, self._truth = store, w, truth

    def oracle_truth(self) -> Dict[str, Outcome]:  # only Oracle may call this
        return self._truth


class Always:
    def __init__(self, i: int): self.i, self.name = i, f"always-{WF[i]}"
    def choose(self, c: Ctx) -> int: return self.i


class RandomPolicy:
    name = "random"
    def __init__(self, seed: int): self.seed = seed
    def choose(self, c: Ctx) -> int: return random.Random(self.seed * 1_000_003 + c.position).randrange(3)


class RuleBased:
    """If entities > K -> P3; elif comparison cue or length > X -> P2; else P1. K, X tuned on train."""
    name = "rule-based"
    def __init__(self, k: int = 3, x: int = 20): self.k, self.x = k, x
    def choose(self, c: Ctx) -> int:
        if c.task_x[I_ENT] > self.k: return 2
        if c.task_x[I_CUE] > 0 or c.task_x[I_LEN] > self.x: return 1
        return 0
    def tune(self, Xtask: np.ndarray, outs: Sequence[Dict[str, Outcome]], norm: Norm, lam: float, mu: float,
             k_grid=range(0, 7), x_grid=range(8, 31, 2)) -> "RuleBased":
        best, bk = None, None
        for k in k_grid:
            for x in x_grid:
                p = RuleBased(k, x)
                u = np.mean([realised_utility(o[WF[p.choose(Ctx("", 0, row, row, HistoryStore(), 0, o))]], norm, lam, mu)
                             for row, o in zip(Xtask, outs)])
                if best is None or u > best + 1e-12:
                    best, bk = u, (k, x)
        self.k, self.x = bk
        return self


class CheapestPath:
    """Workflow with the lowest mean token cost in the last W tasks of history."""
    name = "cheapest-path"
    def choose(self, c: Ctx) -> int:
        win = c.store.window(c.w)
        means = []
        for wf in WF:
            v = [e[wf].tokens for e in win if wf in e]
            means.append(float(np.mean(v)) if v else float("inf"))
        return int(np.argmin(means)) if np.isfinite(min(means)) else 0


class BestGlobalHistory:
    """Workflow with the highest mean utility over the whole training segment, fixed thereafter."""
    name = "best-global-history"
    def __init__(self): self.i = 0
    def fit(self, outs: Sequence[Dict[str, Outcome]], norm: Norm, lam: float, mu: float) -> "BestGlobalHistory":
        self.i = int(np.argmax([np.mean([realised_utility(o[wf], norm, lam, mu) for o in outs]) for wf in WF]))
        return self
    def choose(self, c: Ctx) -> int: return self.i


class RollingHistoryOnly:
    """Highest realised utility over the last W runs; ignores task features."""
    name = "rolling-history-only"
    def __init__(self, norm: Norm, lam: float, mu: float): self.norm, self.lam, self.mu = norm, lam, mu
    def choose(self, c: Ctx) -> int:
        win = c.store.window(c.w)
        u = []
        for wf in WF:
            v = [realised_utility(e[wf], self.norm, self.lam, self.mu) for e in win if wf in e]
            u.append(float(np.mean(v)) if v else -np.inf)
        return int(np.argmax(u)) if np.isfinite(max(u)) else 0


class Learned:
    """Proposed router (task + history features) or, with use_history=False, the task-feature-only ablation."""
    def __init__(self, router, use_history: bool, name: str):
        self.router, self.use_history, self.name = router, use_history, name
    def choose(self, c: Ctx) -> int:
        x = c.full_x if self.use_history else c.task_x
        return int(self.router.choose(x)[0])


class Oracle:
    """Best workflow per task in hindsight (reference upper bound; not deployable)."""
    name = "oracle"
    def __init__(self, norm: Norm, lam: float, mu: float): self.norm, self.lam, self.mu = norm, lam, mu
    def choose(self, c: Ctx) -> int:
        t = c.oracle_truth()
        return int(np.argmax([realised_utility(t[wf], self.norm, self.lam, self.mu) for wf in WF]))
