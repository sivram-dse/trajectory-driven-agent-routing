"""Decision features (proposal 5.5; milestone M9). REVIEW(siv): thesis-critical.

Task properties come from the question text only. Rolling history comes from a HistoryStore
that only ever contains tasks that precede the current one (leakage guard: `features_at`
reads the store BEFORE the current task's outcomes are appended). No gold answers, supporting
facts, or dataset type/level labels are accessible here: this module never imports EvalLabels.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .data import Task
from .outcomes import WF, Outcome

WH = ("what", "who", "which", "where", "when", "how", "why")
CUES = ("both", "same", "older", "younger", "first", "earlier", "later", "or", "either", "more", "less", "than")


class NLP(Protocol):
    def analyze(self, text: str) -> Tuple[int, int]:
        """Return (named-entity count, noun-chunk count)."""


class SpacyNLP:
    def __init__(self, model: str = "en_core_web_sm"):
        import spacy
        self.nlp = spacy.load(model)

    def analyze(self, text: str) -> Tuple[int, int]:
        d = self.nlp(text)
        return len(d.ents), len(list(d.noun_chunks))


class RegexNLP:
    """Rough stand-in for tests/offline checks ONLY. Do not use for reported results."""
    def analyze(self, text: str) -> Tuple[int, int]:
        toks = text.split()
        ents = sum(1 for i, w in enumerate(toks) if i > 0 and w[:1].isupper())
        return ents, max(1, len(re.findall(r"\b(?:the|a|an|of|in)\b", text.lower())))


TASK_FEATURES = (["q_len", "n_entities", "n_noun_chunks"] + [f"wh_{w}" for w in WH] + ["wh_other"]
                 + ["cue_comparison", "n_conjunctions"])


def task_features(question: str, nlp: NLP) -> np.ndarray:
    toks = re.findall(r"[A-Za-z0-9']+", question)
    low = [t.lower() for t in toks]
    n_ent, n_np = nlp.analyze(question)
    first = low[0] if low else ""
    wh = [1.0 if w in low[:3] else 0.0 for w in WH]
    wh_other = 1.0 if not any(wh) else 0.0
    cue = 1.0 if any(c in low for c in CUES) else 0.0
    conj = sum(1 for t in low if t in ("and", "or", "but", "while", "whose", "which", "who")) + question.count(",")
    return np.array([len(toks), n_ent, n_np] + wh + [wh_other, cue, conj], dtype=float)


HIST_STATS = ("succ_rate", "mean_f1", "f1_slope", "fail_rate", "mean_tokens", "mean_latency", "reject_rate")


def _stats(entries: Sequence[Outcome]) -> List[float]:
    if not entries:
        return [0.0] * len(HIST_STATS)
    f1 = np.array([o.f1 for o in entries])
    slope = float(np.polyfit(np.arange(len(f1)), f1, 1)[0]) if len(f1) >= 2 else 0.0
    return [float(np.mean([o.success for o in entries])), float(f1.mean()), slope,
            float(np.mean([o.failed for o in entries])), float(np.mean([o.tokens for o in entries])),
            float(np.mean([o.latency for o in entries])), float(np.mean([o.rejected for o in entries]))]


HISTORY_FEATURES = [f"h_{w}_{s}" for w in WF for s in HIST_STATS] + ["h_n_tasks"]


class HistoryStore:
    """Ordered log of completed tasks: each entry maps workflow -> Outcome.

    `full` mode appends all three workflows (offline full-information log);
    `deployed` mode appends only the workflow that was actually chosen. Cold start: construct
    with the pilot entries so the first W main tasks see pilot statistics (5.5).
    """
    def __init__(self, prior: Optional[Sequence[Dict[str, Outcome]]] = None):
        self.entries: List[Dict[str, Outcome]] = list(prior or [])

    def append(self, outcomes: Dict[str, Outcome], only: Optional[str] = None) -> None:
        self.entries.append({only: outcomes[only]} if only else dict(outcomes))

    def window(self, w: int) -> List[Dict[str, Outcome]]:
        return self.entries[-w:] if w > 0 else []

    def features(self, w: int) -> np.ndarray:
        win = self.window(w)
        out: List[float] = []
        for wf in WF:
            out += _stats([e[wf] for e in win if wf in e])
        return np.array(out + [float(len(win))])


def features_at(task: Task, store: HistoryStore, w: int, nlp: NLP, use_history: bool = True) -> np.ndarray:
    """Feature vector at decision time. Reads the store as it is NOW (before this task completes)."""
    tf = task_features(task.question, nlp)
    return np.concatenate([tf, store.features(w)]) if use_history else tf


def feature_names(use_history: bool = True) -> List[str]:
    return TASK_FEATURES + (HISTORY_FEATURES if use_history else [])


def build_matrix(tasks: Sequence[Task], outcomes: Dict[str, Dict[str, Outcome]], nlp: NLP, w: int,
                 prior: Optional[Sequence[Dict[str, Outcome]]] = None, use_history: bool = True
                 ) -> np.ndarray:
    """Feature rows for `tasks` (in stream order) in full-information mode.

    Row i uses only tasks 0..i-1 (plus pilot prior). Outcomes of task i are appended AFTER its row.
    """
    store = HistoryStore(prior)
    rows = []
    for t in tasks:
        rows.append(features_at(t, store, w, nlp, use_history))
        store.append(outcomes[t.task_id])
    return np.vstack(rows)
