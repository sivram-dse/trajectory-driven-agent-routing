"""search(query) and read(title) over a task's 10 paragraphs (proposal 5.3; milestone M2).

BM25 via rank-bm25 (scorer injectable so logic is testable without the package).
Tools see only a `Task`, never labels.
"""
from __future__ import annotations

import re
from typing import List, Optional

from .data import Task

_TOK = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOK.findall(text.lower())


class BM25Fallback:
    """Minimal BM25Okapi (k1=1.5, b=0.75, epsilon=0.25), same formula as rank-bm25, used ONLY when
    the package is not installed (e.g. an offline demo machine). Install rank-bm25 for reported results."""
    def __init__(self, corpus, k1=1.5, b=0.75, epsilon=0.25):
        import math
        self.k1, self.b = k1, b
        self.n = len(corpus)
        self.dl = [len(d) for d in corpus]
        self.avgdl = sum(self.dl) / max(1, self.n)
        self.tf = []
        df = {}
        for d in corpus:
            f = {}
            for w in d:
                f[w] = f.get(w, 0) + 1
            self.tf.append(f)
            for w in f:
                df[w] = df.get(w, 0) + 1
        idf = {w: math.log(self.n - n + 0.5) - math.log(n + 0.5) for w, n in df.items()}
        avg = sum(idf.values()) / max(1, len(idf))
        self.idf = {w: (v if v >= 0 else epsilon * avg) for w, v in idf.items()}

    def get_scores(self, query):
        out = []
        for i in range(self.n):
            sc = 0.0
            for q in query:
                f = self.tf[i].get(q, 0)
                if f:
                    sc += self.idf.get(q, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
            out.append(sc)
        return out


class TaskTools:
    def __init__(self, task: Task, scorer_cls=None, snippet_chars: int = 220):
        if scorer_cls is None:
            try:
                from rank_bm25 import BM25Okapi as scorer_cls
            except ImportError:  # D-016: offline fallback with the same formula (see BM25Fallback)
                scorer_cls = BM25Fallback
        self.task = task
        self.snippet_chars = snippet_chars
        self._docs = [tokenize(p.title + " " + p.text) for p in task.paragraphs]
        self._bm25 = scorer_cls(self._docs)

    def search(self, query: str, k: int = 3) -> str:
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        lines = []
        for i in order:
            p = self.task.paragraphs[i]
            lines.append(f"[{p.title}] {p.text[:self.snippet_chars]}")
        return "\n".join(lines)

    def read(self, title: str) -> str:
        t = title.strip().lower()
        for p in self.task.paragraphs:
            if p.title.lower() == t:
                return f"[{p.title}] {p.text}"
        # tolerant fallback: best token overlap with a title
        qt = set(tokenize(title))
        best: Optional[int] = None
        best_ov = 0
        for i, p in enumerate(self.task.paragraphs):
            ov = len(qt & set(tokenize(p.title)))
            if ov > best_ov:
                best, best_ov = i, ov
        if best is None:
            return f"No paragraph titled '{title}'."
        p = self.task.paragraphs[best]
        return f"[{p.title}] {p.text}"
