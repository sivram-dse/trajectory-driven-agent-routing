import os
import tempfile

from helpers import write_rows
from router.data import load_hotpot
from router.tools import TaskTools, tokenize


class OverlapScorer:
    """Stand-in for BM25Okapi (same interface) so tool logic is testable offline."""
    def __init__(self, docs): self.docs = [set(d) for d in docs]
    def get_scores(self, q): return [len(self.docs[i] & set(q)) for i in range(len(self.docs))]


def _task():
    d = tempfile.mkdtemp(); p = os.path.join(d, "h.json"); write_rows(p, 5)
    return load_hotpot(p)[0]


def test_search_returns_gold_first():
    t, lab = _task()
    tools = TaskTools(t, scorer_cls=OverlapScorer)
    out = tools.search("founded Ent0A", k=3).splitlines()
    assert len(out) == 3 and out[0].startswith("[Ent0A]")


def test_read_exact_and_fuzzy_and_missing():
    t, _ = _task()
    tools = TaskTools(t, scorer_cls=OverlapScorer)
    assert "founded" in tools.read("ent0a")
    assert tools.read("Ent0A page").startswith("[Ent0A]")
    assert tools.read("zzz").startswith("No paragraph")


def test_real_bm25_if_installed():
    import pytest
    pytest.importorskip("rank_bm25")
    t, _ = _task()
    assert TaskTools(t).search("Ent0A founded", k=2).splitlines()[0].startswith("[Ent0A]")


def test_fallback_bm25_ranks_gold_first():
    from router.tools import BM25Fallback
    t, _ = _task()
    assert TaskTools(t, scorer_cls=BM25Fallback).search("Ent0A founded", k=2).splitlines()[0].startswith("[Ent0A]")
