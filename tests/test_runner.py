import os
import tempfile
from pathlib import Path

from helpers import write_rows
from router.config import Config
from router.data import load_hotpot
from router.llm import FakeLLM
from router.runner import run_one, run_stream, existing_ids
from router.schema import Status, Workflow
from router.tools import TaskTools
from test_tools import OverlapScorer


def _items(n=4):
    d = tempfile.mkdtemp(); p = os.path.join(d, "h.json"); write_rows(p, n)
    return [(t, l, i) for i, (t, l) in enumerate(load_hotpot(p))], d


def smart(m):
    u = m[-1]["content"]
    if "Break this question" in u: return "1. a\n2. b"
    if "Is the answer supported" in u: return "SUPPORTED"
    return "Final Answer: x"


def _patch_tools():
    import router.runner as R
    R.TaskTools = lambda task: TaskTools(task, scorer_cls=OverlapScorer)


def test_kill_and_restart_no_duplicates():
    _patch_tools()
    items, d = _items(4)
    out = Path(d) / "t.jsonl"
    n1 = run_stream(items, FakeLLM(smart), out, Config(), max_new=5)   # "killed" after 5 records
    assert n1 == 5 and len(existing_ids(out)) == 5
    n2 = run_stream(items, FakeLLM(smart), out, Config())               # restart
    assert n2 == 7
    lines = [l for l in out.read_text().splitlines() if l.strip()]
    assert len(lines) == 12 == len(set(existing_ids(out)))
    assert run_stream(items, FakeLLM(smart), out, Config()) == 0        # rerun is a no-op


def test_failures_become_records():
    _patch_tools()
    items, _ = _items(1)
    task, lab, pos = items[0]
    def boom(m): raise RuntimeError("model down")
    r = run_one(task, lab, Workflow.P3, FakeLLM(boom), pos, Config(), TaskTools(task, scorer_cls=OverlapScorer))
    assert r.status is Status.ERROR and r.f1 == 0.0 and r.predicted_answer is None
    r.validate()


def test_timeout_by_clock():
    items, _ = _items(1)
    task, lab, pos = items[0]
    ticks = iter(range(0, 10000, 100))
    r = run_one(task, lab, Workflow.P1, FakeLLM(smart), pos, Config(timeout_s=120.0),
                TaskTools(task, scorer_cls=OverlapScorer), clock=lambda: next(ticks))
    assert r.status is Status.TIMEOUT and r.exact_match == 0


def test_invalid_output_status():
    items, _ = _items(1)
    task, lab, pos = items[0]
    r = run_one(task, lab, Workflow.P1, FakeLLM(lambda m: "Final Answer:  "), pos, Config(),
                TaskTools(task, scorer_cls=OverlapScorer))
    assert r.status is Status.INVALID_OUTPUT and r.f1 == 0.0
