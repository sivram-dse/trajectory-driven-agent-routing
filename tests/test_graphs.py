"""LangGraph position. The plain-Python workflows (agents.py) are THE tested execution path; graphs.py is an optional wrapper.
- test_wrapper_wiring_with_stub: verifies our wrapper's wiring against a minimal STUB of langgraph (not LangGraph itself).
- test_real_langgraph_runs_all_workflows: runs the wrapper on the real `langgraph` package; skipped when it is not installed."""
import sys
import types

import pytest
from helpers import write_rows
from router.agents import run_p1, run_p2, run_p3
from router.data import load_hotpot
from router.llm import FakeLLM
from router.tools import TaskTools
from test_tools import OverlapScorer


def _setup(tmp_path):
    p = tmp_path / "h.json"; write_rows(str(p), 3)
    task, _ = load_hotpot(str(p))[0]
    return task, TaskTools(task, scorer_cls=OverlapScorer)


def _llm():
    def script(m):
        u = m[-1]["content"]
        if "Break this question" in u: return "1. who is it"
        if "Findings:" in u: return "Final Answer: City0"
        if "Verify" in u or "verify" in u or "supported" in u.lower(): return "VERDICT: supported"
        return "Final Answer: City0"
    return FakeLLM(script)


class _Stub:
    END = "__end__"
    class StateGraph:
        def __init__(self, _s): self.nodes, self.entry = {}, None
        def add_node(self, n, f): self.nodes[n] = f
        def set_entry_point(self, n): self.entry = n
        def add_edge(self, a, b): pass
        def compile(self):
            g = self
            class C:
                def invoke(self, state):
                    state.update(g.nodes[g.entry](state)); return state
            return C()


def test_wrapper_wiring_with_stub(tmp_path, monkeypatch):
    mod = types.ModuleType("langgraph.graph"); mod.StateGraph, mod.END = _Stub.StateGraph, _Stub.END
    monkeypatch.setitem(sys.modules, "langgraph", types.ModuleType("langgraph"))
    monkeypatch.setitem(sys.modules, "langgraph.graph", mod)
    from router.graphs import run_graph
    task, tools = _setup(tmp_path)
    for wf, fn in (("P1", run_p1), ("P2", run_p2), ("P3", run_p3)):
        r = run_graph(wf, task, _llm(), tools)
        assert r.answer == fn(task, _llm(), tools).answer == "City0"


def test_real_langgraph_runs_all_workflows(tmp_path):
    pytest.importorskip("langgraph")
    from router.graphs import run_graph
    task, tools = _setup(tmp_path)
    for wf in ("P1", "P2", "P3"):
        r = run_graph(wf, task, _llm(), tools)
        assert r.answer == "City0" and r.n_llm_calls >= 1
