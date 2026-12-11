"""LangGraph wrapper for the workflows (proposal 5.7). Requires `langgraph`.

Each workflow is a one-node-per-stage StateGraph that calls the same functions in agents.py,
so behaviour is identical to the plain-Python path used in tests.
"""
from __future__ import annotations

from typing import Any, Dict, TypedDict

from .agents import AgentResult, run_p1, run_p2, run_p3

_RUN = {"P1": run_p1, "P2": run_p2, "P3": run_p3}


class State(TypedDict, total=False):
    task: Any
    llm: Any
    tools: Any
    result: AgentResult


def build_graph(workflow: str):
    from langgraph.graph import END, StateGraph  # lazy import
    fn = _RUN[workflow]

    def execute(s: State) -> Dict[str, Any]:
        return {"result": fn(s["task"], s["llm"], s["tools"])}

    g = StateGraph(State)
    g.add_node("execute", execute)
    g.set_entry_point("execute")
    g.add_edge("execute", END)
    return g.compile()


def run_graph(workflow: str, task, llm, tools) -> AgentResult:
    return build_graph(workflow).invoke({"task": task, "llm": llm, "tools": tools})["result"]
