"""P1 / P2 / P3 workflows (proposal 5.3; milestones M4-M6).

Plain explicit state machines over an `LLM` and `TaskTools`, so they run and test
without LangGraph; `graphs.py` wraps the same step functions in LangGraph.
Agents receive a `Task` only (no labels). Prompts are versioned via Config.prompt_version.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .data import Task
from .llm import LLM
from .tools import TaskTools

SYS = ("You answer multi-hop questions using ONLY the provided search and read tools over a "
       "fixed set of paragraphs. Be concise. Final answers must be short (a few words, or yes/no).")

REACT_FORMAT = ("Respond with exactly one line:\n"
                "Action: search[<query>]\nor Action: read[<title>]\nor Final Answer: <answer>")


@dataclass
class AgentResult:
    answer: Optional[str]
    n_llm_calls: int = 0
    n_tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    n_subquestions: Optional[int] = None
    verifier_verdict: Optional[str] = None
    revised: Optional[bool] = None
    trace: List[str] = field(default_factory=list)
    sink: Optional[Callable[[str], None]] = None   # live trace printer (serve.py); None in batch runs

    def log(self, line: str) -> None:
        self.trace.append(line)
        if self.sink:
            self.sink(line)


class _Meter:
    def __init__(self, llm: LLM, res: AgentResult):
        self.llm, self.res = llm, res

    def ask(self, messages) -> str:
        r = self.llm.chat(messages)
        self.res.n_llm_calls += 1
        self.res.input_tokens += r.input_tokens
        self.res.output_tokens += r.output_tokens
        return r.text.strip()


def fallback_answer(out: str) -> Optional[str]:
    """Lenient parse when the model skipped the 'Final Answer:' format. Empty or an unfinished
    Action line => None (scored as invalid_output, never as a guess)."""
    t = re.sub(r"^\s*final answer:?", "", out or "", flags=re.I).strip()
    # A bare tool call ("search[...]", no "Action:" prefix) is not an answer (D-029; seen in the real pilot).
    if not t or re.match(r"action:", t, re.I):
        return None
    first = t.splitlines()[0].strip()
    return None if _not_an_answer(first) else first


# "Action:" is optional: qwen2.5:3b often writes a bare "search[...]" line (D-031; real pilot traces).
_ACTION = re.compile(r"(?:^|Action:)\s*(search|read)\[(.*?)\]\s*$", re.I | re.S)
_FINAL = re.compile(r"Final Answer:\s*(.+)", re.I | re.S)
_BARE_TOOL = re.compile(r"(action:\s*)?(search|read)\s*\[", re.I)
_PLACEHOLDER = re.compile(r"<[^<>]*>")  # the prompt template echoed back, e.g. "<answer>" (real pilot output)


def _not_an_answer(ans: str) -> bool:
    return bool(_BARE_TOOL.match(ans) or _PLACEHOLDER.fullmatch(ans))


def parse_step(text: str):
    """Return ('final', answer) | ('search'|'read', arg) | ('invalid', None)."""
    m = _FINAL.search(text)
    if m:
        ans = m.group(1).strip().splitlines()[0].strip()
        # "Final Answer: search[...]" is a tool call in the wrong slot, not an answer (D-029; real pilot output).
        if _not_an_answer(ans):
            return "invalid", None
        return "final", ans
    m = _ACTION.search(text.strip().splitlines()[-1] if text.strip() else "")
    if m:
        return m.group(1).lower(), m.group(2).strip()
    return "invalid", None


def _react(meter: _Meter, tools: TaskTools, question: str, max_tool_steps: int,
           search_k: int, context: str = "") -> Optional[str]:
    """ReAct loop: at most `max_tool_steps` tool calls, then a forced final answer."""
    res = meter.res
    msgs = [{"role": "system", "content": SYS + "\n" + REACT_FORMAT},
            {"role": "user", "content": (context + "\n" if context else "") + f"Question: {question}"}]
    for _ in range(max_tool_steps):
        out = meter.ask(msgs)
        res.log("  [llm] " + out.replace("\n", " / "))
        kind, arg = parse_step(out)
        if kind == "final":
            return arg
        if kind == "invalid":
            msgs += [{"role": "assistant", "content": out},
                     {"role": "user", "content": "Invalid format. " + REACT_FORMAT}]
            continue
        obs = tools.search(arg, k=search_k) if kind == "search" else tools.read(arg)
        res.n_tool_calls += 1
        res.log(f"  [tool:{kind}] -> " + obs.replace("\n", " | ")[:300])
        msgs += [{"role": "assistant", "content": out}, {"role": "user", "content": "Observation:\n" + obs}]
    msgs.append({"role": "user", "content": "Tool budget used. Reply now with: Final Answer: <answer>"})
    out = meter.ask(msgs)
    res.log("  [llm] " + out.replace("\n", " / "))
    kind, arg = parse_step(out)
    return arg if kind == "final" else fallback_answer(out)


def run_p1(task: Task, llm: LLM, tools: TaskTools, max_tool_steps: int = 4, search_k: int = 3, sink=None) -> AgentResult:
    res = AgentResult(answer=None, sink=sink)
    res.answer = _react(_Meter(llm, res), tools, task.question, max_tool_steps, search_k)
    return res


def plan_subquestions(meter: _Meter, question: str, max_sub: int) -> List[str]:
    out = meter.ask([
        {"role": "system", "content": SYS},
        {"role": "user", "content": f"Break this question into at most {max_sub} short sub-questions, "
                                     f"one per line, numbered 1., 2., ...\nQuestion: {question}"}])
    subs = []
    for line in out.splitlines():
        m = re.match(r"\s*\d+[.)]\s*(.+)", line)
        if m:
            subs.append(m.group(1).strip())
    return (subs or [question])[:max_sub]


def run_p2_core(task: Task, meter: _Meter, tools: TaskTools, max_sub: int, search_k: int,
                per_sub_steps: int = 2):
    res = meter.res
    subs = plan_subquestions(meter, task.question, max_sub)
    res.n_subquestions = len(subs)
    res.log("PLAN: " + " ; ".join(subs))
    notes: List[str] = []
    for i, sq in enumerate(subs, 1):
        res.log(f"SUB-QUESTION {i}: {sq}")
        ans = _react(meter, tools, sq, per_sub_steps, search_k,
                     context=("Earlier findings:\n" + "\n".join(notes)) if notes else "")
        notes.append(f"{i}. {sq} -> {ans if ans else 'no answer found'}")  # never the text "None" (D-031)
    comp = meter.ask([
        {"role": "system", "content": SYS},
        {"role": "user", "content": "Findings:\n" + "\n".join(notes) +
         f"\nQuestion: {task.question}\nReply with: Final Answer: <answer>"}])
    res.log("COMPOSER: " + comp.replace("\n", " / "))
    kind, arg = parse_step(comp)
    res.answer = arg if kind == "final" else fallback_answer(comp)
    return notes


def run_p2(task: Task, llm: LLM, tools: TaskTools, max_sub: int = 3, search_k: int = 3, sink=None) -> AgentResult:
    res = AgentResult(answer=None, sink=sink)
    run_p2_core(task, _Meter(llm, res), tools, max_sub, search_k)
    return res


def run_p3(task: Task, llm: LLM, tools: TaskTools, max_sub: int = 3, search_k: int = 3, sink=None) -> AgentResult:
    """P2, then a verifier checks the answer against the retrieved evidence; one revision if rejected."""
    res = AgentResult(answer=None, sink=sink)
    meter = _Meter(llm, res)
    notes = run_p2_core(task, meter, tools, max_sub, search_k)
    evidence = "\n".join(notes) + "\n" + tools.search(f"{task.question} {res.answer or ''}", k=search_k)
    verdict_txt = meter.ask([
        {"role": "system", "content": SYS},
        {"role": "user", "content": f"Evidence:\n{evidence}\nQuestion: {task.question}\n"
                                    f"Proposed answer: {res.answer}\n"
                                    "Is the answer supported by the evidence? Reply 'SUPPORTED' or 'REJECTED: <reason>'."}])
    res.log("VERIFIER: " + verdict_txt.replace("\n", " / "))
    rejected = verdict_txt.upper().startswith("REJECTED")
    res.verifier_verdict = "rejected" if rejected else "supported"
    res.revised = False
    if rejected:
        rev = meter.ask([
            {"role": "system", "content": SYS},
            {"role": "user", "content": f"Evidence:\n{evidence}\nQuestion: {task.question}\n"
                                        f"Your previous answer '{res.answer}' was rejected: {verdict_txt}\n"
                                        "Give a corrected answer. Reply with: Final Answer: <answer>"}])
        res.log("REVISION: " + rev.replace("\n", " / "))
        kind, arg = parse_step(rev)
        if kind == "final" and arg:
            res.answer = arg
        res.revised = True
    return res
