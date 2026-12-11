import os
import tempfile

from helpers import write_rows
from router.agents import parse_step, run_p1, run_p2, run_p3
from router.data import load_hotpot
from router.llm import FakeLLM
from router.tools import TaskTools
from test_tools import OverlapScorer


def _setup():
    d = tempfile.mkdtemp(); p = os.path.join(d, "h.json"); write_rows(p, 3)
    task, lab = load_hotpot(p)[0]
    return task, TaskTools(task, scorer_cls=OverlapScorer)


def test_parse_step():
    assert parse_step("Thought: x\nAction: search[foo bar]") == ("search", "foo bar")
    assert parse_step("Action: read[Ent0A]") == ("read", "Ent0A")
    assert parse_step("Final Answer: Paris\nextra") == ("final", "Paris")
    assert parse_step("blah")[0] == "invalid"


def test_p1_search_then_answer_and_budget():
    task, tools = _setup()
    r = run_p1(task, FakeLLM(["Action: search[Ent0A]", "Final Answer: City0"]), tools)
    assert r.answer == "City0" and r.n_llm_calls == 2 and r.n_tool_calls == 1
    # never ends: tool budget of 4 then forced final
    llm = FakeLLM(lambda m: "Final Answer: forced" if "Tool budget used" in m[-1]["content"] else "Action: search[x]")
    r = run_p1(task, llm, tools, max_tool_steps=4)
    assert r.n_tool_calls == 4 and r.answer == "forced" and r.n_llm_calls == 5


def test_p2_caps_subquestions_at_three():
    task, tools = _setup()
    def script(m):
        u = m[-1]["content"]
        if "Break this question" in u: return "1. a\n2. b\n3. c\n4. d"
        if "Findings:" in u: return "Final Answer: composed"
        return "Final Answer: sub"
    r = run_p2(task, FakeLLM(script), tools, max_sub=3)
    assert r.n_subquestions == 3 and r.answer == "composed"
    assert r.n_llm_calls == 1 + 3 + 1


def test_p3_logs_verdict_and_revises_once():
    task, tools = _setup()
    def script(m):
        u = m[-1]["content"]
        if "Break this question" in u: return "1. a"
        if "Is the answer supported" in u: return "REJECTED: no support"
        if "was rejected" in u: return "Final Answer: revised"
        if "Findings:" in u: return "Final Answer: first"
        return "Final Answer: sub"
    r = run_p3(task, FakeLLM(script), tools)
    assert r.verifier_verdict == "rejected" and r.revised is True and r.answer == "revised"
    def script2(m):
        return "SUPPORTED" if "Is the answer supported" in m[-1]["content"] else script(m)
    r2 = run_p3(task, FakeLLM(script2), tools)
    assert r2.verifier_verdict == "supported" and r2.revised is False and r2.answer == "first"


# D-029: real qwen2.5:3b outputs from the 2026-11-28 pilot after the tool budget was used (P1). They are tool calls,
# not answers, and must become invalid_output instead of being scored as an answer.
REAL_BARE_TOOL_CALLS = ["search[Rivermaya formation vs Lit formation]",
                        "search[George Bernard Shaw theater activity vs Katherine Kurtz]",
                        "search[Winnacunnet High School community population 4301]"]


def test_bare_tool_call_is_not_an_answer():
    from router.agents import fallback_answer
    for out in REAL_BARE_TOOL_CALLS + ["read[Eiffel Tower]", "Action: search[x]"]:
        assert fallback_answer(out) is None, out
    assert fallback_answer("Las Vegas, Nevada") == "Las Vegas, Nevada"
    assert fallback_answer("Final Answer: Hampton") == "Hampton"
    assert fallback_answer("Research shows X") == "Research shows X"


# Real P1 trace, task "Who had been a rock band longer Rivermaya or Lit?" (pilot 2026-11-29): the model put a tool call
# after "Final Answer:". It must be treated as a malformed step, never returned as the answer.
REAL_FINAL_TOOL_CALL = "Final Answer: search[Rivermaya rock band formation Lit rock band formation]"


def test_final_answer_holding_a_tool_call_is_invalid():
    from router.agents import parse_step, fallback_answer
    assert parse_step(REAL_FINAL_TOOL_CALL) == ("invalid", None)
    assert fallback_answer(REAL_FINAL_TOOL_CALL) is None
    assert parse_step("Final Answer: Rivermaya") == ("final", "Rivermaya")
    assert parse_step("Final Answer: Research Triangle Park") == ("final", "Research Triangle Park")


def test_react_never_returns_a_tool_call_as_answer():
    from helpers import make_rows
    from router.agents import run_p1
    from router.data import Paragraph, Task
    from router.llm import FakeLLM
    from router.tools import TaskTools
    r = make_rows(1)[0]
    task = Task(r["_id"], r["question"], tuple(Paragraph(t, tuple(s)) for t, s in r["context"]))
    llm = FakeLLM(["Action: search[x]", REAL_FINAL_TOOL_CALL] + [REAL_FINAL_TOOL_CALL] * 10)
    res = run_p1(task, llm, TaskTools(task), max_tool_steps=4, search_k=3)
    assert res.answer is None   # -> invalid_output in the runner


def test_echoed_template_placeholder_is_invalid():
    # Real output (pilot task with gold "George Bernard Shaw", 2026-11-29): the model replied "Final Answer: <answer>".
    from router.agents import parse_step, fallback_answer
    assert parse_step("Final Answer: <answer>") == ("invalid", None)
    assert fallback_answer("<answer>") is None and fallback_answer("Final Answer: <answer>") is None
    assert parse_step("Final Answer: <3 is a heart") == ("final", "<3 is a heart")


def test_bare_action_line_is_an_action():
    # D-031: real P2 sub-question trace (2026-11-29): the model wrote the action without "Action:".
    from router.agents import parse_step
    assert parse_step("search[Michael Skinner work city over 20 years]") == ("search", "Michael Skinner work city over 20 years")
    assert parse_step("Thought: look it up\nread[Michael Skinner (magician)]") == ("read", "Michael Skinner (magician)")
    assert parse_step("Thought: x Action: search[y]") == ("search", "y")
    assert parse_step("I would research[this]")[0] == "invalid"


def test_unanswered_subquestion_is_not_passed_on_as_none():
    from helpers import make_rows
    from router.agents import run_p2
    from router.data import Paragraph, Task
    from router.llm import FakeLLM
    from router.tools import TaskTools
    r = make_rows(1)[0]
    task = Task(r["_id"], r["question"], tuple(Paragraph(t, tuple(s)) for t, s in r["context"]))
    seen = []

    def script(msgs):
        last = msgs[-1]["content"]
        seen.append(last)
        if "sub-questions" in last:
            return "1. q one"
        if last.startswith("Findings:"):
            return "Final Answer: x"
        return "Final Answer: <answer>"   # every sub-question step fails
    run_p2(task, FakeLLM(script), TaskTools(task), max_sub=1)
    findings = [m for m in seen if m.startswith("Findings:")][0]
    assert "no answer found" in findings and "-> None" not in findings
