import json
import tempfile
from pathlib import Path

from helpers import StubFactory
from router.bundle import load_bundle, save_bundle, train_bundle
from router.config import Config
from router.experiments import Study
from router.features import RegexNLP
from router.llm import LLM, LLMReply, MockLLM
from router.serve import decide, load_corpus, make_task, serve_one
from router.synthetic import synthetic_study_inputs

CORPUS = Path(__file__).resolve().parents[1] / "data" / "demo_corpus"
_B = {}


def _bundle():
    if "b" not in _B:
        tasks, labels, outs, pos, pilot = synthetic_study_inputs(300, 20, 1)
        s = Study(tasks, labels, outs, pos, pilot, RegexNLP(), factory=StubFactory())
        _B["b"] = train_bundle(s, "synthetic", "regex")
    return _B["b"]


class Counting:
    def __init__(self): self.inner, self.n = MockLLM(), 0
    def chat(self, m):
        self.n += 1
        return self.inner.chat(m)


def test_corpus_loads_titles_and_sentences():
    c = load_corpus(CORPUS)
    assert len(c) == 10 and any(p.title == "Eiffel Tower" for p in c)
    assert all(len(p.sentences) >= 2 for p in c)


def test_history_vs_cold_start_vs_no_bundle():
    b, nlp = _bundle(), RegexNLP()
    t = make_task("Which was completed first, the Eiffel Tower or the Statue of Liberty?", load_corpus(CORPUS))
    d = decide(t, b, nlp)
    assert d.made_by == "task+history router" and d.n_history >= b.min_history
    c = decide(t, b, nlp, cold_start=True)
    assert c.made_by.startswith("task-only") and c.n_history == 0
    n = decide(t, None, nlp)
    assert n.choice == "P1" and n.made_by == "default"


def test_router_uses_question_shape():
    b, nlp = _bundle(), RegexNLP()
    c = load_corpus(CORPUS)
    simple = decide(make_task("Who founded Alpha5?", c), b, nlp, cold_start=True)
    comp = decide(make_task("Which was founded first, Alpha5 or Beta7?", c), b, nlp, cold_start=True)
    assert simple.Q[0] > comp.Q[0]     # P1 is predicted to do worse on comparison questions


def test_exactly_one_workflow_runs_unless_compare_all():
    b, nlp, c = _bundle(), RegexNLP(), load_corpus(CORPUS)
    llm = Counting()
    out = serve_one("Which was completed first, the Eiffel Tower or the Statue of Liberty?", c, b, nlp, llm,
                    Config(), False, False, None)
    assert out["others"] == {} and llm.n == out["result"]["llm_calls"]
    llm2 = Counting()
    out2 = serve_one("Who founded Alpha5?", c, b, nlp, llm2, Config(), False, True, None)
    assert len(out2["others"]) == 2 and llm2.n > out2["result"]["llm_calls"]


def test_log_written_and_bundle_roundtrip():
    b, nlp, c = _bundle(), RegexNLP(), load_corpus(CORPUS)
    d = tempfile.mkdtemp()
    log = Path(d) / "serve.jsonl"
    serve_one("Who founded Alpha5?", c, b, nlp, MockLLM(), Config(), False, False, log)
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["result"]["status"] == "ok" and "decision" in rec
    save_bundle(b, Path(d) / "b.pkl")
    b2 = load_bundle(Path(d) / "b.pkl")
    assert (b2.w, b2.lam, b2.mu) == (b.w, b.lam, b.mu)


def test_failure_is_reported_not_raised():
    class Boom:
        def chat(self, m): raise RuntimeError("model down")
    b, nlp, c = _bundle(), RegexNLP(), load_corpus(CORPUS)
    out = serve_one("Who founded Alpha5?", c, b, nlp, Boom(), Config(), False, False, None)
    assert out["result"]["status"].startswith("error")


def test_trace_sink_receives_steps():
    from router.agents import run_p1
    from router.tools import TaskTools
    c = load_corpus(CORPUS)
    t = make_task("Who designed the Statue of Liberty?", c)
    lines = []
    run_p1(t, MockLLM(), TaskTools(t), sink=lines.append)
    assert any("[tool:search]" in l for l in lines) and any("[llm]" in l for l in lines)
