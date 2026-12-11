"""Live routing demo: ONE query -> features -> router decision -> run ONLY the chosen workflow.

  python -m router.serve --query "Which was completed first, the Eiffel Tower or the Statue of Liberty?"

What it shows, in order: question features, rolling-history window, predicted Q/C/L and utility per
workflow, the decision (and which router made it), then the live execution trace of the one workflow
that runs. A deployed router runs one workflow per query; `--compare-all` additionally runs the other
two, for demonstration only.

Cold start: if the history window holds fewer than `min_history` tasks (or `--cold-start` is given),
the task-feature-only router decides; with no bundle at all the default is P1 (cheapest). Quality
(F1) of a live query is unknown (no gold answer), so served queries are logged but do not update the
history: the rolling history comes from the logged trajectory data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .agents import AgentResult, run_p1, run_p2, run_p3
from .bundle import Bundle, load_bundle
from .config import CFG, Config
from .data import Paragraph, Task
from .features import (HISTORY_FEATURES, TASK_FEATURES, HistoryStore, RegexNLP, SpacyNLP, features_at)
from .llm import LLM, MockLLM, OllamaClient
from .outcomes import WF
from .runner import _Deadline, _is_timeout
from .tools import TaskTools

RUNNERS = {"P1": run_p1, "P2": run_p2, "P3": run_p3}


# ---------------- corpus ----------------
def load_corpus(path) -> List[Paragraph]:
    """Each .txt file in `path` is one paragraph; the file name is its title."""
    paras = []
    for f in sorted(Path(path).glob("*.txt")):
        text = f.read_text(encoding="utf-8").strip()
        sents = tuple(s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip())
        paras.append(Paragraph(f.stem.replace("_", " "), sents))
    if not paras:
        raise SystemExit(f"No .txt paragraphs found in {path}")
    return paras


def make_task(question: str, paragraphs: List[Paragraph]) -> Task:
    tid = "query-" + hashlib.sha1(question.encode()).hexdigest()[:8]
    return Task(tid, question, tuple(paragraphs))


# ---------------- decision ----------------
@dataclass
class Decision:
    choice: str
    made_by: str                      # "task+history router" | "task-only router (cold start)" | "default"
    reason: str
    task_features: Dict[str, float]
    history_features: Dict[str, float]
    n_history: int
    Q: Optional[List[float]] = None
    C: Optional[List[float]] = None
    L: Optional[List[float]] = None
    U: Optional[List[float]] = None
    lam: float = 0.0
    mu: float = 0.0


def get_nlp(kind: str):
    if kind == "regex":
        return RegexNLP()
    try:
        return SpacyNLP()
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"This bundle needs spaCy ({type(e).__name__}). Run: python -m spacy download en_core_web_sm")


def decide(task: Task, bundle: Optional[Bundle], nlp, cold_start: bool = False) -> Decision:
    if bundle is None:
        return Decision("P1", "default", "no trained router available: default to the cheapest workflow (P1)", {}, {}, 0)
    store = HistoryStore([] if cold_start else bundle.history_tail)
    x = features_at(task, store, bundle.w, nlp, True)
    n_task = len(TASK_FEATURES)
    tf = dict(zip(TASK_FEATURES, x[:n_task].tolist()))
    hf = dict(zip(HISTORY_FEATURES, x[n_task:].tolist()))
    n_hist = int(hf["h_n_tasks"])
    cold = n_hist < bundle.min_history
    if cold:
        router, xin, made = bundle.task_only, x[:n_task], "task-only router (cold start)"
        why = (f"only {n_hist} completed task(s) in the history window (< {bundle.min_history}): "
               "history statistics are not reliable, so the question's own features decide")
    else:
        router, xin, made = bundle.router, x, "task+history router"
        why = f"history window holds {n_hist} completed tasks; question and history features both used"
    Q, C, L = router.predict_parts(xin)
    U = Q - bundle.lam * C - bundle.mu * L
    i = int(np.argmax(U[0]))
    return Decision(WF[i], made, why, tf, hf, n_hist, Q[0].tolist(), C[0].tolist(), L[0].tolist(), U[0].tolist(),
                    bundle.lam, bundle.mu)


# ---------------- execution ----------------
def run_live(workflow: str, task: Task, llm: LLM, cfg: Config, sink=None) -> Dict:
    t0 = time.perf_counter()
    guarded = _Deadline(llm, cfg.timeout_s)
    res = AgentResult(answer=None)
    status = "ok"
    try:
        tools = TaskTools(task)
        k = cfg.p1_max_tool_steps if workflow == "P1" else cfg.p2_max_subquestions
        res = RUNNERS[workflow](task, guarded, tools, k, cfg.search_k, sink=sink)
    except Exception as e:  # noqa: BLE001
        status = "timeout" if _is_timeout(e) else f"error: {type(e).__name__}: {e}"
    latency = time.perf_counter() - t0
    if status == "ok" and not (res.answer or "").strip():
        status = "invalid_output"
    return {"workflow": workflow, "answer": res.answer, "status": status, "latency_s": round(latency, 2),
            "llm_calls": res.n_llm_calls, "tool_calls": res.n_tool_calls,
            "tokens": res.input_tokens + res.output_tokens, "subquestions": res.n_subquestions,
            "verifier_verdict": res.verifier_verdict, "revised": res.revised}


# ---------------- presentation ----------------
def show_decision(d: Decision, bundle: Optional[Bundle]) -> None:
    print("\n=== 1. QUESTION FEATURES (from the question text only) ===")
    for k, v in d.task_features.items():
        if v:
            print(f"  {k:16s} {v:g}")
    print("\n=== 2. ROLLING HISTORY (earlier completed tasks only) ===")
    print(f"  tasks in window: {d.n_history}")
    for wf in WF:
        r = {k.split('_', 2)[2]: v for k, v in d.history_features.items() if k.startswith(f"h_{wf}_")}
        if r and d.n_history:
            print(f"  {wf}: success {r['succ_rate']:.2f}  tokens {r['mean_tokens']:.0f}  latency {r['mean_latency']:.0f}s  "
                  f"fail {r['fail_rate']:.2f}")
    print("\n=== 3. PREDICTED UTILITY  U = Q - lambda*C - mu*L ===")
    if d.U is None:
        print("  (no model)")
    else:
        print(f"  lambda={d.lam}  mu={d.mu}   router: {d.made_by}")
        print("  workflow   Q-hat   C-hat   L-hat   U")
        for i, wf in enumerate(WF):
            mark = "  <== selected" if wf == d.choice else ""
            print(f"  {wf:8s}  {d.Q[i]:6.2f}  {d.C[i]:6.2f}  {d.L[i]:6.2f}  {d.U[i]:6.2f}{mark}")
    print(f"\n=== 4. DECISION: run {d.choice} only ===\n  {d.reason}")


def print_result(r: Dict) -> None:
    print(f"\n  ANSWER: {r['answer']}")
    print(f"  status={r['status']}  latency={r['latency_s']}s  LLM calls={r['llm_calls']}  tool calls={r['tool_calls']}  "
          f"tokens={r['tokens']}" + (f"  verifier={r['verifier_verdict']} revised={r['revised']}" if r['workflow'] == "P3" else ""))


def ensure_ollama(cfg: Config) -> None:
    import requests
    from .integrity import IntegrityError
    from .llm import assert_local_model
    try:
        assert_local_model(cfg.ollama_url, cfg.model)
    except IntegrityError as e:
        raise SystemExit(f"ERROR: {e}")
    try:
        tags = requests.get(cfg.ollama_url + "/api/tags", timeout=5).json()
    except Exception:
        raise SystemExit(f"Ollama is not reachable at {cfg.ollama_url}. Start it with: ollama serve")
    names = [m["name"] for m in tags.get("models", [])]
    if cfg.model not in names:
        raise SystemExit(f"Model '{cfg.model}' not found in Ollama. Installed: {names or 'none'}. "
                         f"Pull it (ollama pull <tag>) or pass --model <installed tag>.")


def serve_one(query: str, corpus: List[Paragraph], bundle: Optional[Bundle], nlp, llm: LLM, cfg: Config,
              cold_start: bool, compare_all: bool, log_path: Optional[Path]) -> Dict:
    task = make_task(query, corpus)
    d = decide(task, bundle, nlp, cold_start)
    show_decision(d, bundle)
    print(f"\n=== 5. EXECUTION of {d.choice} (live trace) ===")
    r = run_live(d.choice, task, llm, cfg, sink=lambda s: print("  " + s))
    print_result(r)
    others = {}
    if compare_all:
        print("\n=== 6. FOR DEMONSTRATION ONLY: the other workflows on the same query ===")
        print("  (a deployed router would not run these)")
        for wf in WF:
            if wf != d.choice:
                others[wf] = run_live(wf, task, llm, cfg)
                print(f"  {wf}: answer={others[wf]['answer']!r}  latency={others[wf]['latency_s']}s  tokens={others[wf]['tokens']}")
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "query": query,
                                "decision": {"choice": d.choice, "made_by": d.made_by, "n_history": d.n_history,
                                             "U": d.U}, "result": r, "others": others}, ensure_ascii=False) + "\n")
    return {"decision": d, "result": r, "others": others}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", help="question to answer (omit for an interactive prompt)")
    ap.add_argument("--bundle", default="models/demo_bundle.pkl")
    ap.add_argument("--corpus", default="data/demo_corpus")
    ap.add_argument("--llm", choices=["ollama", "mock"], default="ollama")
    ap.add_argument("--model", default=CFG.model)
    ap.add_argument("--cold-start", action="store_true", help="pretend there is no history yet")
    ap.add_argument("--compare-all", action="store_true", help="also run the other two workflows (demo only)")
    ap.add_argument("--log", default="results/serve_log.jsonl")
    ap.add_argument("--require-real", action="store_true", help="fail unless the bundle was trained on real trajectories")
    a = ap.parse_args(argv)
    cfg = Config(model=a.model)

    corpus = load_corpus(a.corpus)
    bundle = load_bundle(a.bundle) if Path(a.bundle).exists() else None
    if bundle is None:
        print(f"NOTE: no router bundle at {a.bundle}; defaulting to P1. Train one: python scripts/train_router.py")
    else:
        from .integrity import display_label
        print(f"EVIDENCE: {display_label(bundle.source)}")
        from .integrity import provenance_summary
        print(f"Provenance: {provenance_summary(bundle.provenance)}")
        print(f"Router bundle: source={bundle.source}, W={bundle.w}, lambda={bundle.lam}, mu={bundle.mu}, "
              f"trained on {bundle.n_train_tasks} tasks")
        if bundle.source == "synthetic":
            print("NOTE: this router was trained on SYNTHETIC trajectories: it demonstrates the mechanism, not a result.")
    if a.require_real:
        from .integrity import IntegrityError, assert_bundle_real
        if bundle is None:
            raise SystemExit("--require-real: no bundle found")
        try:
            assert_bundle_real(bundle, "--require-real")
            if a.llm == "mock":
                raise IntegrityError("--require-real cannot be combined with --llm mock")
        except IntegrityError as e:
            raise SystemExit(f"ERROR: {e}")
    nlp = get_nlp(bundle.nlp_kind) if bundle else RegexNLP()
    if a.llm == "mock":
        print("*** MOCK LLM: scripted placeholders, NOT a language model. Dry run of the flow only. ***")
        llm: LLM = MockLLM()
    else:
        ensure_ollama(cfg)
        llm = OllamaClient(cfg.model, cfg.ollama_url, cfg.timeout_s, cfg.seed, cfg.temperature)
        print(f"LLM: {cfg.model} via Ollama, temperature {cfg.temperature}, timeout {cfg.timeout_s:.0f}s")
    print(f"Corpus: {len(corpus)} paragraphs from {a.corpus}")

    queries = [a.query] if a.query else None
    while True:
        if queries is not None:
            if not queries:
                break
            q = queries.pop(0)
        else:
            try:
                q = input("\nQuery (empty to quit)> ").strip()
            except EOFError:
                break
            if not q:
                break
        print(f"\nQUERY: {q}")
        serve_one(q, corpus, bundle, nlp, llm, cfg, a.cold_start, a.compare_all, Path(a.log))


if __name__ == "__main__":
    main()
