"""Real-LLM smoke test: run P1, P2, P3 on 2 demo-corpus questions with Ollama; check outputs are well-formed.
  python scripts/smoke_llm.py        (needs `ollama serve` and the model pulled)
Exit 0 only if every workflow returned a valid answer."""
import sys
sys.path.insert(0, "src")
from router.config import CFG
from router.llm import OllamaClient
from router.serve import ensure_ollama, load_corpus, make_task, run_live

ensure_ollama(CFG)
llm = OllamaClient(CFG.model, CFG.ollama_url, CFG.timeout_s, CFG.seed, CFG.temperature)
corpus = load_corpus("data/demo_corpus")
bad = 0
for q in ("Who designed the Sydney Opera House?", "Which was completed first, the Eiffel Tower or the Statue of Liberty?"):
    task = make_task(q, corpus)
    for wf in ("P1", "P2", "P3"):
        r = run_live(wf, task, llm, CFG)
        ok = r["status"] == "ok" and bool(r["answer"])
        bad += not ok
        print(f"{wf} {'OK ' if ok else 'BAD'} status={r['status']} answer={r['answer']!r} tokens={r['tokens']} {r['latency_s']}s")
sys.exit(1 if bad else 0)
