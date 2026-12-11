# Limitations (state these honestly at the viva)
- **The main study is a single 1,200-task HotpotQA distractor run with one local 3B model.** It is a useful controlled baseline, but does not establish cross-dataset or cross-model generalization. The 50-task pilot is exploratory and separate from the main study.
- Synthetic outputs (`demo/`, `results/*synthetic*`, `models/demo_bundle.pkl`) are generator output, not findings.
- Offline replay: the full-information replay gives the history all three outcomes, which a deployment would not have;
  the deployed replay (chosen workflow only) is the realistic bound. Report both.
- Success is F1 >= 0.5 (D-007); EM/F1 reported separately. The scoring implementation was diffed against the official
  HotpotQA evaluation script on 20 fixed hand-written answer pairs (20/20 agreement); this checks scorer compatibility,
  not the correctness of the model predictions.
- A 3B model: P2/P3 overhead often outweighs gains; a router that mostly picks P1 is a legitimate outcome.
- lambda/mu are operator prices; evaluation uses fixed reference prices (D-017) with a sensitivity grid.
- Live queries have no gold answer, so served queries do not update the rolling history.
- Local timing depends on the machine; latency comparisons are valid only within one collection run.
- Single dataset (HotpotQA distractor), single model, English only. P1 max 4 tool steps, P2 max 3 sub-questions.
- Literature: AgentRouter (arXiv:2609.22951) is an ICML 2026 workshop paper on step-level model-tier routing;
  Aragog (arXiv:2511.20975) is about serving throughput. Neither routes between whole workflows; both citations were verified to exist.
- **Scoring verification (2026-11-28).** EM/F1 in `src/router/scoring.py` were diffed against the official `hotpot_evaluate_v1.py`
  (raw.githubusercontent.com/hotpotqa/hotpot/master, sha256 d35fc91a6db21d791dbdda11daf3856e9359f5701d54e3eefba20d88fecc02c0)
  on 20 fixed hand-written prediction/gold pairs (articles, punctuation, yes/no/noanswer, partial overlap, empty, non-ASCII): 20/20 identical.
  Not yet verified: agreement on real model predictions (none exist yet). Supporting-fact metrics are not used by this project.
- **LangGraph.** The tested execution path is plain Python (`agents.py`). `graphs.py` is an optional wrapper; nothing in
  collection, serving or experiments calls it. Its test with the real `langgraph` package is skipped unless the package is
  installed; the always-run test checks only our wiring against a stub. Do not claim LangGraph execution of the experiments.
- The Windows setup script was written but not executed by the assistant.
- **Run-to-run variation at temperature 0.** Re-running 32 pilot (task, workflow) pairs with the same model, prompt, seed and
  temperature 0: of the 30 that had an answer both times, 25 were identical and 5 differed (the other 2 were sleep timeouts). Ollama on this machine is not bit-for-bit reproducible, so a single run per (task, workflow) carries sampling-free
  but non-zero execution noise. Latency also varies by a few seconds between runs.
- **Dataset bytes.** The HotpotQA file was rebuilt from the official HuggingFace mirror (D-027) because the CMU host is gone;
  its SHA-256 identifies the rebuilt file, not the original download.
- **Trajectory records do not store traces.** Traces quoted in the decision log were captured by live re-runs, which can differ
  from the recorded run (see run-to-run variation above).
- **Abstentions are answers.** Replies such as "Unknown", "No" or "None" are scored as answers (F1 0 unless gold), not as
  invalid_output; only tool calls and echoed template placeholders are invalid (D-029, D-031).
- **Latency depends on machine load.** Ollama runs on the laptop CPU; anything else running during collection inflates
  latency. During main stage 1 (2026-11-29, from 13:23) development checks ran concurrently, at Idle priority from
  about 13:45. Records from that window may carry slightly inflated latency; REPORT.md gives first/last record times.
- **Session provenance starts with D-033.** The pilot and main stage 1 have no per-session log; their model digest and
  Ollama version come from labelled observations through the local API (2026-11-29), consistent with `ollama list`
  on 2026-11-28. From stage 2 on, every collection session is logged and a changed model digest is refused.
