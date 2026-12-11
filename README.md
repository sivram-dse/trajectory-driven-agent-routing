# Data-Driven Agent Orchestration: Learning Execution-Path Selection from Historical Trajectories

BITS Pilani WILP dissertation (DSECLZG628T) - initial prototype for the abstract viva.

## Idea in one paragraph
An LLM question-answering task can be solved by three execution paths of rising cost:
P1 direct ReAct agent, P2 planner-executor, P3 planner-executor + verifier.
No single path is best for every question. This project logs the trajectory of every
(task, path) execution and learns a router that picks the path with the best
quality-vs-latency utility, using only question features and past history.

## Status (2026-12-11)
| Component | Status |
|---|---|
| Real 50-task pilot | Done and validated: 150 records (148 ok, 2 P1 invalid_output), local Ollama, prompt v2, spaCy features. Exploratory |
| Main study | Completed and validated: 1,200 HotpotQA tasks, 3,600 workflow records; full report in `results/real_main_n1200/` (generated locally, not committed) |
| MuSiQue feasibility pilot | Completed: 30 answerable dev questions, stratified 10 each at 2/3/4 hops; 90 P1/P2/P3 records. Exploratory only; see `docs/musique-pilot.md` |
| Scoring | EM/F1 identical to the official `hotpot_evaluate_v1.py` on 20 fixed pairs |
| Integrity | Refuses synthetic/mock/cloud/remote models, configuration or model-digest changes on resume, incomplete stages |

The main run recorded 3,537 `ok`, 62 `invalid_output` (all P1), and 1 P3 timeout (during a power interruption). The learned router did not demonstrate a statistically clear utility improvement over the strongest simple baseline on the held-out test set. See `docs/experiment-methodology.md` and `docs/limitations.md` for scope and interpretation. Dataset files, trajectory logs, trained bundles, and generated results are intentionally excluded from this source repository.

The focused paper exploration is documented in [`docs/paper-exploration.md`](docs/paper-exploration.md). The separate MuSiQue pilot is summarized in [`docs/musique-pilot.md`](docs/musique-pilot.md); it leaves the completed HotpotQA results unchanged and is not evidence of cross-dataset superiority.

### What the pilot proves
- The real pipeline works end to end: local model, collection, validation, router training, experiments, demo.
- Workflow costs on this laptop: P1/P2/P3 about 509/2,022/2,571 tokens and 7.7/32.2/37.2 s per task.
- Failure modes are rare after the parser fixes (D-029, D-031): 2 of 150 records invalid_output, no timeouts or errors.
- Which workflow succeeds varies by task (best-per-task upper bound F1 0.85 vs 0.66 for P1), so routing has headroom;
  part of that gap is run-to-run noise, so it is an upper bound.

### What the pilot does not prove
- Nothing about whether the router beats the baselines: 10 test tasks, router chose P1 every time. No significance claim.
- No claim that P1 is better or worse than P2/P3: all paired confidence intervals include 0.

### The two invalid pilot outputs
Both are P1. The model replied with a tool call or a template placeholder instead of an answer on its last allowed
step (D-029). They are recorded as `invalid_output`, scored F1 0 and counted as failures. They are a genuine property
of the 3B model under the P1 budget (4% of P1 runs), not a pipeline error.

## Quick start (Windows)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q
python scripts/health_check.py --mode demo
python scripts/train_router.py --source synthetic   # SYNTHETIC demo router
python scripts/chat_ui.py                           # browser demo (tick "mock" if Ollama is not running)
python scripts/synthetic_experiments.py             # E1-E5 on synthetic data: pipeline demonstration, NOT findings
python scripts/real_pilot.py --data data/hotpot_train_v1.1.json   # real pilot end to end (needs Ollama, spaCy, dataset)
python scripts/real_main.py --data data/hotpot_train_v1.1.json --limit 300   # staged main run (then 600, 900, 1200)
```
Python >= 3.11 (newer accepted). Setup details: `docs/windows-setup.md`. Full instructions: `docs/main-run.md` (completed study, resume procedure, and staged-run history), `docs/demo-runbook.md`, `docs/real-pilot.md`, `docs/experiment-methodology.md`, `docs/limitations.md`. `docs/final-demo-viva.md` preserves the instructions used for the earlier 300-task viva demonstration.
Every output is labelled Synthetic demonstration / Real pilot (exploratory) / Real main experiment.

## Older preview (`demo/`)
`python demo/run_demo.py` is the early synthetic preview from the abstract viva (D-004). It is superseded by the pipeline above.

## Live demo: ask the router a question
```
python scripts/train_router.py --source synthetic   # once; SYNTHETIC trajectories (labelled as such)
ollama serve                                   # separate terminal; model pulled (see src/router/config.py)
python scripts/ask.py --query "Which was completed first, the Eiffel Tower or the Statue of Liberty?"
python scripts/ask.py --query "..." --cold-start     # no history yet -> question-only router
python scripts/ask.py --query "..." --compare-all    # also runs the other two paths (demo only)
python scripts/ask.py --llm mock --query "..."       # dry run without Ollama (placeholder answers)
```
Paragraphs come from `data/demo_corpus/*.txt` (one file per paragraph). One workflow runs per query.

### Browser chat window
```
python scripts/train_router.py --source synthetic      # once
python scripts/chat_ui.py           # opens http://127.0.0.1:8000
```
Ask a question in the chat; each answer has a collapsible routing card (features, predicted utility per workflow, which router decided) and the live execution trace. Toggles: Ollama or mock model, cold start, run the other two paths (demo only).
