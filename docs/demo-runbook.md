# Demo runbook

For the final demo/viva with the real 300-task router, use `docs/final-demo-viva.md` (one page).

Evidence labels used everywhere (CLI banner, browser banner, `config.json`, `summary.md`):
**Synthetic demonstration** / **Real pilot (exploratory)** / **Real main experiment**.

## 1. Setup (Windows; Python >= 3.11, newer versions accepted)
```
py -3.11 -m venv .venv && .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python scripts/health_check.py            # --mode demo (default)
python -m pytest -q
```
Other modes: `--mode real-pilot` (packages, spaCy + model, HotpotQA file, Ollama, model; NO trajectory files),
`--mode real-main` (+ validated pilot trajectories), `--mode real-experiment --scope pilot|main` (validated trajectories; no Ollama).
Each exits 1 and names the missing item. Windows venv setup: `docs/windows-setup.md`.

## 2. One-command demos (no Ollama, no dataset)
| Goal | Command |
|---|---|
| Train the demo router (SYNTHETIC) | `python scripts/train_router.py --source synthetic` |
| CLI dry run (mock LLM) | `python scripts/ask.py --llm mock --query "Which was completed first, the Eiffel Tower or the Statue of Liberty?"` |
| Browser dry run (mock LLM) | `python scripts/chat_ui.py` then tick **mock** in the page |
| Synthetic E1-E5 + plots | `python scripts/synthetic_experiments.py` |

Expected: the CLI prints the question features, the history window, the router's utilities per workflow, the chosen
workflow and who made the decision (task+history router / task-only cold start / default), then a live trace of
ONE workflow and the answer. The mock LLM answers are scripted placeholders and are labelled so.

## 3. Real model demo (needs Ollama + model)
```
ollama serve
ollama pull qwen2.5:3b-instruct-q4_K_M     # or pass --model <installed tag>
python scripts/smoke_llm.py                # P1, P2, P3 on two demo questions; exit 1 if any invalid
python scripts/chat_ui.py                  # untick mock
```
If Ollama is unreachable the browser shows the diagnostic and runs nothing; it never silently switches to mock.
The bundle is still **Synthetic demonstration** until you train a real one (see `docs/real-pilot.md`).
`python scripts/ask.py --require-real ...` refuses synthetic bundles and mock mode.

## 4. Troubleshooting
- `Ollama is not reachable` -> `ollama serve`; check `http://localhost:11434`.
- `Model ... not found` -> `ollama list`; pass `--model` with the installed tag.
- `spaCy model unavailable` -> `python -m spacy download en_core_web_sm` (real training/experiments refuse without it).
- `pytest` not found -> `python -m pytest`.
- Port busy -> `python scripts/chat_ui.py --port 8800`.

## 5. Viva script (90 seconds)
1. "Three workflows answer the same question: P1 ReAct, P2 planner-executor, P3 planner plus verifier."
2. "Offline I logged all three on every task. The router learns, from question features and the rolling history of recent
   outcomes, which workflow gives the best utility U = Q - lambda*Cost - mu*Latency."
3. Run a query. "Only one workflow runs now. The decision panel shows the features, the history window and why."
4. Cold start: tick cold-start. "With no usable history the task-feature-only router decides; with no bundle it defaults to P1."
5. "A new question needs no history of its own: question features exist for any text; history describes recent workflow behaviour."
6. State the evidence label on screen aloud.

## 6. Synthetic versus real evidence
Synthetic outputs demonstrate that the mechanism and pipeline run. They are generated, not measured, and must never be
quoted as findings. Only `real_main` outputs (>= 900 complete tasks, all of P1/P2/P3) support thesis claims;
`real_pilot` is exploratory (50 tasks).
