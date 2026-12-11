# Final demo and viva runbook (stage 1: 300 tasks)

One page for the day. Longer background: `docs/demo-runbook.md`, `docs/viva-walkthrough.md`, `docs/main-run.md`.

## 1. Launch the real local demo (about 2 minutes)
PowerShell, in `D:\Dissertation-router`:
```
.venv\Scripts\Activate.ps1
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" list        # must show qwen2.5:3b-instruct-q4_K_M (Ollama app running)
python scripts/validate_collection.py --data data\hotpot_train_v1.1.json --pilot data\trajectories_pilot.jsonl --main data\trajectories_main.jsonl --main-limit 300
python scripts/chat_ui.py --bundle models\real_main_n300_bundle.pkl
```
- In the page choose **Ollama (real model)**, not Mock. Everything runs on `http://localhost:11434`; nothing leaves the laptop.
- Port 8000 busy (an older demo is still open)? Close it, or add `--port 8800`.
- The live demo retrieves from `data\demo_corpus` (10 landmark articles), not from HotpotQA. Good questions:
  "Which was completed first, the Eiffel Tower or the Statue of Liberty?",
  "Who designed the Statue of Liberty, and what else did he design?". A question about anything else gets
  "not found" or a weak answer: retrieval has no document for it. That is expected, not a router fault.

## 2. Show the provenance banner (30 seconds)
The banner at the top of the page reads `[Real main experiment] Router trained on 180 REAL_MAIN tasks, model
qwen2.5:3b-instruct-q4_K_M; provenance: ... dataset sha256 2b92b29cd260; ... main trajectories 52ef322ce949; seed 42;
prompt v2; ... REDUCED SCOPE: first 300 of 1200 stream tasks; model digest 357c53fb659c`. Point at three things:
1. the evidence label (real, not synthetic; a synthetic bundle shows a red warning instead);
2. the hashes and model digest: they identify exactly which dataset, trajectory files and model weights trained it
   (compare with `REPORT.md` or `certutil -hashfile data\trajectories_main.jsonl SHA256`);
3. "REDUCED SCOPE": this is an interim stage.
Then open `results\real_main_n300\REPORT.md`: status table, Ollama 0.40.19, model digest, sessions, first/last record time.

## 3. Explain P1 / P2 / P3 (30 seconds)
- **P1, ReAct**: one loop of think, search/read, observe; at most 4 tool calls, then a forced final answer. Cheapest.
- **P2, planner-executor**: split the question into up to 3 sub-questions, answer each with a short ReAct loop
  (2 tool calls each), then compose the final answer. About 4 times the tokens of P1.
- **P3, P2 plus verifier**: a verifier checks the answer against the evidence and allows one revision. Most expensive.
All three use the same local model, the same BM25 tools (k = 3) and the same prompts (version v2).

## 4. Collection runs all three; live routing runs one (the key distinction)
- **Offline collection** ran P1, P2 and P3 on every task (900 runs for 300 tasks). That gives the full outcome table
  the router learns from and lets every policy be evaluated on the same tasks (replay), with no extra model calls.
- **Live routing** runs only ONE workflow per question: the router predicts quality, cost and latency for each and
  picks the highest utility U = Q - lambda*C - mu*L, using question features plus the rolling history of recent outcomes.
- The tick-box "Also run the other two paths" is for the demo only; it is not part of the router's cost.

## 5. What the 300-task result shows (all numbers from `results\real_main_n300\summary.md`)
- The pipeline works end to end on real data: 300 tasks, 900 records, 882 ok, 18 invalid_output, 0 timeout, 0 error,
  full provenance, chronological split 180/60/60, all selection on train/validation only.
- Workflow trade-off on this model: P1 is about as accurate as P2 and P3 (test F1 0.51 vs 0.44 and 0.50) at roughly a
  quarter of the tokens and latency. Extra planning and verification do not pay for themselves with a 3B model here.
- Under the cost-aware utility the router scores higher than always-P2 and always-P3 (utility difference +0.24 to
  +0.30 in both replays, 95% CIs above 0; six uncorrected comparisons, interim data). This comes from choosing the cheap workflow, not from higher accuracy: the F1 differences against P2 and
  P3 have CIs that include 0.
- The oracle (perfect per-question choice) reaches F1 0.68 vs 0.51: there is headroom for routing to exploit.

## 6. What it does NOT show (say this before you are asked)
- It does **not** show that the router is better than the best fixed workflow. Against always-P1 the router differs on one
  test task (full-information replay, d F1 +0.013, 95% CI [0.000, +0.040], McNemar p = 1.0); in the deployed replay it
  picks P1 every time and is identical to always-P1.
- 60 test tasks is too small: the power analysis needs about 640 for a 0.05 F1 difference. Stages 600/900/1,200 exist
  for this. The 1,200-task stage is the primary result; 300 is interim and labelled reduced scope everywhere.
- It does not generalise beyond HotpotQA distractor, this model, these prompts and this laptop. Latency is
  hardware-specific (stage 1 medians are 10-13% above the pilot across all three workflows; a uniform shift).
- Ollama at temperature 0 is not perfectly repeatable: 43 of 48 re-collected records gave the same answer (D-034).

## 7. The 18 invalid outputs (if asked)
- All 18 are P1 (6.0% of P1; P2 and P3 have none). Each used the full budget: 5 model calls (4 loop turns plus the
  forced "answer now" turn) but only 1-2 searches, i.e. the model replied off-format 2-3 times and the forced final turn
  still gave no usable answer (for example a bare `search[...]` instead of an answer; parser rules D-029, D-031).
- They are recorded as failures (F1 0, success 0), kept in the data, never retried and never turned into an answer.
  Hiding them would make P1 look better than it is.
- Why only P1: its final answer must come out of the same 4-step loop. P2/P3 end with a separate compose turn that gets
  all sub-question findings and is asked only for the final answer; a failed sub-step becomes "no answer found" in the
  findings and lowers quality instead. The compose turn can fail too, but did not in 600 P2/P3 runs here.
- The router sees this through history: P1's failure rate is part of the quality it learns.

## 8. If something goes wrong on the day
- `Ollama is not reachable`: start the Ollama app (Start menu), wait 10 s, reload. The page never falls back to Mock.
- `model not found`: `ollama list`; the bundle needs `qwen2.5:3b-instruct-q4_K_M`.
- Slow first answer: the model loads into memory on the first call (10-20 s); later calls are faster.
- Fall-back plan: show `results\real_main_n300\summary.md` and the E3/E4 plots; they need no model.

## 9. Extending the study (not on the day; each stage about 6.5 h, laptop plugged in)
```
python scripts/real_main.py --data data\hotpot_train_v1.1.json --limit 600     # collects tasks 301-600 only
python scripts/real_main.py --data data\hotpot_train_v1.1.json --limit 900     # then 601-900
python scripts/real_main.py --data data\hotpot_train_v1.1.json --limit 1200    # then 901-1200 (primary result)
```
Existing records are never re-run; a different dataset, model digest or configuration stops the run; an interrupted
run resumes with the same command. Outputs: `results\real_main_nN\`, `models\real_main_nN_bundle.pkl`.
