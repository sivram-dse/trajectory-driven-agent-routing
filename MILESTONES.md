# Milestones

Status key: [ ] not started, [~] in progress, [x] done and reviewed.
Design and development window: 8-21 Nov 2026. Pilot (M8) should start by about 19 Nov so the main run can begin 22 Nov.

| # | Milestone | Proposal ref | Concept to understand first | Done when |
|---|---|---|---|---|
| [x] M0 | Repo, config, seeds, trajectory-log schema | 5.4, 5.7 | Reproducibility, JSONL/Parquet | Schema validates a dummy record |
| [~] M1 | HotpotQA loader, stratified 1,200 sample, 50-task pilot, stream order | 5.2 | Stratification, seeded sampling | Same seed gives same task IDs |
| [~] M2 | BM25 `search` and `read` tools over the 10 paragraphs | 5.3 | BM25, distractor setting | Gold paragraphs retrieved on sample questions |
| [~] M3 | Scoring: official EM and F1; malformed answers score 0 | 8 | Answer normalisation | Matches official script on samples |
| [~] M4 | P1 Direct ReAct agent (LangGraph + Ollama) | 5.3 | ReAct, LangGraph state | Runs on 5 questions, trace readable |
| [~] M5 | P2 Planner-executor | 5.3 | Question decomposition | Sub-questions sensible on 5 questions |
| [~] M6 | P3 Verifier with one revision | 5.3 | Support checking | Verdict and revision flag logged |
| [x] M7 | Resumable overnight runner and logger | 5.4, 5.7 | Idempotency, timeouts | Kill and restart gives no duplicates |
| [ ] M8 | 50-task pilot and review; freeze config | 5.2, 5.7 | Throughput, failure modes | Timing compared with 5.7 estimates |
| [~] M9 | Task features and rolling history with leakage tests | 5.5 | Leakage, cold start | Test proves history never sees future tasks |
| [~] M10 | Per-workflow predictors and linear utility router | 5.6 | Logistic/ridge regression, lambda/mu | Tuned on validation only |
| [~] M11 | Replay engine and baselines | 6 | Offline evaluation | Oracle >= every other policy |
| [~] M12 | Experiments E1-E5 and statistics | 7, 8 | Paired bootstrap, McNemar | Figures regenerate from one command |

Note: `demo/` is a synthetic pipeline preview for the abstract viva (D-004); it does not complete any milestone.

## Status notes (2026-11-23)
Built offline: no HotpotQA file, Ollama, scikit-learn, spaCy, rank-bm25 or langgraph in the build environment. Tests use synthetic fixtures, a fake LLM and numpy stand-in models (tests/helpers.py).
- [~] = code and its offline test pass; the "Done when" on real data/model has NOT been run (M1 real task IDs, M2 gold retrieval via scripts/check_retrieval.py, M3 official-script match, M4-M6 on 5 real questions, M9-M12 with real features/models/trajectories).
- M8 not started (needs Ollama + data): `python scripts/collect.py pilot data/hotpot_train.json`.

- Live demo (2026-11-25): `scripts/ask.py` routes one query to one workflow and shows the trace; the demo router is trained on SYNTHETIC trajectories. Real execution needs Ollama + the model; not yet run by me.
- Bug fixed 2026-11-25 (D-017): lam/mu tuning always returned (0, 0); now scored under a fixed reference utility.

## Per-milestone loop
Learn -> Plan (approve) -> Build small -> Review diffs -> Test -> Explain-back quiz -> Commit + decision-log entry.

## Status notes (2026-11-28, audit and hardening)
- Added evidence-integrity layer: dataset schema check (`scripts/check_data.py`), collection completeness (`scripts/validate_collection.py`), provenance labels on bundles (synthetic / real_pilot / real_main), refusal of synthetic, incomplete or no-spaCy real runs, `config.json` with evidence label beside every experiment output.
- Added `scripts/health_check.py`, `smoke_llm.py`, `real_pilot.py`, `synthetic_experiments.py`; E1 now reports completion/invalid/timeout/error/verifier-rejection rates; tree router added to E3; E5 runs in full and deployed modes.
- Status unchanged: M1-M12 stay [~]. Nothing was run on real HotpotQA data or a real model; those "Done when" checks remain open. M8 (pilot) is the next real step: `python scripts/real_pilot.py --data data/hotpot_train_v1.1.json`.

## Status notes (2026-11-28, pilot-path hardening)
- Health modes (D-023), metadata/provenance validation (D-024), bundle provenance with UI/CLI display, LangGraph position (D-025), scoring cross-check (D-026), real_pilot ordering fix and REPORT.md, Windows setup. Still no real run: M8 and everything on real data remain open.

## Status notes (2026-11-28, first real-environment run)
- Ollama 0.40.19 installed; `ollama list` shows `qwen2.5:3b-instruct-q4_K_M` (local, no :cloud), matching CFG.model.
- `pytest -q`: 117 passed, 0 skipped (langgraph, rank_bm25, spaCy en_core_web_sm installed).
- `smoke_llm.py` on the real model: P1/P2/P3 returned status=ok on both smoke questions (8-40 s per run).
- M3: diffed against the official hotpot_evaluate_v1.py on 20 fixed pairs, 20/20 identical (see docs/limitations.md). Left [~] pending your review.
- Dataset: CMU host is gone (NXDOMAIN); rebuilt from the official HuggingFace mirror (D-027). DATA CHECK OK, 90,447 rows.

## Status notes (2026-11-28, real pilot run)
Each [~] below has had its "Done when" run on real data/model but is left [~] until you review it.
- M1: real file; same seed gave the same 50 pilot IDs across three runs (resume + validation would refuse otherwise). 838 short-context
  questions excluded from sampling (D-027).
- M2: `check_retrieval.py D 100`: gold-paragraph recall@4 = 0.790.
- M3: official-script diff 20/20 (fixed pairs). Not yet diffed on real predictions.
- M4-M6: ran on 50 real questions each; P3 verdicts logged (rejection rate 0.40). Traces and sub-questions NOT yet read by a human.
  Parser bug found and fixed: bare `search[...]` returned as an answer (D-029).
- M7: Modern Standby froze/throttled 32 of 150 records; quarantined and re-collected (D-028); collect.py now keeps Windows awake (D-030).
- M8 [~]: 50 tasks x 3 = 150 records, all ok, COLLECTION OK (trajectories sha 73e0d9ca...). Timing vs 5.7: P1/P2/P3 = 8.7/37.0/43.6 s
  (estimate 30/60/80); ~89 s per task (estimate ~3 min); main run ~30 h (estimate ~60 h). Config NOT frozen: the pilot data predates
  the D-029 parser fix, so its P1 invalid rate (0.0) is understated; re-collect the pilot before sign-off.
- M10-M12: real_pilot bundle and exploratory E1-E5 produced (results/real_pilot). 10 test tasks: no finding claimed.
- Demo: `chat_ui.py --bundle models/real_pilot_bundle.pkl` shows "Real pilot (exploratory)", the model and provenance; one live
  Ollama query answered (P1, 'Jorn Utzon', 13.8 s).

## Status notes (2026-11-29, pilot re-collected: final v4, prompt v2)
Supersedes the 2026-11-28 pilot numbers above. Earlier runs are archived in data/archive_pilot_v1..v3 (none deleted).
- Why re-collected: parser fixes D-029 (tool call returned as an answer) and D-031 (bare `search[...]` actions refused;
  failed sub-questions passed on as "None"). CFG.prompt_version is now v2.
- v4: 150 records, COLLECTION OK, trajectories sha 902f9f79...; status ok 148, invalid_output 2 (both P1); no timeouts or
  errors; no Modern Standby during collection; every record prompt v2.
- Per workflow (sanity only): P1/P2/P3 completion 0.96/1.00/1.00; tokens 509/2,022/2,571; latency 7.7/32.2/37.2 s;
  mean tool calls 1.0/3.5/3.6; P3 verifier rejection 0.30.
- Traces read (live re-runs, since records do not store traces): P1 x3, P2 x2, P3 x1. Sub-questions sensible, actions executed.
  M4-M6 still need your own read of more traces before [x].
- Open edge case: 1 P3 answer is the string "None" (verifier rejected, revision replied "Final Answer: None"); scored F1 0.
- M8 still [~]: config can be frozen at prompt v2 once you accept the open edge case. Timing vs 5.7: ~77 s/task (estimate ~3 min).
- Demo with the v4 bundle: banner "Real pilot (exploratory)", prompt v2 provenance; live query OK.

## Status notes (2026-11-29, main run plan)
- Main run staged (D-032): first 300 of the 1,200-task stream, about 6.5 h. Command:
  `python scripts/real_main.py --data data/hotpot_train_v1.1.json --limit 300` (extend later with a larger --limit).
- Stage 1 (--limit 300) DONE 2026-11-29: 300/300 tasks, 900 records validated (882 ok, 18 P1 invalid_output);
  16 tasks re-collected per D-034. Report results/real_main_n300/REPORT.md (interim, reduced scope).
- D-035 (2026-11-29): reports state scope and record status explicitly; main comparisons with paired CIs; leakage
  audit; crash-truncated-file resume guard; final runbook docs/final-demo-viva.md. Analysis regenerated, numbers unchanged.
- Plan: 4 increments of 300 (--limit 300, 600, 900, 1200); primary result = 1,200; earlier stages are interim checks (D-032).
  Stages below 900 are under the proposal minimum: needs supervisor confirmation; outputs are labelled REDUCED SCOPE.

## Status notes (2026-11-29, reproducibility review D-033)
- Reporting distinguishes ok / invalid_output / timeout / error everywhere; paired effect sizes for router vs every policy.
- Resume now also checks agent limits and the model digest; session logging from stage 2 on; local-only enforced.
- Tests: 157 -> see final count in the review summary. Main runbook: docs/main-run.md.
