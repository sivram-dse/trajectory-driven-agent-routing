# Decision log

## D-001 (M0) Record identity
- Choice: record_id = task_id + ":" + workflow. Splits are by task_id.
- Alternatives: random UUID per record (loses the link between a task's three records).
- Reason: deterministic, makes the runner idempotent (skip existing record_id) and prevents a task landing in two segments.

## D-002 (M0) stream_position
- Choice: fixed once from the seed in M1; identical for all three workflows of a task.
- Reason: rolling-history features must see the same past for every workflow and every replay.

## D-003 (M0) invalid_output rule
- Choice: rule-based (is_valid_answer). Placeholder = non-empty after strip; revisit in M4-M6.
- Reason: F1 = 0 must never be ambiguous between a wrong answer and a missing one.

## D-004 (pre-M1) Synthetic demo for the abstract viva
- Choice: `demo/` generates synthetic trajectories through the real schema to show the pipeline end to end.
- Alternatives: slides only; start real M1-M8 (not feasible before the viva).
- Reason: lets the supervisor see split, leakage check, router, baselines and replay running. Results are NOT findings; the generator assumes path heterogeneity. Thesis-critical modules (features, history window, splits, utility, baselines) must be rewritten by Siv in M9-M11 with TODO(siv) ownership.

## D-005 (pre-M1) Linear utility in the demo
- Choice: U = F1 - lambda x latency/100, lambda fixed at 0.3 in the demo (tuned on validation in the real study).
- Reason: interpretable and reproducible, not claimed optimal (matches guide feedback to justify this upfront).

## D-006 (M7) P3 verdict optional on failed runs
- Choice: schema requires verifier_verdict/revised only when status is ok; failed P3 runs may leave them None.
- Alternatives: force a verdict on failures (invents data).
- Reason: a run that timed out before the verifier has no verdict; do not fabricate one.

## D-007 (M10) Realised quality = success indicator (F1 >= 0.5)
- Choice: U_real = success - lam*C_norm - mu*L_norm; Q-hat is P(success). F1/EM reported separately.
- Alternatives: use F1 as Q (mismatches what the logistic model predicts); use EM.
- Reason: Q-hat is a probability of a correct answer (5.6); success threshold follows 5.5.

## D-008 (M9) Full-information vs deployed history
- Choice: replay supports mode="full" (history gets all 3 logged outcomes, as 5.1) and mode="deployed" (only the chosen workflow's outcome). Both reported for history-using policies.
- Alternatives: full only.
- Reason: full mode gives a router information a live system would not have; deployed shows the gap. Training features are built in full mode (logs contain all three).

## D-009 (M9) Cold start and window
- Choice: HistoryStore is seeded with pilot outcomes; W in {10,20,50} chosen on validation by tuned validation utility. Per-workflow stats over the last W tasks, skipping tasks where that workflow was not observed.
- Reason: follows 5.5; pilot tasks are disjoint from the main stream so no leakage.

## D-010 (M10) lam/mu tuning and normalisation
- Choice: Norm (min-max of log1p tokens / log1p latency) fitted on the full training segment, also for E2 prefixes; lam, mu from the 5x5 grid by validation realised utility; ties -> smaller lam+mu.
- Alternatives: re-fit normalisation per training fraction (utilities not comparable).

## D-011 (M4-M6) Agents as plain state machines, LangGraph as a shell
- Choice: workflows are explicit Python loops (testable with a fake LLM); graphs.py runs each as a one-node LangGraph.
- Alternatives: node-per-step LangGraph graphs (more faithful to LangGraph idioms, untestable here).
- Reason: langgraph is not installed in the build environment. REVIEW: decide before the viva whether to expand into node-per-step graphs.

## D-012 (M4-M6) Answer parsing
- Choice: "Final Answer:" prefix parsed; if missing, first line used unless empty or an Action line (then None -> invalid_output). P2 sub-questions use max 2 tool steps each (assumption, not in proposal).
- Reason: never score a guess for an unfinished action; per-sub-question budget bounds P2 latency.

## D-013 (M1) Stratification
- Choice: proportional allocation over (type, level) strata, largest remainder; pilot drawn disjoint from the remainder; stream = seeded shuffle.
- Note: the dev distractor set has only level "hard"; the proposal samples the train split, which has all levels.

## D-014 (M11) Baseline definitions
- Rule-based K, X tuned on training; Cheapest-path and Rolling-history-only use the last W tasks; Best-global-history fixed from training; Random uses seed*1000003+position; Oracle reads logged truth (reference only).

## D-015 (M12) E5
- Choice: from the test-stream midpoint P2 outcomes fail with prob 0.5 (seeded) and gain +30 s, applied to logged outcomes. Recovery = first step (after one block of 20) where the rolling P2 share is at most half its pre-onset share.
- Alternatives: other recovery definitions; flagged as my operationalisation of "recovery time".

## D-016 (M2) BM25 fallback
- Choice: tools.py uses rank-bm25 when installed; otherwise a built-in BM25Okapi with the same formula, so the demo runs on a machine without the package.
- Alternative: hard dependency (fails on an offline machine).
- Reason: examiner-demo robustness. Equivalence to rank-bm25 is not yet checked against the real package; install it and compare before reporting any retrieval number.

## D-017 (M10/M12) Reference utility for tuning and evaluation  [bug fix]
- Problem found: Router.tune scored each candidate (lam, mu) under its own weights. A smaller penalty always gives a larger number, so tuning always returned (0, 0) and every policy was evaluated on quality alone.
- Choice: every candidate is scored under one fixed reference utility (Config.ref_lambda = ref_mu = 0.25, the grid midpoint). Routing weights are tuned on validation under that yardstick. All policies in E2-E5 are evaluated under the same reference prices; E4 reports the sensitivity grid.
- Alternatives: choose the weights to maximise success subject to a cost budget; report a Pareto set only.
- Reason: lam and mu are operator prices, not hyper-parameters that can be "fit" by their own score. Needs supervisor confirmation of the reference point.

## D-018 (serving) Live routing demo design
- One workflow runs per query. `--compare-all` runs the other two for demonstration only.
- Cold start: fewer than min_history (5) completed tasks in the history window, or --cold-start -> the task-feature-only router decides; with no trained bundle the default is P1 (cheapest).
- A "new" question needs no history of its own: question features exist for any question; rolling history describes recent workflow performance, not individual questions.
- Live queries have no gold answer, so their F1 is unknown. Served queries are logged (results/serve_log.jsonl) but do not update the rolling history, which comes from the logged trajectory data.
- The demo router is trained on SYNTHETIC trajectories until real collection exists (`python scripts/train_router.py --source real_pilot|real_main ...` replaces it). Mock LLM is for dry runs only and is labelled as such.

## D-019 Evidence labels and explicit failures
- Choice: bundle/outputs carry one of synthetic | real_pilot | real_main. Real runs raise IntegrityError (exit non-zero) on a missing dataset, incomplete P1/P2/P3 logs, synthetic/mock/other-model records, wrong seed or prompt version, missing spaCy, or a synthetic Study.
- Alternatives: warn and continue (previous behaviour for spaCy: silent regex fallback); a single "real" label.
- Reason: a fallback that quietly changes the evidence class is a research-integrity risk. Synthetic path stays, clearly labelled, for demos and tests.

## D-020 Pilot-only experiments are exploratory
- Choice: `run_experiments.py --evidence real-pilot` uses the 50 pilot tasks (30/10/10, no warm history); outputs say "Real pilot (exploratory)". Real-main needs >= 900 complete tasks.
- Reason: 10 test tasks cannot support a significance claim; the label prevents over-reading.

## D-021 E5 in both replay modes; tree router in E3
- Choice: E5 reports deployed (primary) and full-information replay; E3 includes the depth-4 tree router beside the logistic router.
- Reason: proposal asks for both replay modes and an interpretable alternative.

## D-022 Collection metadata
- Choice: collect.py writes `<log>.meta.json` (model, prompt version, seed, temperature, timeout, dataset sha256, sizes) and validate_collection checks every record against the config.

## D-023 Health-check modes
- Choice: demo | real-pilot | real-main | real-experiment. real-pilot needs no trajectory files; real-main needs validated pilot trajectories; real-experiment needs validated trajectories and no Ollama. Python rule is >= 3.11.
- Alternatives: single `--target real` (required files that collection itself creates, so a clean first run could not pass).
## D-024 Collection and bundle provenance
- Choice: `<log>.meta.json` is mandatory and checked against dataset SHA-256, model, prompt version, seed, temperature, timeout, task/record counts and mode; real bundles require full provenance and are refused on load if it is missing.
- Reason: a trajectory file or bundle from a different dataset/config must never be silently accepted.
## D-025 LangGraph is an optional wrapper
- Choice: plain-Python workflows are the tested execution path; graphs.py is tested with a stub always and with real langgraph when installed.
## D-026 Scoring cross-check
- Choice: reference fixture written from a published copy of the official metric; not claimed as official verification.
## D-027 (M1) Dataset source and 10-paragraph eligibility
- Problem found (2026-11-28): the official download host curtis.ml.cmu.edu no longer resolves (NXDOMAIN).
- Choice: rebuild `data/hotpot_train_v1.1.json` from the HotpotQA organisation's HuggingFace mirror (`hotpotqa/hotpot_qa`,
  config distractor, split train; parquet SHA-256 match HF's published LFS hashes) with `scripts/convert_hf_parquet.py`,
  a pure restructuring (id -> _id, struct lists -> [title, ...] pairs; no text changed). 90,447 rows, as in v1.1.
  Provenance in `data/hotpot_train_v1.1.json.source.json`. The file hash differs from the CMU original, so the manifest hash
  identifies this rebuilt file, not the original bytes.
- Problem found: 838 of 90,447 train questions (0.93%) have 2-9 context paragraphs in the source itself; the schema check
  required exactly 10 and rejected the real file.
- Choice: such rows are valid (counted in the manifest, `n_eligible_10_paragraphs`), but `build_sample` draws main and pilot
  only from questions with the full 10-paragraph distractor context, so every task sees the same setting (proposal 5.3).
  More than 10 or 0 paragraphs is still rejected.
- Alternatives: accept short contexts in the sample (easier, lower-distractor tasks would bias P1); pad them (invents data).
- Effect: sample IDs are drawn from 89,609 eligible questions. No trajectories existed before this change.
## D-028 (M8) Records contaminated by Windows Modern Standby are re-collected
- Problem found (2026-11-28, first real pilot): the laptop entered Modern Standby on its idle timer while collection ran.
  Two runs were logged as timeouts with 0 tokens (P2 304 s; P3 4,342 s, spanning a 74-minute standby), and P1 runs completed
  during standby took 13-18 s versus the usual 7-9 s, i.e. latency was inflated by OS throttling.
- Rule (objective, decided before looking at answers or F1): every record whose execution interval [timestamp - latency_s,
  timestamp] overlaps a Kernel-Power 506 -> 507 (enter/exit Modern Standby) interval, with 1 s tolerance, is quarantined
  and re-collected. 32 of 150 records matched; 118 were kept unchanged.
- Files: `data/trajectories_pilot.with_standby.jsonl.bak` (original 150), `data/trajectories_pilot.quarantined_standby.jsonl`
  (the 32 removed). Re-collection used the same model, prompt version, seed and dataset; the runner skips existing record ids,
  so only the 32 pairs were re-run, with the system kept awake (SetThreadExecutionState).
- Alternatives: keep them (latency is a utility term, so inflated latencies bias the router toward cheap paths); drop only the
  2 timeouts (leaves throttled latencies in); re-collect all 150 (unnecessary for records with no overlap).
- Prevention: collection keeps the system awake (D-030).
## D-029 (M4) A bare tool call is not an answer  [bug fix, found by the real pilot]
- Problem found: after the P1 tool budget is used, qwen2.5:3b sometimes replies `search[...]` with no `Action:` prefix.
  `fallback_answer` rejected only `Action:` lines, so the tool call was recorded as the answer (status ok, F1 0).
  In the clean pilot data 2 of 50 P1 records are like this (`search[Rivermaya formation vs Lit formation]`,
  `search[George Bernard Shaw theater activity vs Katherine Kurtz]`); the quarantined data had a third.
- Choice: `fallback_answer` also returns None for a bare `search[`/`read[` call, so the run becomes invalid_output.
  Real outputs are test fixtures (tests/test_agents.py). Scoring is unchanged; prompts are unchanged (prompt_version v1).
- Effect: the parser is stricter, not looser. The same code path is used for P2/P3 sub-questions, so a bare tool call there
  now reaches the composer as "None" instead of as a fake finding.
- Pilot data collected before this fix (data/trajectories_pilot.jsonl, sha 73e0d9ca...) used the old parser: its P1
  invalid_output rate (0.0) understates the true rate (>= 2/50). Re-collecting the pilot is required before it is used
  for M8 sign-off or to seed the main run (decision pending with the student).
## D-030 (M7) Collection keeps Windows awake
- Choice: collect.py calls SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) while collecting and resets it
  after (also on error). It does not change the user's power plan; the display can still turn off.
- Reason: D-028 (Modern Standby froze or throttled runs). The main run is ~10 h.
- **D-029 amendment (2026-11-29): the first fix was incomplete.** The pilot re-collected with it (trajectories sha
  46bc8d2b..., archived in data/archive_pilot_v2_partialD029/) still had 3 P1 answers of the form `search[...]`. Capturing
  the raw trace showed the model writes `Final Answer: search[...]`, which went through parse_step's "final" branch, not
  fallback_answer. Fix: parse_step treats a Final Answer that is a bare tool call, or only an echoed template placeholder
  such as `<answer>` (seen once the model got a retry), as a malformed step: the ReAct loop re-prompts with the format
  reminder within its budget, and the forced last step yields invalid_output. Verified live on the 3 affected tasks
  (2 -> invalid_output, 1 -> correct answer 'Hampton'). Tests use the real traces. Pilot re-collected again (v3).
## D-031 (M4/M5) Bare action lines are actions; failed sub-questions are not passed on as "None"; prompt_version v2
- Found by comparing pilot v3 (sha eec939f2..., archived in data/archive_pilot_v3_D029/) with v2: 17 of 50 P2 answers changed
  (v1 -> v2, same code: 4), and 4 P2 + 2 P3 answers were the literal string "None". A captured P2 trace showed two causes:
  (1) the model often writes `search[...]` without "Action:"; the parser rejected it, so sub-questions burned their 2-step
  budget without retrieving; (2) a sub-question with no answer was written into the composer's findings as Python's "None",
  which the composer copied ("Final Answer: None").
- Choice: `Action:` is optional for a line that is exactly `search[...]`/`read[...]` (an action, never an answer);
  a failed sub-question appears in the findings as "no answer found". `Final Answer: search[...]` stays invalid (D-029).
  Scoring unchanged. Agent behaviour changed, so CFG.prompt_version is bumped to v2: v1 trajectories cannot be mixed in.
- Verified live on all 6 "None" cases before re-collection: all returned real answers using 3-5 tool calls.
- Alternatives: keep rejecting bare actions (measures format compliance rather than the workflow); drop failed
  sub-questions from the findings (hides that the step failed).
## D-032 (M8/M12) Staged main collection; first analysis at 300 tasks (reduced scope)  [needs supervisor confirmation]
- Context: measured cost is ~77 s per task for P1+P2+P3 (pilot v4), so 1,200 tasks take ~26 h. The student chose to
  collect and analyse 300 tasks first (2026-11-29).
- Choice: the 1,200-task stratified sample and its seeded stream order are UNCHANGED. `collect.py main --limit N`
  collects the first N tasks of that stream; the metadata always records the full stream (1,200), so a later, larger
  --limit resumes the same file without re-running anything. `--main-limit N` on validate/train/run_experiments analyses
  exactly the first N stream tasks, all of which must be complete; records beyond N are checked but ignored.
  Outputs are labelled "REDUCED SCOPE: first N of 1200 stream tasks" (REPORT.md, bundle provenance, demo banner) and go
  to per-scope paths (results/real_main_n<N>/, models/real_main_n<N>_bundle.pkl). Without --main-limit the 900-task
  floor (proposal minimum viable) is still enforced.
- Why a stream prefix, not a new 300-task sample: the stream was shuffled once with a fixed seed, so any prefix is a
  random subset of the stratified sample; it keeps the chronological split and rolling history meaningful, and lets
  the run grow later without waste.
- Statistical consequence: 300 tasks -> 180/60/60 train/val/test. Paired bootstrap CIs and McNemar on 60 test tasks are
  low-powered; a non-significant result is not evidence of no effect.
- Stopping plan (fixed 2026-11-29, before any main result is seen; revised the same day by the student to four
  increments): collect in 4 x 300 (N = 300, 600, 900, 1,200). The PRIMARY result is the N = 1,200 analysis.
  N = 300/600/900 are interim checks (pipeline health, progress), not headline findings. If collection must stop early,
  the last completed stage becomes the result and the reason is compute time, never the numbers. Every analysed stage is
  reported. N = 900 and 1,200 meet the proposal minimum and are no longer "reduced scope" in substance (the label still
  states the stage).
- Alternatives: full 1,200 (26 h); 900 minimum (19 h); a separately drawn 300 sample (cannot be extended cleanly).
## D-033 (M7/M12) Reproducibility review before the main study  [2026-11-29]
Review of reporting, resume safety, provenance, statistics and local-only enforcement. Design, model, dataset, seed,
prompts, workflows and router objective unchanged. Changes:
- Reporting: REPORT.md, summary.md, config.json and bundle provenance carry a record-status table (records, ok,
  invalid_output, timeout, error; overall and per workflow); E1 adds counts (n_ok, n_invalid_output, ...). The pilot's
  150 records are reported as 148 ok + 2 invalid_output, never as 150 successes. config.json's ambiguous `n_pilot_tasks`
  is now `n_pilot_tasks_as_history`.
- Resume safety (gap found): agent limits (p1_max_tool_steps, p2_max_subquestions, search_k) and the endpoint were not
  checked on resume; changing them would have silently mixed agent behaviours. They are now `agent_config` in the
  metadata and must match. The two existing metadata files (pilot v4, main) were backfilled with an explicit
  `agent_config_backfill` note: both were created after the last config.py edit (prompt v2), and the limits were never
  changed. Trajectory files were not modified (pilot SHA-256 902f9f79... unchanged).
- Sessions: each collect.py run logs Ollama version, model digest (from /api/tags), Python, OS, start/end, new-record
  status counts and outcome. A different model digest for the same tag is refused; an Ollama version change is flagged.
  The pilot and the in-progress main collection predate this; for them a labelled "observation" entry records the digest
  and version read from the local API on 2026-11-29 (main: while it was running). Reports state "no session log" for
  them rather than inventing session records.
- Statistics (audit): tuning uses training (fit) and validation (W, lambda/mu) only; Norm is fitted on training; all
  policies are evaluated on identical test tasks; bootstrap resamples tasks; non-ok records are failures (F1 0). Added
  E3_paired_{full,deployed}.csv: router minus EVERY policy with paired 95% CIs for utility, F1 and success, plus McNemar.
  Kept (documented): the "strongest baseline" is the best non-router policy by test utility, which is conservative.
- Local only: OllamaClient and ensure_ollama refuse non-local endpoints (http to localhost/127.0.0.1/::1 only) and
  Ollama cloud model tags; tests scan the code for cloud SDK imports and MockLLM on the real path.
- Operational: work on the laptop during collection competes with Ollama for CPU and inflates latency. Development
  checks during main stage 1 were run at Idle priority (see docs/limitations.md).
## D-034 (M8) Main stage 1: tasks collected during development work are re-collected  [rule fixed before results]
- Problem: during main stage 1 (collection started 2026-11-29 13:23 IST), the reproducibility review (D-033) ran tests,
  report generation and router training on the same laptop. Early main latencies were ~20% above the pilot (P1 median
  8.8 s vs 7.2 s; one P1 29 s). Latency is a utility term, so these records are not comparable with the rest.
- Rule (fixed at about 13:55 IST, before the stage finished and without looking at answers or F1): a main TASK is
  quarantined if ANY of its three records has an execution interval [timestamp - latency_s, timestamp] that overlaps
  the development window 2026-11-29T07:53:00Z .. 08:19:00Z (13:23-13:49 IST; the last check ended 13:48 IST).
  Whole tasks are quarantined so that P1/P2/P3 of a task are measured under the same conditions.
- Procedure after stage 1 ends: copy the main file to a backup; move the quarantined tasks' records to
  data/trajectories_main.quarantined_devload.jsonl; re-run `real_main.py --limit 300`, which re-collects only the
  missing records (resume) with session logging, then validates, trains and reports. Report how many tasks were
  re-collected and compare answers with the quarantined copies.
- Approved by the student (2026-11-29).
- Extension (same rule, applied after the stage ended, without looking at answers or F1): the laptop hibernated on
  critical battery during the run; Windows event log shows sleep 2026-11-29T14:22:16Z .. 14:36:53Z (19:52-20:07 IST).
  This window was added to the overlap rule as a second exclusion window (cf. D-028 standby rule).
- Outcome (2026-11-29, 21:15-21:50 IST): 16 tasks quarantined (14 dev-load, 2 hibernate) = 48 records, moved to
  data/trajectories_main.quarantined_devload.jsonl (list with reasons: data/trajectories_main.quarantine_D034.json;
  full pre-quarantine backup: data/archive_main_stage1_preD034/, sha b63a40d9...). Re-collected in one logged session
  (48 new records, model digest 357c53fb). Re-collected vs quarantined: 43/48 answers identical; old status 46 ok +
  2 timeout (both hibernate), new 48 ok; mean F1 0.483 -> 0.508. Validation passed: 300/300 tasks complete, 900
  records (882 ok, 18 P1 invalid_output, 0 timeout, 0 error). New main file sha 52ef322c....
- Residual: median latency for stage 1 is still above the pilot (P1 8.6 vs 7.2 s, P2 37.1 vs 33.2, P3 42.2 vs 37.3),
  uniformly across workflows; not attributable to a known event (different task sample, thermal state). Reported as a
  limitation; the router compares workflows within the same run, so a uniform shift does not favour any workflow.

## D-035 (M8) Final reporting, leakage audit and resume hardening after stage 1  [no change to design or results]
- Reports: REPORT.md and summary.md now open with a generated scope banner (pilot: exploratory; real_main below the
  full stream: "reduced-scope, exploratory interim run", with the stage size and whether it reaches the 900 minimum)
  and generated status statements (records / ok / invalid_output / timeout / error, invalid rate per workflow, which
  workflow is highest, "no timeouts and no runtime errors" only when both are 0). summary.md adds "Main comparisons":
  router minus always-P1/P2/P3, both replays, paired 95% bootstrap CIs over test tasks and exact McNemar, with a reading
  note and no significance verdict (six uncorrected comparisons).
- Leakage audit (code read + new tests): router fit on train; lambda/mu and W chosen on validation; Norm and rule-based
  and best-global baselines fitted on train; every policy replayed on the identical test task list; test outcomes
  enter only as rolling history for LATER test steps, as in deployment. The test-selected "strongest baseline" is
  conservative (documented, D-033). E2/E4/E5 use test for reporting only, never for selection. No leak found.
- Failure consistency: outcomes_from_records now forces success/F1/EM to 0 for any non-ok record (the runner already
  writes F1 0 and no answer; verified on all 20 real non-ok records). No result changes.
- Resume hardening: a trajectory file whose last line was cut off by a crash or power loss, or that lacks a final
  newline, now stops collection with an IntegrityError and instructions instead of a traceback or appending onto the
  damaged line. Both real files pass.
- Regenerated results/real_main_n300 and results/real_pilot from the unchanged trajectories (analysis only, no model
  calls). Previous outputs archived in results/archive/*_pre_D035. All E2-E5 CSVs byte-identical; E1 differs only at
  1e-16 (float summation order). Bundles unchanged.
- Added docs/final-demo-viva.md and tests/test_reporting_resume.py (12 tests).
