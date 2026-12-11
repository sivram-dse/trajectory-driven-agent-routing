# Experiment methodology
**Data.** HotpotQA train, distractor setting. 1,200 stratified (type x difficulty) tasks, separate 50-task pilot, seed 42 fixes
sample and stream order. Fallback: >= 900 complete tasks.
**Collection.** Every task runs P1, P2 and P3 with the same model, temperature 0, seed, paragraphs, BM25 tools, 120 s timeout.
Logged per run: tool/LLM calls, tokens, latency, status, answer, verifier verdict.
**Splits.** Chronological, task-grouped 60/20/20 (720/240/240). The pilot seeds the history; it is not in any split.
**Features.** Task-only: length, entity count, noun-phrase count, wh-type, comparison cue, clause/conjunction count.
History (window W in {10,20,50}, chosen on validation): per workflow success, mean F1, trend, failure rate, tokens, latency, P3 rejection rate.
History at task t contains only tasks before t.
**Router.** Q-hat: logistic regression per workflow; cost and latency: ridge on log1p(tokens), log1p(latency); min-max fitted on training.
Alternative: depth-4 decision tree (`tree-router`). U = Q - lambda*C - mu*L; lambda, mu in {0,0.1,0.25,0.5,1.0} tuned on validation
under the fixed reference utility, frozen before test.
**Baselines.** random, always P1/P2/P3, rule-based, cheapest, best-global-history, rolling-history-only, task-feature-only, oracle.
**E1** per-workflow EM, F1, success, completion, invalid-output, timeout, error, verifier-rejection, tokens, latency by type and difficulty.
**E2** 25/50/75/100% of training. **E3** baselines with paired bootstrap CIs (10,000) and McNemar; full and deployed replay reported separately.
**E4** task-only vs task+history; lambda/mu sensitivity; Pareto frontier. **E5** from mid-test, P2 fails with probability 0.5 and gains +30 s
(replayed, no new LLM calls); shift away from P2 and recovery time, in both full and deployed modes.
**Outputs** (`config.json`, `summary.md`, CSVs, PNGs) carry the evidence label and the config (seed, model, prompt version, sizes).
**Not allowed:** test data for any selection, significance claims without the analysis, synthetic values reported as findings.
