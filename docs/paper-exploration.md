# Paper exploration: trajectory-aware escalation

**Working title:** From Path Selection to Evidence-Triggered Escalation in Agentic QA

## Why this is the next step

The main study compared three complete paths on the same 1,200 HotpotQA questions: P1 (ReAct), P2 (planner-executor), and P3 (planner-executor with verification). The held-out results show a meaningful quality-cost tension: always-P1 averaged 618 tokens and 10.1 seconds with 0.411 F1; always-P3 averaged 2,732 tokens and 45.6 seconds with 0.510 F1. The existing router did not establish a clear utility gain over the strongest simple baseline. That is a useful result: choosing a path from question features and prior aggregate history may miss evidence revealed while a task is actually being solved.

The extension keeps the same task, model, tools, and P1/P2/P3 paths. It changes the decision point: start with P1, inspect a small set of observable execution signals, and escalate to P2 or P3 only when those signals predict that the cheaper attempt is at risk. It tests whether a controller can retain much of P2/P3's answer quality while avoiding their cost on tasks P1 can already handle.

## Research question

Can a trajectory-aware controller that escalates from P1 to P2/P3 using intermediate execution evidence improve the quality-cost frontier over (a) the current pre-execution router, (b) always-P1/P2/P3, and (c) simple escalation rules, on multi-hop HotpotQA?

The novelty claim should be framed narrowly and verified against related work: **a reproducible, cost-calibrated escalation policy for fixed, heterogeneous agent paths, evaluated on paired multi-hop QA runs with complete-path counterfactuals and a leakage-safe prospective test.** Do not claim to invent agent routing or cascades. Recent work already explores dynamic workflow scheduling and progress-guided routing, including [LLM-as-Scheduler (ACL 2026)](https://aclanthology.org/2026.acl-long.581/) and [ProgRouter (2026 preprint)](https://arxiv.org/abs/2608.25992). The defensible contribution is the controlled study of trajectory signals and escalation economics in this existing P1/P2/P3 setting, if results support it.

## Proposed method

1. **Keep the current router as the control condition.** It chooses a complete path before execution using the existing question/history features.
2. **Add P1-first execution.** Record a compact event trace while P1 runs: tool-call count, distinct evidence paragraphs retrieved, whether evidence supports both sides of a bridge, repeated retrievals, answer-format validity, and whether the run ends with unresolved/failed tool steps. These are observable events, not private chain-of-thought.
3. **Escalate only at defined checkpoints.** A low-cost policy first decides whether to stop with P1 or call P2. A second checkpoint can choose P3 when P2's answer/evidence check indicates unresolved support or conflict. The controller must not use gold answers, test labels, or post-hoc F1.
4. **Calibrate against a declared utility and budget.** Select thresholds on training/validation only. Report answer quality, success, invalid output, tokens, latency, escalation rates, and the complete quality-cost Pareto frontier. Include a fixed budget cap and report when the controller abstains or hits it.
5. **Make all policies comparable.** On the new held-out questions, evaluate baseline paths and the escalation controller on paired task IDs in separate execution arms. The baseline arm collects full-path outcomes; the controller arm runs only the paths it selects. Attribute each policy only its own actual calls and costs; do not credit it with unexecuted outcomes or oracle knowledge. The already completed study is motivation and historical context, not a substitute for measurements on the new holdout.

## Hypotheses to test

- **H1:** Runtime signals from P1 predict which P1 answers fail better than question-only features alone.
- **H2:** Selective escalation improves answer quality over always-P1 while using fewer tokens and less latency than always-P2/P3.
- **H3:** Evidence coverage/conflict signals add value beyond cheap signals such as answer validity and tool-call count.
- **H4:** Any gain persists on a strictly held-out prospective set and is not explained by leakage, repeated tuning, or a single threshold choice.

These are hypotheses, not expected findings. Report null or negative results.

## Experiment sequence and guardrails

### Stage A: feasibility audit

Inspect the runner and saved artifacts to establish which intermediate events can be captured without changing agent behavior. Existing main-study logs contain per-run outcomes, cost, status, answer, and verifier verdict; they do not provide a complete step-by-step evidence trace suitable for training this policy. Therefore the new runtime signals must be instrumented and collected prospectively. Do not infer them from final F1 or fabricate them from existing summaries.

### Stage B: instrumented development collection

Add opt-in event logging and run a small development sample on the same HotpotQA source and model configuration. Confirm event definitions and parser behavior, then freeze features, escalation checkpoints, thresholds procedure, and evaluation protocol. Keep this separate from the completed 1,200-task result files.

### Stage C: prospective evaluation

Use a new, task-disjoint held-out HotpotQA sample. Run policies prospectively with identical model, prompts, tools, timeout, and sampling settings. Preserve existing P1/P2/P3 benchmark definitions. Use paired bootstrap intervals by task and report all failures as failures under the predeclared scoring rule. The 30 MuSiQue dev questions used in the separate feasibility pilot are exploratory and must never be treated as held-out evaluation data. Any later external validation must use a task-disjoint sample that was not used for feature, threshold, or prompt choices.

### Required baselines and ablations

- Current pre-execution learned router.
- Always-P1, always-P2, always-P3, plus a fixed simple rule.
- P1-first with validity-only trigger; P1-first with all runtime signals; and signal ablations.
- Oracle best-path result as an explicitly unattainable upper bound, never as a deployable policy.
- Matched-cost comparisons and quality-cost curves, not a single hand-picked operating point.

## Scope boundary

This remains an extension of trajectory-driven path selection for multi-hop QA. Do not introduce new agent architectures, model families, domains, or a general-purpose autonomous planner in this phase. Keep the original study immutable; new code, configs, logs, and results belong to the exploration branch and use new output directories. The first deliverable is a reproducible prospective experiment, not a claim of publication-ready novelty by itself.

## Risks and decision gates

- If the runner cannot expose reliable evidence events without changing P1 behavior, narrow the first version to robust signals already emitted by the workflow (validity, tool outcomes, and completion state), and label evidence coverage as future work.
- If thresholds improve only on retrospective replay, do not claim prospective benefit.
- If escalation cost erases the quality gain, report the Pareto trade-off and stop before expanding to another dataset.
- Before submission, perform a broader related-work review and preregister the final hypotheses, exclusions, metrics, and analysis choices.

## Current conclusion from the completed study

P3 has the highest mean F1 and success in the full-information test table, while P1 has much lower mean cost. The deployed router's utility advantage over the simple rule-based baseline is small and statistically uncertain (paired difference +0.009, 95% CI approximately [-0.010, +0.031]); the study does not establish that the learned router is superior. This motivates testing runtime evidence as a new information source, but does not establish that escalation will work.

The initial MuSiQue feasibility pilot (30 answerable dev questions, 10 per hop count) completed all 90 workflow executions, but mean answer F1 was low for every path (P1 0.095, P2 0.126, P3 0.171). It supports technical feasibility only and is not evidence that the router or any workflow generalizes. See [`musique-pilot.md`](musique-pilot.md); keep these inspected questions out of later evaluation.
