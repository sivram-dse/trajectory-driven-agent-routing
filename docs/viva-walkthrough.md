# Viva walkthrough (read in this order; each file is short)
Demo-day script and what the 300-task result does and does not show: `docs/final-demo-viva.md`.
1. `schema.py` - one record per (task, workflow); D-001, D-006.
2. `data.py` - Task (router-visible) vs EvalLabels (evaluation only): the leakage boundary. D-013.
3. `scoring.py`, `tools.py` - official EM/F1; BM25 over 10 paragraphs.
4. `agents.py`, `runner.py` - P1/P2/P3; idempotent JSONL runner (record_id skip), failures logged as records. D-011, D-012.
5. `features.py`, `splits.py` - REVIEW: question-only features; HistoryStore holds only earlier tasks; test_history_never_sees_future.
6. `router.py`, `outcomes.py` - Q-hat, C-hat, L-hat, U = Q - lam*C - mu*L; tuning on validation only. D-007, D-010.
7. `policies.py`, `replay.py` - baselines, full vs deployed replay. D-008, D-014.
8. `experiments.py`, `stats.py` - E1-E5, paired bootstrap, McNemar. D-015.
Be ready to explain: why full-information replay is optimistic (D-008); why quality is a success indicator (D-007); what the synthetic tests do and do not show.
