# Main run: staged collection, resume and reporting

The main study uses ONE fixed configuration from start to finish: local Ollama at `http://localhost:11434`, model
`qwen2.5:3b-instruct-q4_K_M` (one model digest), prompt version `v2`, seed 42, temperature 0, timeout 120 s, agent limits
P1 4 tool steps / P2 3 sub-questions / search k 3, and the dataset with SHA-256 `2b92b29c...`. Do not update Ollama,
re-pull the model, or change `src/router/config.py` or `src/router/agents.py` between increments. The tools refuse to
mix records made under a different configuration or model digest; they cannot detect every environment change, so
this rule is also yours to keep.

## Plan (D-032)
Four increments of 300 tasks over the fixed, pre-shuffled 1,200-task stream:

| Stage | Command (one line) | Tasks analysed | Status |
|---|---|---|---|
| 1 | `python scripts/real_main.py --data data\hotpot_train_v1.1.json --limit 300` | stream 1-300 | interim, reduced scope |
| 2 | same with `--limit 600` | 1-600 | interim, reduced scope |
| 3 | same with `--limit 900` | 1-900 | interim (meets the proposal minimum) |
| 4 | same with `--limit 1200` | 1-1,200 | **primary result** |

About 6.5 h per increment on this laptop (~77 s per task). Keep the laptop plugged in; collection keeps Windows awake.
Avoid heavy work on the laptop while collecting: CPU contention inflates the latency that the router learns from.

## What counts as a complete stage
A stage N is complete only when every one of the first N stream tasks has all three records (P1, P2, P3) in
`data\trajectories_main.jsonl`, with metadata matching the configuration above. A record may have status `ok`,
`invalid_output`, `timeout` or `error`: all are complete records. Non-`ok` records are failures (F1 0, success 0) and
are reported as such; they are never converted into answers or dropped. Validation, training and the experiments refuse
a stage that is not complete, and without `--main-limit` they require at least 900 complete tasks.

## Resume after an interruption
Re-run exactly the same command. Collection skips every (task, workflow) record that already exists and continues.
Never edit or delete `data\trajectories_main.jsonl` or `data\trajectories_main.meta.json` to get past an error.

Resume is refused, with a message, when any of these differ from the metadata: dataset SHA-256, model tag, prompt
version, seed, temperature, timeout, agent limits, endpoint, or the installed model digest (same tag, different weights).
An Ollama version change is allowed but recorded and flagged in the report.

## Validation and report commands (stage N)
```
python scripts/validate_collection.py --data data\hotpot_train_v1.1.json --pilot data\trajectories_pilot.jsonl --main data\trajectories_main.jsonl --main-limit N
python scripts/train_router.py --source real_main --data data\hotpot_train_v1.1.json --pilot data\trajectories_pilot.jsonl --main data\trajectories_main.jsonl --main-limit N --out models\real_main_nN_bundle.pkl
python scripts/run_experiments.py --evidence real-main --data data\hotpot_train_v1.1.json --pilot data\trajectories_pilot.jsonl --main data\trajectories_main.jsonl --main-limit N --out results\real_main_nN
```
`real_main.py` runs all of these after collection. Outputs: `results\real_main_nN\` (REPORT.md, summary.md, E1-E5 CSVs,
E3_paired_*.csv with effect sizes and 95% CIs, config.json) and `models\real_main_nN_bundle.pkl`.

## Reading the outputs
- `REPORT.md`: what was run, record-status table (ok / invalid_output / timeout / error, overall and per workflow),
  provenance (dataset and trajectory SHA-256, model digest, Ollama version, sessions, first/last record time, agent
  config, retries = 0, analysis environment).
- `summary.md` and `E3_paired_*.csv`: router minus each policy on the same test tasks, with paired 95% bootstrap CIs
  that resample tasks, and exact McNemar on success. The "strongest baseline" is chosen by test utility, which is
  conservative for the router. Oracle is an upper bound.
- Stages below 1,200 are interim. Report the 1,200-task analysis as the result; if collection stops early for lack of
  time, the last complete stage is the result and the reason is stated.
