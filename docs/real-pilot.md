# Real pilot procedure

Prerequisites: HotpotQA `hotpot_train_v1.1.json` (distractor setting), Ollama with the model, spaCy `en_core_web_sm`.

```
python scripts/check_data.py data/hotpot_train_v1.1.json        # schema, 10 paragraphs/question, hash -> data/dataset_manifest.json
python scripts/real_pilot.py --data data/hotpot_train_v1.1.json  # runs every step below and stops at the first failure
```
Manual steps (what `real_pilot.py` runs):
1. `python scripts/health_check.py --mode real-pilot --data D` (does NOT need trajectory files; collection creates them)
2. `python scripts/smoke_llm.py`
3. `python scripts/collect.py pilot data/hotpot_train_v1.1.json` (resumable; re-run after any interruption; writes `data/trajectories_pilot.meta.json` with model, prompt version, seed, dataset hash)
4. `python scripts/validate_collection.py --data D --pilot data/trajectories_pilot.jsonl` (all 50 tasks must have P1, P2, P3, and the metadata must match the dataset hash, model, prompt version, seed, temperature, timeout, task and record counts, and mode)
5. Retrieval check (not run by `real_pilot.py`): `python scripts/check_retrieval.py D 100` (gold-paragraph recall@4; evaluation only)
6. `python scripts/train_router.py --source real_pilot --data D --pilot data/trajectories_pilot.jsonl`
7. `python scripts/run_experiments.py --evidence real-pilot --data D --pilot data/trajectories_pilot.jsonl`

Main experiment: `collect.py main`, `validate_collection.py --main`, `train_router.py --source real_main`,
`run_experiments.py --evidence real-main --main data/trajectories_main.jsonl --pilot ...`. Requires >= 900 complete tasks
(proposal minimum viable); the pilot stays disjoint and only seeds the cold-start history.

Failure behaviour: missing dataset, Ollama, model, spaCy, incomplete trajectories, synthetic/mock/other-model records,
wrong seed or prompt version all stop the run with an explicit message. A pilot-only run is labelled exploratory and
supports no significance claim (30/10/10 split).

## Provenance and resume safety
`collect.py` writes `<log>.meta.json`. Resuming with a different dataset file or config is refused; trajectory files with
missing, corrupt or mismatched metadata are rejected by `validate_collection.py`, `train_router.py` and `run_experiments.py`.
The real_pilot bundle records dataset and trajectory SHA-256, model, prompt version, seed, temperature, timeout, task counts,
split sizes, feature type, config hash and timestamp; the CLI and browser banner display them. `real_pilot.py` writes
`results/real_pilot/REPORT.md` (labelled exploratory) and exits non-zero with a "What to do" line on any failure.
Setup on Windows: `docs/windows-setup.md`. Health modes: demo, real-pilot, real-main, real-experiment.

## Result of the real pilot (2026-11-29, final run v4, prompt v2)
COLLECTION OK: 50 tasks, 150 records (P1 48 ok + 2 invalid_output; P2 50 ok; P3 50 ok), trajectories SHA-256 902f9f79...,
model digest 357c53fb..., Ollama 0.40.19. Earlier runs (v1-v3) are archived under data/archive_pilot_*; they were superseded
by parser fixes (D-029, D-031) and are not used. Report: results/real_pilot/REPORT.md (exploratory). Re-validate any time:
`python scripts/validate_collection.py --data data\hotpot_train_v1.1.json --pilot data\trajectories_pilot.jsonl`.
The pilot seeds the main study's cold-start history, so it must keep matching the configuration (it does: prompt v2).
