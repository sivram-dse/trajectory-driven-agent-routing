# MuSiQue feasibility pilot

## Purpose and scope

This pilot checks whether the existing P1/P2/P3 agent paths can run on a second multi-hop QA dataset. It is separate exploratory evidence and does not modify or extend the completed HotpotQA results. MuSiQue was selected because its answerable split contains questions requiring two, three, or four connected hops. The official dataset is distributed under CC BY 4.0; the pilot used a version-pinned Hugging Face mirror of the official dev JSONL and recorded its SHA-256 in the local manifest.

The sample contains 30 answerable dev questions: 10 at each hop count, selected with seed `20261211`. Each question ran through P1, P2, and P3, producing 90 records. The model, prompt version, timeout, and search settings match the main project; the planner subquestion cap was set to four to represent MuSiQue's four-hop stratum. Answers were scored by maximum normalized EM/F1 over the MuSiQue answer and aliases, consistent with the [official evaluator](https://github.com/StonyBrookNLP/musique/blob/main/metrics/answer.py).

## Descriptive outcome

| Workflow | Questions | EM | F1 | Mean tokens | Mean latency | Invalid outputs |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 30 | 0.067 | 0.095 | 1,035 | 13.9 s | 6 |
| P2 | 30 | 0.100 | 0.126 | 2,991 | 48.0 s | 0 |
| P3 | 30 | 0.133 | 0.171 | 3,862 | 58.1 s | 0 |

By hop count, P1/P2/P3 F1 was respectively 0.150/0.129/0.233 on 2-hop, 0.036/0.029/0.125 on 3-hop, and 0.100/0.222/0.155 on 4-hop questions. Each cell has only ten questions. These numbers are descriptive, have no confidence intervals, and do not establish that a workflow is better. In particular, performance is low across all three paths, so this pilot is not evidence for a successful transfer of the HotpotQA findings.

## What the pilot tells us

- **The second dataset is technically usable.** The existing tools can search its 20-paragraph contexts, all three workflows completed all 30 questions, and records were saved with dataset/model provenance.
- **There is a quality-cost tradeoff, but the quality is currently too low for a strong cross-dataset claim.** P3 had the highest descriptive mean F1 and cost about 3.7 times P1's tokens; absolute mean F1 was 0.171. Diagnose retrieval and answer composition before investing in a larger MuSiQue run.
- **The pattern is not monotonic in hop count or workflow.** P2 had the highest descriptive F1 on the ten 4-hop examples, while P3 led the 2- and 3-hop cells. With n=10 per cell, this is a signal for follow-up, not a conclusion or evidence of a P2 preference.
- **P1 invalid-output rate was 20% (6/30), versus zero for P2/P3.** Invalid responses remain failures; they were not retried or dropped.

## Next research gate

Do not train a router or claim external validity from these 30 cases. First inspect evidence retrieval and representative errors; the stored trajectory records contain final answers and tool counts, not step-level evidence traces. Then decide whether to run a larger, task-disjoint development sample or improve observability. Keep the 30 inspected dev questions out of any later held-out evaluation. For the paper, report cross-dataset transfer only if a preregistered, adequately sized evaluation confirms it; otherwise present this as a feasibility pilot and focus the main claims on HotpotQA.

## Reproduction

The script is `scripts/musique_pilot.py`. Local dataset, manifest, JSONL records, and report are ignored by Git and live at:

- `data/musique_ans_v1.0_dev.jsonl`
- `results/musique_pilot_n30/`

Run with the same virtual environment and local Ollama model:

```powershell
.\.venv\Scripts\python.exe scripts\musique_pilot.py --data data\musique_ans_v1.0_dev.jsonl --per-hop 10 --seed 20261211
```

The collector is resumable by `(task, workflow)` and refuses to resume when the dataset or sampling/model/prompt identity differs. The generated report and full records remain local because project policy excludes datasets and run artifacts from source control.

## Staged external evaluation

The follow-up evaluation is planned as three non-overlapping batches of 150 answerable questions, with 50 questions at each hop count per batch. The 30 pilot questions are excluded. The first batch freezes all 450 selected IDs in `results/musique_eval_n450/master_manifest.json`; later batches must match that manifest. Keep the configuration fixed across batches and do not use interim scores to tune the workflows or routing policy.

Run each stage in order:

```powershell
.\.venv\Scripts\python.exe scripts\musique_pilot.py --batch 1 --batch-size-per-hop 50 --seed 20261211
.\.venv\Scripts\python.exe scripts\musique_pilot.py --batch 2 --batch-size-per-hop 50 --seed 20261211
.\.venv\Scripts\python.exe scripts\musique_pilot.py --batch 3 --batch-size-per-hop 50 --seed 20261211
```

Each stage writes to its own directory under `results/`. A stage must complete all 450 workflow records before the next stage starts. These are MuSiQue dev results, so present them as exploratory external validation rather than a blind test-set result.
