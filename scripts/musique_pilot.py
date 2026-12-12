"""Small, resumable MuSiQue-Ans dev pilot across P1/P2/P3.

Example:
  python scripts/musique_pilot.py --data data/musique_ans_v1.0_dev.jsonl --per-hop 10

This is exploratory external-dataset evidence, separate from the HotpotQA study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "src")

from router.config import CFG
from router.data import EvalLabels, Paragraph, Task
from router.llm import OllamaClient, ollama_environment
from router.runner import WORKFLOWS, existing_ids, run_one
from router.schema import Status, TrajectoryRecord, Workflow
from router.scoring import normalize_answer
from router.serve import ensure_ollama


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def musique_score(prediction: str | None, gold: str) -> tuple[int, float]:
    """MuSiQue's official SQuAD-style answer EM/F1, without Hotpot's yes/no special case."""
    pred = normalize_answer(prediction or "").split()
    target = normalize_answer(gold).split()
    em = int(pred == target)
    if not pred or not target:
        return em, float(em)
    from collections import Counter
    common = sum((Counter(pred) & Counter(target)).values())
    if common == 0:
        return em, 0.0
    precision, recall = common / len(pred), common / len(target)
    return em, 2 * precision * recall / (precision + recall)


def load_sample(path: Path, per_hop: int, seed: int, exclude_ids=(), batch: int | None = None):
    excluded = {item.removeprefix("musique:") for item in exclude_ids}
    strata: dict[int, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            if row.get("answerable", True) is not True:
                continue
            if row["id"] in excluded:
                continue
            hop = len(row.get("question_decomposition", []))
            if hop not in (2, 3, 4):
                continue
            if not row.get("paragraphs") or not row.get("answer"):
                raise ValueError(f"line {line_no}: missing paragraphs or answer")
            strata[hop].append(row)
    missing = [h for h in (2, 3, 4) if len(strata[h]) < per_hop]
    if missing:
        raise ValueError(f"not enough answerable examples for hop strata {missing}")

    selected = []
    for hop in (2, 3, 4):
        rows = sorted(strata[hop], key=lambda r: r["id"])
        chosen = random.Random(seed + hop).sample(rows, per_hop)
        if batch is not None:
            if per_hop % 3:
                raise ValueError("staged evaluation requires --batch-size-per-hop divisible into three equal stages")
            stage_size = per_hop // 3
            chosen = chosen[(batch - 1) * stage_size:batch * stage_size]
        selected.extend(chosen)
    # Interleave hop counts deterministically so a time interruption does not leave one
    # whole complexity stratum unobserved.
    selected.sort(key=lambda r: (len(r["question_decomposition"]), r["id"]))
    random.Random(seed + 99).shuffle(selected)

    tasks = []
    hop_by_id = {}
    aliases_by_id = {}
    for pos, row in enumerate(selected):
        tid = "musique:" + row["id"]
        paras = tuple(Paragraph(p["title"], (p["paragraph_text"],)) for p in row["paragraphs"])
        task = Task(tid, row["question"], paras)
        hop = len(row["question_decomposition"])
        # Evidence annotations are kept out of the Task passed to tools and agents.
        labels = EvalLabels(tid, row["answer"], (), "bridge", f"{hop}-hop")
        tasks.append((task, labels, pos))
        hop_by_id[tid] = hop
        aliases_by_id[tid] = list(dict.fromkeys([row["answer"], *(row.get("answer_aliases") or [])]))
    return tasks, hop_by_id, aliases_by_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/musique_ans_v1.0_dev.jsonl"))
    ap.add_argument("--per-hop", type=int, default=10, help="sample count for each of 2-, 3-, and 4-hop strata")
    ap.add_argument("--batch", type=int, choices=(1, 2, 3), help="run one frozen stage of the 450-question evaluation")
    ap.add_argument("--batch-size-per-hop", type=int, default=50,
                    help="questions per hop level in each evaluation batch (default 50)")
    ap.add_argument("--pilot-manifest", type=Path, default=Path("results/musique_pilot_n30/manifest.json"))
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.per_hop < 1:
        ap.error("--per-hop must be positive")
    if a.batch and a.batch_size_per_hop < 1:
        ap.error("--batch-size-per-hop must be positive")
    if a.out is None:
        a.out = (Path(f"results/musique_eval_batch{a.batch}_n{a.batch_size_per_hop * 3}")
                 if a.batch else Path("results/musique_pilot_n30"))
    a.out.mkdir(parents=True, exist_ok=True)
    jsonl = a.out / "trajectories.jsonl"
    manifest_path = a.out / "manifest.json"
    report_path = a.out / "REPORT.md"
    try:
        pilot_ids = []
        if a.batch:
            if not a.pilot_manifest.exists():
                raise ValueError(f"pilot manifest missing: {a.pilot_manifest}")
            pilot_ids = json.loads(a.pilot_manifest.read_text(encoding="utf-8")).get("sample_ids", [])
            if len(pilot_ids) != 30:
                raise ValueError("pilot manifest must contain the 30 completed pilot question IDs")
        effective_per_hop = a.batch_size_per_hop * 3 if a.batch else a.per_hop
        master_manifest_sha256 = None
        if a.batch:
            frozen_batches = {}
            for batch_id in (1, 2, 3):
                stage_tasks, _, _ = load_sample(a.data, effective_per_hop, a.seed, pilot_ids, batch_id)
                frozen_batches[str(batch_id)] = [task.task_id for task, _, _ in stage_tasks]
            flattened = [task_id for ids in frozen_batches.values() for task_id in ids]
            if len(flattened) != len(set(flattened)) or set(flattened) & set(pilot_ids):
                raise ValueError("staged sample overlaps across batches or with the pilot")
            if any(len(ids) != a.batch_size_per_hop * 3 for ids in frozen_batches.values()):
                raise ValueError("a staged sample does not have the planned number of questions")
            master_path = Path("results/musique_eval_n450/master_manifest.json")
            master_path.parent.mkdir(parents=True, exist_ok=True)
            master = {
                "study": "MuSiQue 450-question staged external evaluation",
                "dataset_sha256": sha256(a.data),
                "sample_seed": a.seed,
                "pilot_excluded_ids": pilot_ids,
                "questions_per_hop_per_batch": a.batch_size_per_hop,
                "planned_batches": 3,
                "batch_ids": frozen_batches,
            }
            if master_path.exists():
                prior_master = json.loads(master_path.read_text(encoding="utf-8"))
                for key, value in master.items():
                    if prior_master.get(key) != value:
                        raise ValueError(f"frozen master sample differs for {key}: {master_path}")
                master = prior_master
            else:
                master["frozen_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
            if master["batch_ids"].get(str(a.batch)) != frozen_batches[str(a.batch)]:
                raise ValueError(f"batch {a.batch} IDs differ from the frozen master sample")
            tasks, hops, aliases = load_sample(a.data, effective_per_hop, a.seed, pilot_ids, a.batch)
            master_manifest_sha256 = sha256(master_path)
        else:
            tasks, hops, aliases = load_sample(a.data, effective_per_hop, a.seed, pilot_ids)
    except Exception as e:
        sys.exit(f"MuSiQue data/sample error: {e}")

    # MuSiQue has questions requiring up to four sequential steps. Keep the original
    # model, prompts, tools and limits, but let planner paths represent all four hops.
    cfg = replace(CFG, p2_max_subquestions=4)
    try:
        ensure_ollama(cfg)
        env = ollama_environment(cfg.ollama_url, cfg.model)
    except Exception as e:
        sys.exit(f"Ollama/model unavailable: {e}")

    manifest = {
        "study": (f"MuSiQue external evaluation, batch {a.batch}/3; held out from pilot sample"
                  if a.batch else "exploratory external-dataset pilot; not part of the HotpotQA main study"),
        "dataset": "MuSiQue-Ans v1.0 dev; answerable questions only",
        "source": "https://huggingface.co/datasets/voidful/MuSiQue/tree/a7d9f9adf6191604fc67cde318ee1a86fcf7babc",
        "download_url": "https://huggingface.co/datasets/voidful/MuSiQue/resolve/a7d9f9adf6191604fc67cde318ee1a86fcf7babc/musique_ans_v1.0_dev.jsonl",
        "dataset_sha256": sha256(a.data),
        "sample_seed": a.seed,
        "sample_per_hop": a.batch_size_per_hop if a.batch else a.per_hop,
        "sample_pool_per_hop": effective_per_hop,
        "master_manifest_sha256": master_manifest_sha256,
        "batch": a.batch,
        "batch_count": 3 if a.batch else 1,
        "pilot_excluded_ids": pilot_ids,
        "sample_n": len(tasks),
        "hop_counts": dict(sorted(Counter(hops.values()).items())),
        "sample_ids": [t.task_id for t, _, _ in tasks],
        "model": cfg.model,
        "model_seed": cfg.seed,
        "model_digest": env.get("model_digest"),
        "ollama": env,
        "temperature": cfg.temperature,
        "prompt_version": cfg.prompt_version,
        "timeout_s": cfg.timeout_s,
        "p1_max_tool_steps": cfg.p1_max_tool_steps,
        "p2_max_subquestions": cfg.p2_max_subquestions,
        "search_k": cfg.search_k,
        "answer_scoring": "official MuSiQue SQuAD-style EM/F1, maximum over answer and aliases",
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("dataset_sha256", "sample_seed", "sample_per_hop", "sample_pool_per_hop", "batch",
                    "batch_count", "pilot_excluded_ids", "master_manifest_sha256", "sample_ids", "model", "model_seed",
                    "model_digest", "temperature", "timeout_s", "p1_max_tool_steps", "p2_max_subquestions",
                    "search_k", "prompt_version"):
            if prior.get(key) != manifest.get(key):
                sys.exit(f"Refusing resume: {key} differs from existing {manifest_path}; use a new --out directory.")
        manifest = prior
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    done = existing_ids(jsonl)
    llm = OllamaClient(cfg.model, cfg.ollama_url, cfg.timeout_s, cfg.seed, cfg.temperature)
    new = 0
    keep_awake = sys.platform == "win32"
    if keep_awake:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        print("keep-awake: on", flush=True)
    print(f"MuSiQue pilot: {len(tasks)} questions x 3 paths; already complete: {len(done)}", flush=True)
    try:
        with jsonl.open("a", encoding="utf-8") as f:
            for task, labels, pos in tasks:
                for wf in WORKFLOWS:
                    rid = f"{task.task_id}:{wf.value}"
                    if rid in done:
                        continue
                    rec = run_one(task, labels, wf, llm, pos, cfg)
                    # MuSiQue supplies aliases; score against all accepted answers.
                    scores = [musique_score(rec.predicted_answer, ans) for ans in aliases[task.task_id]] if rec.status is Status.OK else [(0, 0.0)]
                    rec = replace(rec, exact_match=max(em for em, _ in scores), f1=max(f for _, f in scores))
                    f.write(rec.to_json_line() + "\n")
                    f.flush()
                    done.add(rid)
                    new += 1
                    print(f"{rid} {rec.status.value} F1={rec.f1:.3f} {rec.latency_s:.1f}s", flush=True)
    finally:
        if keep_awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

    records = [TrajectoryRecord.from_json_line(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    grouped = defaultdict(list)
    for r in records:
        grouped[(r.workflow.value, hops.get(r.task_id, -1))].append(r)
    title = f"# MuSiQue evaluation batch {a.batch}/3" if a.batch else "# MuSiQue pilot report"
    evidence_label = ("Exploratory external validation batch; answerable MuSiQue-Ans dev only."
                      if a.batch else "Exploratory external-dataset pilot; answerable MuSiQue-Ans dev only.")
    per_hop = a.batch_size_per_hop if a.batch else a.per_hop
    lines = [title, "", f"**Evidence:** {evidence_label}",
             "", f"Questions: {len(tasks)} ({per_hop} each at 2, 3, and 4 hops); trajectory records present: {len(records)}/{len(tasks)*3}.",
             f"Dataset SHA-256: `{manifest['dataset_sha256']}`.",
             "", "| Workflow | Hops | n | valid | EM | F1 | tokens | latency (s) | failures |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for wf in (w.value for w in WORKFLOWS):
        for hop in (2, 3, 4):
            rs = grouped.get((wf, hop), [])
            if not rs:
                continue
            valid = [r for r in rs if r.status is Status.OK]
            mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
            lines.append(f"| {wf} | {hop} | {len(rs)} | {len(valid)} | {mean([r.exact_match for r in rs]):.3f} | {mean([r.f1 for r in rs]):.3f} | {mean([r.input_tokens+r.output_tokens for r in rs]):.0f} | {mean([r.latency_s for r in rs]):.1f} | {len(rs)-len(valid)} |")
    lines += ["", "## Interpretation limits", "",
              ("This batch is part of a three-stage, 450-question evaluation plan. The 30 pilot questions were excluded. Freeze the protocol across all batches; do not tune from interim scores. The MuSiQue dev split is exploratory and must not be described as a blind test set. The HotpotQA study is unchanged."
               if a.batch else "This small sample is for pipeline feasibility and descriptive comparison only. It is not powered for superiority claims or reliable routing-model training. The MuSiQue dev split was used for this pilot and must not be reused as an untouched final test after examining results. The HotpotQA study is unchanged."),
              "", f"Model: `{cfg.model}`; prompt: `{cfg.prompt_version}`; planner subquestion cap: {cfg.p2_max_subquestions}; source: [official MuSiQue project](https://github.com/StonyBrookNLP/musique)."]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest["last_updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["records_completed"] = len(records)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nPilot state: {len(records)}/{len(tasks)*3} records ({new} added this run). Report: {report_path}", flush=True)
    return 0 if len(records) == len(tasks) * 3 else 2


if __name__ == "__main__":
    raise SystemExit(main())
