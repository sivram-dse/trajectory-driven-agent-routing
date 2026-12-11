"""HotpotQA loading, stratified sampling, stream order (proposal 5.2; milestone M1).

Leakage design: `Task` is the ONLY object the router/agents may see. Gold answer,
supporting facts, question type and level live in `EvalLabels`, used for scoring,
stratification and evaluation reports, never as router inputs.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class Paragraph:
    title: str
    sentences: Tuple[str, ...]

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


@dataclass(frozen=True)
class Task:
    """Router/agent-visible view: id, question, the 10 paragraphs. Nothing else."""
    task_id: str
    question: str
    paragraphs: Tuple[Paragraph, ...]


@dataclass(frozen=True)
class EvalLabels:
    """Evaluation-only. Never pass to agents, features or routers."""
    task_id: str
    answer: str
    supporting_facts: Tuple[Tuple[str, int], ...]
    qtype: str   # bridge | comparison
    level: str   # easy | medium | hard


Pair = Tuple[Task, EvalLabels]


def load_hotpot(path) -> List[Pair]:
    """Load HotpotQA distractor-format JSON (train or dev). Sorted by id for determinism."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs: List[Pair] = []
    for r in rows:
        paras = tuple(Paragraph(t, tuple(s)) for t, s in r["context"])
        task = Task(r["_id"], r["question"], paras)
        lab = EvalLabels(
            r["_id"], r["answer"],
            tuple((t, int(i)) for t, i in r["supporting_facts"]),
            r["type"], r["level"],
        )
        pairs.append((task, lab))
    pairs.sort(key=lambda p: p[0].task_id)
    return pairs


def _stratum(lab: EvalLabels) -> Tuple[str, str]:
    return (lab.qtype, lab.level)


def stratified_sample(pairs: Sequence[Pair], n: int, seed: int) -> List[Pair]:
    """Proportional allocation over (type, level) strata, largest-remainder rounding.

    Deterministic: same pairs + n + seed => same ids (input order does not matter).
    """
    if n > len(pairs):
        raise ValueError(f"cannot sample {n} from {len(pairs)}")
    strata: Dict[Tuple[str, str], List[Pair]] = defaultdict(list)
    for p in sorted(pairs, key=lambda p: p[0].task_id):
        strata[_stratum(p[1])].append(p)
    keys = sorted(strata)
    total = len(pairs)
    quota = {k: n * len(strata[k]) / total for k in keys}
    alloc = {k: int(quota[k]) for k in keys}
    leftover = n - sum(alloc.values())
    for k in sorted(keys, key=lambda k: (-(quota[k] - alloc[k]), k))[:leftover]:
        alloc[k] += 1
    rng = random.Random(seed)
    out: List[Pair] = []
    for k in keys:
        out.extend(rng.sample(strata[k], alloc[k]))
    return sorted(out, key=lambda p: p[0].task_id)


@dataclass(frozen=True)
class Sample:
    main: Tuple[Pair, ...]          # in stream order
    pilot: Tuple[Pair, ...]
    stream_position: Dict[str, int]  # main task_id -> position (fixed once)


def build_sample(pairs: Sequence[Pair], n_main: int, n_pilot: int, seed: int) -> Sample:
    """Main sample, then a disjoint pilot drawn from the remainder, then stream order.

    Only questions with the full 10-paragraph distractor context are eligible (D-027).
    """
    pairs = [p for p in pairs if len(p[0].paragraphs) == 10]
    main_set = stratified_sample(pairs, n_main, seed)
    main_ids = {p[0].task_id for p in main_set}
    rest = [p for p in pairs if p[0].task_id not in main_ids]
    pilot = stratified_sample(rest, n_pilot, seed + 1)
    order = sorted(main_set, key=lambda p: p[0].task_id)
    random.Random(seed + 2).shuffle(order)
    pos = {p[0].task_id: i for i, p in enumerate(order)}
    assert not main_ids & {p[0].task_id for p in pilot}
    return Sample(tuple(order), tuple(pilot), pos)
