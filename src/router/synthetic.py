"""SYNTHETIC trajectories for the live demo's router and for tests. NOT real data, NOT findings.

Question categories (simple / comparison / multi-hop) drive how well each workflow does, so a router
trained on this world learns to send question shapes to different workflows. The router only ever
sees the question text; the category is used here to generate outcomes and then thrown away.
"""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

from .data import EvalLabels, Task
from .outcomes import Outcome

_SIMPLE = ["In which city is the {a} located?", "Who founded the {a}?", "When was the {a} completed?",
           "What country is the {a} in?", "Who designed the {a}?"]
_COMPARE = ["Which was founded first, the {a} or the {b}?", "Are the {a} and the {b} both located in the same city?",
            "Which is older, the {a} or the {b}?", "Was the {a} completed before the {b}?",
            "Which was completed first, the {a} or the {b}?"]
_MULTI = ["What is the birth year of the person who founded the company that built the {a}?",
          "Who designed the structure that stands in the same city as the {a}, and when was the {b} finished?",
          "In what year did the architect of the {a}, who also worked on the {b}, die?"]
# invented place names of 1-3 words, so entity count carries no information about the category
_NAMES = ["Harbor Bridge", "Old Mill", "Lakeside Opera House", "Grand Tower", "Stone Gate", "Riverside Hall",
          "Northern Lighthouse", "Silver Dome", "Market Square Clock Tower", "Hill Fortress", "Crystal Pavilion",
          "Meridian Observatory", "Amber Library", "Iron Viaduct", "Summit Temple", "Coral Aquarium"]

# P(success) by category and workflow; mean tokens; mean latency (s) per workflow
_P = {"simple": (0.85, 0.85, 0.86), "comparison": (0.45, 0.75, 0.80), "multihop": (0.30, 0.60, 0.80)}
_TOK = (300, 800, 1200)
_LAT = (30.0, 60.0, 80.0)
WF = ("P1", "P2", "P3")


def make_tasks(n: int, seed: int, prefix: str = "syn") -> Tuple[List[Task], Dict[str, str]]:
    rng = random.Random(seed)
    tasks, cat = [], {}
    for i in range(n):
        c = rng.choice(["simple", "comparison", "multihop"])
        a, b = rng.sample(_NAMES, 2)
        tpl = rng.choice({"simple": _SIMPLE, "comparison": _COMPARE, "multihop": _MULTI}[c])
        tid = f"{prefix}{i:05d}"
        tasks.append(Task(tid, tpl.format(a=a, b=b), ()))
        cat[tid] = c
    return tasks, cat


def make_outcomes(tasks: List[Task], cat: Dict[str, str], seed: int) -> Dict[str, Dict[str, Outcome]]:
    rng = random.Random(seed + 1)
    out = {}
    for t in tasks:
        o = {}
        for k, wf in enumerate(WF):
            ok = rng.random() < _P[cat[t.task_id]][k]
            f1 = 1.0 if ok else rng.choice([0.0, 0.2, 0.4])
            o[wf] = Outcome(int(f1 >= 0.5), f1, int(f1 == 1.0), "ok", int(_TOK[k] * rng.uniform(0.8, 1.2)),
                            _LAT[k] * rng.uniform(0.8, 1.2), 0)
        out[t.task_id] = o
    return out


def synthetic_study_inputs(n_main: int = 700, n_pilot: int = 50, seed: int = 42):
    """Return (tasks, labels, outcomes, positions, pilot_outcomes) for Study(...)."""
    tasks, cat = make_tasks(n_main, seed, "syn")
    ptasks, pcat = make_tasks(n_pilot, seed + 7, "pil")
    outs = make_outcomes(tasks, cat, seed)
    pouts = make_outcomes(ptasks, pcat, seed + 7)
    labels = {t.task_id: EvalLabels(t.task_id, "", (), cat[t.task_id], "synthetic") for t in tasks}
    pos = {t.task_id: i for i, t in enumerate(tasks)}
    return tasks, labels, outs, pos, [pouts[t.task_id] for t in ptasks]
