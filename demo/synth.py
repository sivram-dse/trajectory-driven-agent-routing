"""SYNTHETIC trajectory generator for the viva demo.

NOT real data. HotpotQA + Ollama runs (milestones M1-M8) have not been done yet.
This module fakes the *shape* of the trajectory log (src/router/schema.py) so the
router, replay engine and baselines can be shown working end to end.
Assumed story (an assumption, not a finding): harder questions (longer, more
entities) hurt the cheap workflow P1 most; P2/P3 cost more time but degrade less.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from router.schema import Status, TrajectoryRecord, Workflow  # noqa: E402

MODEL = "synthetic"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def generate(n_tasks: int = 1200, seed: int = 42) -> list[TrajectoryRecord]:
    rng = random.Random(seed)
    order = list(range(n_tasks))
    rng.shuffle(order)                      # stream order fixed by the seed (D-002)
    records: list[TrajectoryRecord] = []
    for task_idx in range(n_tasks):
        task_id = f"syn-{task_idx:04d}"
        pos = order[task_idx]
        q_len = min(45, max(6, round(rng.gauss(18, 6))))
        n_ent = min(7, max(1, round(rng.gauss(3, 1.3))))
        d = 0.08 * (q_len - 18) + 0.45 * (n_ent - 3) + rng.gauss(0, 0.5)  # latent difficulty
        n_sub = min(3, max(1, n_ent - 1))
        spec = {  # workflow: (base logit, slope on d, base latency s, latency per sub-question)
            Workflow.P1: (1.4, 1.9, 25.0, 0.0),
            Workflow.P2: (1.0, 0.6, 45.0, 6.0),
            Workflow.P3: (1.0, 0.5, 70.0, 8.0),
        }
        for wf, (b, slope, lat0, lat_sub) in spec.items():
            correct = rng.random() < _sigmoid(b - slope * d)
            f1 = 1.0 if correct else round(rng.uniform(0.0, 0.4), 3)
            lat = max(5.0, rng.gauss(lat0 + lat_sub * n_sub, 6.0))
            is_p1 = wf is Workflow.P1
            verdict = revised = None
            if wf is Workflow.P3:
                verdict = "supported" if (correct or rng.random() < 0.3) else "rejected"
                revised = verdict == "rejected"
            rec = TrajectoryRecord(
                task_id=task_id, stream_position=pos, workflow=wf, model=MODEL,
                prompt_version="synthetic", seed=seed, timestamp="2026-11-24T00:00:00Z",
                n_llm_calls=3 if is_p1 else 2 + n_sub + (2 if wf is Workflow.P3 else 0),
                n_tool_calls=2 if is_p1 else n_sub,
                n_subquestions=None if is_p1 else n_sub,
                verifier_verdict=verdict, revised=revised,
                predicted_answer="synthetic answer",
                exact_match=int(correct), f1=float(f1), status=Status.OK,
                input_tokens=int(800 + 300 * (0 if is_p1 else n_sub)),
                output_tokens=int(60 + 40 * (0 if is_p1 else n_sub)),
                latency_s=round(lat, 2),
            )
            rec.validate()
            # The router may only see these two question features (section 5.5);
            # they are kept in a side table, never inside the outcome record.
            _FEATURES[task_id] = (float(q_len), float(n_ent))
            records.append(rec)
    return records


_FEATURES: dict[str, tuple[float, float]] = {}


def task_features(task_id: str) -> tuple[float, float]:
    """(question length in words, entity count). Question-only: no gold, no outcome."""
    return _FEATURES[task_id]
