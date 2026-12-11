"""Logged outcomes, normalisation and realised utility (proposal 5.6, 8; used by M9-M12).

Realised quality is the success indicator (F1 >= 0.5) so that it matches what Q-hat predicts
(probability of a correct answer); F1/EM are reported separately. See decision D-007.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

from .config import CFG
from .schema import Status, TrajectoryRecord

WF = ("P1", "P2", "P3")


@dataclass(frozen=True)
class Outcome:
    success: int
    f1: float
    em: int
    status: str
    tokens: int
    latency: float
    rejected: int  # P3 verifier rejection (0 elsewhere)

    @property
    def failed(self) -> int:
        return int(self.status != Status.OK.value)


def outcomes_from_records(records: Iterable[TrajectoryRecord], success_f1: float = CFG.success_f1
                          ) -> Dict[str, Dict[str, Outcome]]:
    out: Dict[str, Dict[str, Outcome]] = {}
    for r in records:
        ok = r.status is Status.OK
        # A non-ok record is a failure whatever its score fields say (the runner already writes F1 0 / no answer;
        # this keeps an edited or foreign record from ever counting as a success).
        out.setdefault(r.task_id, {})[r.workflow.value] = Outcome(
            int(ok and r.f1 >= success_f1), r.f1 if ok else 0.0, r.exact_match if ok else 0, r.status.value,
            r.input_tokens + r.output_tokens, r.latency_s, int(r.verifier_verdict == "rejected"))
    return out


@dataclass(frozen=True)
class Norm:
    """Min-max over log1p(tokens) and log1p(latency), fitted on the TRAINING segment only."""
    c_lo: float
    c_hi: float
    l_lo: float
    l_hi: float

    @staticmethod
    def fit(outcomes: Iterable[Outcome]) -> "Norm":
        os_ = list(outcomes)
        c = [math.log1p(o.tokens) for o in os_] or [0.0]
        l = [math.log1p(o.latency) for o in os_] or [0.0]
        return Norm(min(c), max(c), min(l), max(l))

    def cost(self, tokens: float) -> float:
        return _mm(math.log1p(tokens), self.c_lo, self.c_hi)

    def latency(self, seconds: float) -> float:
        return _mm(math.log1p(seconds), self.l_lo, self.l_hi)


def _mm(x: float, lo: float, hi: float) -> float:
    return 0.0 if hi <= lo else (x - lo) / (hi - lo)


def realised_utility(o: Outcome, norm: Norm, lam: float, mu: float) -> float:
    """U = success - lam * C_norm - mu * L_norm (realised, from logged outcome)."""
    return o.success - lam * norm.cost(o.tokens) - mu * norm.latency(o.latency)
