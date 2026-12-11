"""Trajectory-record schema (proposal section 5.4).

One record = one (task, workflow) execution. The three records of a task share
`task_id` and must never be treated as independent tasks (split by task_id).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Optional


class Workflow(str, Enum):
    P1 = "P1"  # direct ReAct agent
    P2 = "P2"  # planner-executor
    P3 = "P3"  # planner-executor + verifier


class Status(str, Enum):
    OK = "ok"
    INVALID_OUTPUT = "invalid_output"  # no usable final answer (see is_valid_answer)
    TIMEOUT = "timeout"                # exceeded the 120 s limit
    ERROR = "error"                    # exception in agent, tool or model call


def is_valid_answer(answer: Optional[str]) -> bool:
    """Rule that decides ok vs invalid_output.

    PLACEHOLDER: non-empty after stripping whitespace. Tighten in M4-M6 once
    we see real model outputs (decision to be recorded in the decision log).
    """
    return answer is not None and answer.strip() != ""


@dataclass
class TrajectoryRecord:
    # --- identity ---
    task_id: str
    stream_position: int          # fixed once from the seed (M1); same for all 3 workflows
    workflow: Workflow
    model: str
    prompt_version: str
    seed: int
    timestamp: str                # ISO 8601, UTC
    # --- execution ---
    n_llm_calls: int
    n_tool_calls: int
    n_subquestions: Optional[int]       # P2/P3 only
    verifier_verdict: Optional[str]     # P3 only: "supported" | "rejected"
    revised: Optional[bool]             # P3 only
    # --- outcome ---
    predicted_answer: Optional[str]
    exact_match: int                    # 0 or 1
    f1: float                           # 0.0 to 1.0
    status: Status
    # --- resources ---
    input_tokens: int
    output_tokens: int
    latency_s: float

    @property
    def record_id(self) -> str:
        return f"{self.task_id}:{self.workflow.value}"

    def validate(self) -> None:
        """Raise ValueError on the first violated rule."""
        if self.stream_position < 0:
            raise ValueError("stream_position must be >= 0")
        for name in ("n_llm_calls", "n_tool_calls", "input_tokens", "output_tokens"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.latency_s < 0:
            raise ValueError("latency_s must be >= 0")
        if self.exact_match not in (0, 1):
            raise ValueError("exact_match must be 0 or 1")
        if not 0.0 <= self.f1 <= 1.0:
            raise ValueError("f1 must be in [0, 1]")
        # Malformed or missing answers score 0 (section 8).
        if self.status is not Status.OK and (self.exact_match != 0 or self.f1 != 0.0):
            raise ValueError("non-ok status must have exact_match=0 and f1=0")
        if self.status is Status.OK and not is_valid_answer(self.predicted_answer):
            raise ValueError("status ok requires a valid predicted_answer")
        if self.status is Status.INVALID_OUTPUT and is_valid_answer(self.predicted_answer):
            raise ValueError("invalid_output requires an invalid predicted_answer")
        # Workflow-specific fields.
        if self.workflow is Workflow.P1:
            if (self.n_subquestions, self.verifier_verdict, self.revised) != (None, None, None):
                raise ValueError("P1 must not set n_subquestions/verifier_verdict/revised")
        else:
            if self.n_subquestions is None or not 0 <= self.n_subquestions <= 3:
                raise ValueError("P2/P3 require n_subquestions in 0..3")
        if self.workflow is Workflow.P2 and (self.verifier_verdict, self.revised) != (None, None):
            raise ValueError("P2 must not set verifier_verdict/revised")
        if self.workflow is Workflow.P3:
            if self.status is Status.OK:
                if self.verifier_verdict not in ("supported", "rejected") or self.revised is None:
                    raise ValueError("P3 requires verifier_verdict and revised")
            elif self.verifier_verdict not in (None, "supported", "rejected"):
                # D-006: a run that failed before the verifier finished has no verdict.
                raise ValueError("invalid verifier_verdict")

    def to_json_line(self) -> str:
        self.validate()
        d = asdict(self)
        d["workflow"] = self.workflow.value
        d["status"] = self.status.value
        return json.dumps(d, ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json_line(cls, line: str) -> "TrajectoryRecord":
        d = json.loads(line)
        known = {f.name for f in fields(cls)}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown fields: {sorted(extra)}")
        d["workflow"] = Workflow(d["workflow"])
        d["status"] = Status(d["status"])
        rec = cls(**d)
        rec.validate()
        return rec
