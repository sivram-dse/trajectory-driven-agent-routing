"""Resumable runner and JSONL logger (proposal 5.4, 5.7; milestone M7).

Every (task, workflow) pair is one record keyed by record_id. Records are appended and
flushed one by one; on restart, existing record_ids are skipped, so a kill/restart cannot
create duplicates (idempotent). Failures are logged as records, never dropped.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set

from .agents import AgentResult, run_p1, run_p2, run_p3
from .config import CFG, Config
from .data import EvalLabels, Task
from .llm import LLM, LLMReply
from .schema import Status, TrajectoryRecord, Workflow, is_valid_answer
from .scoring import score
from .tools import TaskTools

WORKFLOWS = (Workflow.P1, Workflow.P2, Workflow.P3)


class _Deadline:
    """Wraps an LLM; raises TimeoutError once the per-execution wall-clock budget is spent."""

    def __init__(self, llm: LLM, budget_s: float, clock=time.perf_counter):
        self.llm, self.budget_s, self.clock, self.t0 = llm, budget_s, clock, clock()

    def chat(self, messages) -> LLMReply:
        if self.clock() - self.t0 > self.budget_s:
            raise TimeoutError("execution exceeded time budget")
        return self.llm.chat(messages)


def _is_timeout(e: BaseException) -> bool:
    return isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower()


def run_one(task: Task, labels: EvalLabels, workflow: Workflow, llm: LLM, stream_position: int,
            cfg: Config = CFG, tools: Optional[TaskTools] = None, clock=time.perf_counter) -> TrajectoryRecord:
    """Execute one workflow on one task and return a validated record. Never raises on agent failure."""
    t0 = clock()
    tools = tools or TaskTools(task)
    guarded = _Deadline(llm, cfg.timeout_s, clock)
    res = AgentResult(answer=None)
    status = Status.OK
    try:
        if workflow is Workflow.P1:
            res = run_p1(task, guarded, tools, cfg.p1_max_tool_steps, cfg.search_k)
        elif workflow is Workflow.P2:
            res = run_p2(task, guarded, tools, cfg.p2_max_subquestions, cfg.search_k)
        else:
            res = run_p3(task, guarded, tools, cfg.p2_max_subquestions, cfg.search_k)
    except Exception as e:  # noqa: BLE001 - failures become records
        status = Status.TIMEOUT if _is_timeout(e) else Status.ERROR
    latency = clock() - t0
    if status is Status.OK and latency > cfg.timeout_s:
        status = Status.TIMEOUT
    answer = res.answer if status is Status.OK else None
    if status is Status.OK and not is_valid_answer(answer):
        status = Status.INVALID_OUTPUT
    em, f1 = score(answer, labels.answer) if status is Status.OK else (0, 0.0)
    return TrajectoryRecord(
        task_id=task.task_id, stream_position=stream_position, workflow=workflow, model=cfg.model,
        prompt_version=cfg.prompt_version, seed=cfg.seed,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        n_llm_calls=res.n_llm_calls, n_tool_calls=res.n_tool_calls,
        n_subquestions=None if workflow is Workflow.P1 else (res.n_subquestions or 0),
        verifier_verdict=res.verifier_verdict if workflow is Workflow.P3 else None,
        revised=(res.revised if status is Status.OK else None) if workflow is Workflow.P3 else None,
        predicted_answer=answer, exact_match=em, f1=f1, status=status,
        input_tokens=res.input_tokens, output_tokens=res.output_tokens, latency_s=latency)


def existing_ids(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    from .integrity import IntegrityError
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    ids = set()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            ids.add(TrajectoryRecord.from_json_line(line).record_id)
        except Exception as e:   # noqa: BLE001 - any unreadable line stops the resume
            where = "the LAST line (a write cut off by a crash or power loss)" if n == len(lines) else f"line {n}"
            raise IntegrityError(f"{path}: {where} is not a complete trajectory record ({type(e).__name__}). Resume "
                                 "stopped so nothing is appended to a damaged file. If it is the last line, it is an "
                                 "unfinished record: back up the file, remove only that line, and re-run the same "
                                 "command (the record is collected again).") from e
    if text and not text.endswith("\n"):
        raise IntegrityError(f"{path}: the file does not end with a newline, so the last write may be incomplete and "
                             "the next record would be glued onto it. Resume stopped; back up the file and check the "
                             "last line.")
    return ids


def run_stream(items: Iterable, llm: LLM, out_path: Path, cfg: Config = CFG,
               max_new: Optional[int] = None, on_record: Optional[Callable] = None) -> int:
    """items: (Task, EvalLabels, stream_position) in stream order. Returns number of new records.

    `max_new` lets tests simulate a kill part-way. Resume = call again with the same arguments.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = existing_ids(out_path)
    new = 0
    with out_path.open("a", encoding="utf-8") as f:
        for task, labels, pos in items:
            tools = None
            for wf in WORKFLOWS:
                rid = f"{task.task_id}:{wf.value}"
                if rid in done:
                    continue
                if max_new is not None and new >= max_new:
                    return new
                tools = tools or TaskTools(task)
                rec = run_one(task, labels, wf, llm, pos, cfg, tools)
                f.write(rec.to_json_line() + "\n")
                f.flush()
                done.add(rid)
                new += 1
                if on_record:
                    on_record(rec)
    return new


def to_parquet(jsonl: Path, parquet: Path) -> None:
    import pandas as pd
    rows = [TrajectoryRecord.from_json_line(l) for l in Path(jsonl).read_text().splitlines() if l.strip()]
    df = pd.DataFrame([{**r.__dict__, "workflow": r.workflow.value, "status": r.status.value} for r in rows])
    df.to_parquet(parquet, index=False)
