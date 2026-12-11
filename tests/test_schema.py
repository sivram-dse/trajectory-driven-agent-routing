import dataclasses

import pytest

from router.schema import Status, TrajectoryRecord, Workflow


def make(**over):
    base = dict(
        task_id="hp-0001", stream_position=0, workflow=Workflow.P1,
        model="qwen2.5:3b-instruct-q4", prompt_version="v0", seed=42,
        timestamp="2026-11-12T00:00:00Z",
        n_llm_calls=3, n_tool_calls=2, n_subquestions=None,
        verifier_verdict=None, revised=None,
        predicted_answer="Paris", exact_match=1, f1=1.0, status=Status.OK,
        input_tokens=900, output_tokens=60, latency_s=28.5,
    )
    base.update(over)
    return TrajectoryRecord(**base)


def test_roundtrip():
    r = make()
    assert TrajectoryRecord.from_json_line(r.to_json_line()) == r


def test_record_id_is_task_plus_workflow():
    assert make().record_id == "hp-0001:P1"
    assert make(workflow=Workflow.P2, n_subquestions=2).record_id == "hp-0001:P2"


def test_failed_status_must_score_zero():
    with pytest.raises(ValueError):
        make(status=Status.TIMEOUT, predicted_answer=None, exact_match=1, f1=1.0).validate()
    make(status=Status.TIMEOUT, predicted_answer=None, exact_match=0, f1=0.0).validate()


def test_invalid_output_needs_empty_answer():
    make(status=Status.INVALID_OUTPUT, predicted_answer="  ", exact_match=0, f1=0.0).validate()
    with pytest.raises(ValueError):
        make(status=Status.INVALID_OUTPUT, predicted_answer="Paris", exact_match=0, f1=0.0).validate()


def test_workflow_specific_fields():
    with pytest.raises(ValueError):
        make(n_subquestions=2).validate()                       # P1 with subquestions
    with pytest.raises(ValueError):
        make(workflow=Workflow.P2).validate()                   # P2 missing subquestions
    with pytest.raises(ValueError):
        make(workflow=Workflow.P2, n_subquestions=2, revised=False).validate()
    with pytest.raises(ValueError):
        make(workflow=Workflow.P3, n_subquestions=2).validate() # P3 missing verdict
    make(workflow=Workflow.P3, n_subquestions=2,
         verifier_verdict="supported", revised=False).validate()


def test_unknown_field_rejected():
    import json
    d = json.loads(make().to_json_line())
    d["gold_answer"] = "Paris"   # leakage guard: gold answers must never be logged as inputs
    with pytest.raises(ValueError):
        TrajectoryRecord.from_json_line(json.dumps(d))


def test_p3_failed_run_may_lack_verdict():
    """D-006: a P3 run that failed before the verifier finished has no verdict."""
    from router.schema import Status, TrajectoryRecord, Workflow
    r = TrajectoryRecord("t", 0, Workflow.P3, "m", "v1", 42, "2026-01-01T00:00:00+00:00", 1, 0, 1, None, None,
                         None, 0, 0.0, Status.TIMEOUT, 10, 0, 130.0)
    r.validate()
