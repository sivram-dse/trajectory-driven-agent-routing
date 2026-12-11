"""Evidence-integrity tests: explicit failures, provenance, split/history leakage, real-mode diagnostics."""
import json
import tempfile
from pathlib import Path

import pytest
from helpers import StubFactory, make_rows, make_world, write_rows
from router.bundle import train_bundle
from router.config import Config
from router.data import EvalLabels, build_sample, load_hotpot
from router.experiments import Study
from router.features import RegexNLP
from router.integrity import (IntegrityError, assert_bundle_real, display_label, read_records, validate_collection,
                              validate_hotpot_file, write_run_config)
from router.schema import Status, TrajectoryRecord, Workflow
from router.splits import chronological_split
from router.synthetic import synthetic_study_inputs
from router.tools import TaskTools

SMALL = Config(n_main=20, n_pilot=5)


def _file(rows):
    p = Path(tempfile.mkdtemp()) / "h.json"
    p.write_text(json.dumps(rows))
    return p


def _rec(tid, pos, wf, model=None, seed=42, f1=1.0):
    wf = Workflow(wf)
    p = wf is not Workflow.P1
    return TrajectoryRecord(tid, pos, wf, model or SMALL.model, SMALL.prompt_version, seed, "2026-01-01T00:00:00+00:00",
                            2, 1, 2 if p else None, "supported" if wf is Workflow.P3 else None,
                            False if wf is Workflow.P3 else None, "x", int(f1 == 1.0), f1, Status.OK, 10, 5, 1.0)


# ---------- dataset ----------
def test_missing_dataset_is_explicit():
    with pytest.raises(IntegrityError, match="not found"):
        validate_hotpot_file("/nonexistent/hotpot.json")


def test_valid_schema_returns_manifest_and_hash():
    m = validate_hotpot_file(_file(make_rows(40)), cfg=SMALL)
    assert m["n_questions"] == 40 and len(m["sha256"]) == 64 and m["paragraphs_per_question"] == {10: 40}


def test_bad_schema_rejected():
    rows = make_rows(40); rows[3]["context"].extend(rows[3]["context"][:1])
    with pytest.raises(IntegrityError, match="11 paragraphs"):
        validate_hotpot_file(_file(rows), cfg=SMALL)
    rows = make_rows(40); rows[4]["_id"] = rows[5]["_id"]
    with pytest.raises(IntegrityError, match="duplicate"):
        validate_hotpot_file(_file(rows), cfg=SMALL)
    rows = make_rows(40); del rows[0]["answer"]
    with pytest.raises(IntegrityError, match="missing"):
        validate_hotpot_file(_file(rows), cfg=SMALL)


def test_short_context_counted_not_rejected():
    # D-027: the official train split contains questions with < 10 paragraphs; they are valid but not eligible.
    rows = make_rows(40); rows[3]["context"].pop()
    m = validate_hotpot_file(_file(rows), cfg=SMALL)
    assert m["paragraphs_per_question"] == {10: 39, 9: 1} and m["n_eligible_10_paragraphs"] == 39


def test_too_small_dataset_rejected():
    with pytest.raises(IntegrityError, match="need >="):
        validate_hotpot_file(_file(make_rows(10)), cfg=SMALL)


def test_sampling_deterministic_across_loads():
    p = _file(make_rows(60))
    a = build_sample(load_hotpot(p), 20, 5, 42); b = build_sample(load_hotpot(p), 20, 5, 42)
    assert [t.task_id for t, _ in a.main] == [t.task_id for t, _ in b.main] and a.stream_position == b.stream_position


# ---------- retrieval & scoring ----------
def test_supporting_paragraphs_retrieved():
    pairs = load_hotpot(_file(make_rows(30)))
    hit = tot = 0
    for task, lab in pairs:
        gold = {t for t, _ in lab.supporting_facts}
        got = {l[1:l.index("]")] for l in TaskTools(task).search(task.question, k=4).splitlines()}
        hit += len(gold & got); tot += len(gold)
    assert hit / tot > 0.9


def test_official_scoring_examples():
    from router.scoring import exact_match, f1
    assert exact_match("The Beatles.", "beatles") == 1          # articles + punctuation stripped
    assert exact_match("a  Dog", "dog") == 1
    assert abs(f1("Barack Obama", "Obama") - 2 / 3) < 1e-9     # P=1/2, R=1 -> 2/3
    assert f1("no", "yes") == 0.0                                # yes/no must match exactly


# ---------- collection completeness ----------
def _expected(n=3):
    return {f"t{i}": i for i in range(n)}


def _all(n=3):
    return [_rec(f"t{i}", i, w) for i in range(n) for w in ("P1", "P2", "P3")]


def test_complete_collection_passes():
    r = validate_collection(_all(), _expected(), "x", cfg=SMALL)
    assert r["n_complete_tasks"] == 3 and not r["problems"]


def test_incomplete_logs_rejected():
    recs = [r for r in _all() if not (r.task_id == "t1" and r.workflow is Workflow.P3)]
    with pytest.raises(IntegrityError, match="only 2 of 3"):
        validate_collection(recs, _expected(), "x", cfg=SMALL)
    rep = validate_collection(recs, _expected(), "x", cfg=SMALL, strict=False)
    assert rep["missing_by_workflow"] == {"P3": 1}


def test_min_complete_floor_allows_partial():
    recs = [r for r in _all() if r.task_id != "t2"]
    assert validate_collection(recs, _expected(), "x", min_complete=2, cfg=SMALL)["n_complete_tasks"] == 2


def test_synthetic_or_wrong_model_or_seed_rejected():
    for bad in (_rec("t0", 0, "P1", model="synthetic"), _rec("t0", 0, "P1", model="mock"), _rec("t0", 0, "P1", seed=7)):
        recs = [bad] + [r for r in _all() if r.record_id != "t0:P1"]
        with pytest.raises(IntegrityError):
            validate_collection(recs, _expected(), "x", cfg=SMALL)


def test_wrong_stream_position_and_duplicate_rejected():
    recs = _all(); recs[0] = _rec("t0", 9, "P1")
    with pytest.raises(IntegrityError, match="stream_position"):
        validate_collection(recs, _expected(), "x", cfg=SMALL)
    with pytest.raises(IntegrityError, match="duplicate"):
        validate_collection(_all() + [_rec("t0", 0, "P1")], _expected(), "x", cfg=SMALL)


def test_read_records_rejects_corrupt_line_and_missing_file(tmp_path):
    with pytest.raises(IntegrityError, match="not found"):
        read_records(tmp_path / "none.jsonl")
    p = tmp_path / "a.jsonl"; p.write_text('{"task_id": "x"}\n')
    with pytest.raises(IntegrityError, match="invalid trajectory record"):
        read_records(p)


# ---------- bundle provenance ----------
def _real_looking_study():
    tasks, outs, pos = make_world(120)
    labels = {t.task_id: EvalLabels(t.task_id, "x", (), "bridge", "hard") for t in tasks}
    return Study(tasks, labels, outs, pos, [outs[t.task_id] for t in tasks[:5]], RegexNLP(), factory=StubFactory())


def test_synthetic_study_cannot_become_real_bundle():
    tasks, labels, outs, pos, pilot = synthetic_study_inputs(200, 10, 1)
    s = Study(tasks, labels, outs, pos, pilot, RegexNLP(), factory=StubFactory())
    with pytest.raises(IntegrityError, match="SYNTHETIC"):
        train_bundle(s, "real_main", "spacy")


def test_real_bundle_requires_spacy_features():
    with pytest.raises(IntegrityError, match="spaCy"):
        train_bundle(_real_looking_study(), "real_pilot", "regex")


def test_real_looking_data_cannot_be_labelled_synthetic_or_unknown():
    with pytest.raises(IntegrityError, match="synthetic"):
        train_bundle(_real_looking_study(), "synthetic", "regex")
    with pytest.raises(IntegrityError, match="one of"):
        train_bundle(_real_looking_study(), "real", "spacy")


def test_synthetic_bundle_not_mistaken_for_real():
    from test_serve import _bundle
    b = _bundle()
    assert b.source == "synthetic" and display_label(b.source) == "Synthetic demonstration"
    with pytest.raises(IntegrityError, match="real trajectories"):
        assert_bundle_real(b)


def test_run_config_written_with_evidence(tmp_path):
    d = write_run_config(tmp_path, "synthetic", {"n_tasks": 5})
    j = json.loads((tmp_path / "config.json").read_text())
    assert j["evidence"] == "synthetic" and j["config"]["seed"] == 42 and j["config"]["prompt_version"] == SMALL.prompt_version
    with pytest.raises(IntegrityError):
        write_run_config(tmp_path, "bogus")


# ---------- splits / history ----------
def test_chronological_split_no_overlap_and_ordered():
    pos = {f"t{i}": i for i in range(100)}
    tr, va, te = chronological_split(pos, (0.6, 0.2, 0.2))
    assert (len(tr), len(va), len(te)) == (60, 20, 20) and not (set(tr) & set(va) | set(va) & set(te) | set(tr) & set(te))
    assert max(pos[t] for t in tr) < min(pos[t] for t in va) and max(pos[t] for t in va) < min(pos[t] for t in te)


def test_history_only_from_earlier_tasks():
    import copy
    import numpy as np
    from router.features import build_matrix
    from router.outcomes import Outcome
    tasks, outs, pos = make_world(40)
    base = build_matrix(tasks, outs, RegexNLP(), 10)
    k = 20
    changed = copy.deepcopy(outs)
    changed[tasks[k].task_id] = {w: Outcome(0, 0.0, 0, "timeout", 9999, 120.0, 0) for w in ("P1", "P2", "P3")}
    alt = build_matrix(tasks, changed, RegexNLP(), 10)
    assert np.array_equal(base[: k + 1], alt[: k + 1])        # rows up to and including task k ignore task k's outcome
    assert not np.array_equal(base[k + 1], alt[k + 1])        # the next row does see it


def test_full_vs_deployed_history_content():
    from router.features import HistoryStore
    from router.outcomes import Outcome
    o = {w: Outcome(1, 1.0, 1, "ok", 10, 1.0, 0) for w in ("P1", "P2", "P3")}
    full, dep = HistoryStore(), HistoryStore()
    full.append(o); dep.append(o, only="P2")
    assert set(full.entries[0]) == {"P1", "P2", "P3"} and set(dep.entries[0]) == {"P2"}


# ---------- browser real-mode diagnostics ----------
def test_real_mode_reports_unreachable_ollama():
    import threading, urllib.request
    from test_serve import CORPUS, _bundle
    from router.chat_ui import App, make_server
    from router.serve import load_corpus
    app = App(_bundle(), load_corpus(CORPUS), RegexNLP(), Config(ollama_url="http://127.0.0.1:9"))
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        req = urllib.request.Request(base + "/api/ask", method="POST",
                                     data=json.dumps({"query": "Who designed the Sydney Opera House?", "llm": "ollama"}).encode())
        ev = [json.loads(l) for l in urllib.request.urlopen(req, timeout=30).read().decode().splitlines() if l.strip()]
        err = [e for e in ev if e["type"] == "error"]
        assert err and "Ollama" in err[0]["message"] and not [e for e in ev if e["type"] == "result"]
        info = json.loads(urllib.request.urlopen(base + "/api/info").read())
        assert info["router"]["label"] == "Synthetic demonstration"
    finally:
        srv.shutdown()
