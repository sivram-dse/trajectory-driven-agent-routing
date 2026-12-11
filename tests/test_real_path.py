"""End-to-end real-PATH plumbing on FIXTURE data (generated rows + generated trajectories; no model, no real HotpotQA).
Proves metadata checks, completeness, study building, provenance and the labelled report work together.
Features are regex here (spaCy is not required by this fixture test); the 'spacy' label passed to provenance is for the plumbing only."""
import json
import random

import pytest
from helpers import make_rows
from router.bundle import train_bundle
from router.config import Config
from router.data import build_sample, load_hotpot
from router.features import RegexNLP
from router.integrity import IntegrityError, prepare_meta, sha256_file, validate_hotpot_file
from router.real import load_real_study, provenance_for, write_report
from router.schema import Status, TrajectoryRecord, Workflow

CFG = Config(n_main=60, n_pilot=10, min_viable=40)


def _rec(tid, pos, wf, rng, cfg=CFG):
    wf = Workflow(wf); ok = rng.random() < {"P1": .5, "P2": .65, "P3": .7}[wf.value]
    p = wf is not Workflow.P1
    return TrajectoryRecord(tid, pos, wf, cfg.model, cfg.prompt_version, cfg.seed, "2026-01-01T00:00:00+00:00", 2, 1,
                            2 if p else None, ("supported" if wf is Workflow.P3 else None), (False if wf is Workflow.P3 else None),
                            "a", int(ok), 1.0 if ok else 0.0, Status.OK, 100 * (1 + "P1 P2 P3".split().index(wf.value)),
                            10, 5.0 * (1 + "P1 P2 P3".split().index(wf.value)) * (0.8 + rng.random() * .4))


def _world(tmp_path, drop=None):
    data = tmp_path / "h.json"; data.write_text(json.dumps(make_rows(100)))
    sha = validate_hotpot_file(data, cfg=CFG)["sha256"]
    s = build_sample(load_hotpot(data), CFG.n_main, CFG.n_pilot, CFG.seed)
    rng = random.Random(0)
    pil, main = tmp_path / "p.jsonl", tmp_path / "m.jsonl"
    for path, mode, items in ((pil, "pilot", [(t, i) for i, (t, _) in enumerate(s.pilot)]),
                              (main, "main", [(t, s.stream_position[t.task_id]) for t, _ in s.main])):
        prepare_meta(path, mode, sha, len(items), CFG)
        rows = [_rec(t.task_id, pos, w, rng) for t, pos in items for w in ("P1", "P2", "P3")]
        if drop and mode == "main":
            rows = [r for r in rows if not (r.task_id == items[0][0].task_id and r.workflow.value == drop)]
        path.write_text("\n".join(r.to_json_line() for r in rows) + "\n")
    return data, pil, main, sha


def test_real_main_chain_builds_study_bundle_and_labelled_report(tmp_path):
    data, pil, main, sha = _world(tmp_path)
    study, rep = load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP())
    assert len(study.tasks) == 60 and rep["dataset"]["sha256"] == sha
    assert rep["pilot"]["trajectory_sha256"] == sha256_file(pil) and rep["main"]["trajectory_sha256"] == sha256_file(main)
    b = train_bundle(study, "real_main", "spacy", provenance=provenance_for(study, rep, "real_main", "spacy", CFG))
    assert b.provenance["n_main_tasks"] == 60 and b.provenance["n_pilot_tasks"] == 10
    r = write_report(tmp_path, "real_main", study, rep, CFG).read_text()
    assert "REAL MAIN EXPERIMENT" in r and "no finding" in r and sha[:12] in r


def test_pilot_only_report_is_marked_exploratory(tmp_path):
    data, pil, main, sha = _world(tmp_path)
    study, rep = load_real_study(data, None, pil, "real_pilot", CFG, nlp=RegexNLP())
    assert len(study.tasks) == 10 and not study.pilot
    assert "EXPLORATORY" in write_report(tmp_path, "real_pilot", study, rep, CFG).read_text()


def test_incomplete_main_below_floor_refused(tmp_path):
    data, pil, main, sha = _world(tmp_path, drop="P3")
    # one task incomplete -> 59 complete >= floor 40: allowed and the incomplete task is excluded
    study, _ = load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP())
    assert len(study.tasks) == 59
    strict = Config(n_main=60, n_pilot=10, min_viable=60)
    with pytest.raises(IntegrityError, match="only 59 of 60"):
        load_real_study(data, main, pil, "real_main", strict, nlp=RegexNLP())


def test_trajectories_from_other_dataset_or_config_refused(tmp_path):
    data, pil, main, sha = _world(tmp_path)
    other = tmp_path / "h2.json"; other.write_text(json.dumps(make_rows(100, seed=5)))
    with pytest.raises(IntegrityError, match="dataset_sha256|different dataset"):
        load_real_study(other, main, pil, "real_main", CFG, nlp=RegexNLP())
    with pytest.raises(IntegrityError, match="model"):
        load_real_study(data, main, pil, "real_main", Config(n_main=60, n_pilot=10, min_viable=40, model="x:1b"), nlp=RegexNLP())
    m = json.loads((tmp_path / "m.meta.json").read_text()); m["mode"] = "pilot"
    (tmp_path / "m.meta.json").write_text(json.dumps(m))
    with pytest.raises(IntegrityError, match="mode"):
        load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP())
    (tmp_path / "m.meta.json").unlink()
    with pytest.raises(IntegrityError, match="metadata missing"):
        load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP())


def test_experiments_run_on_fixture_and_write_labelled_outputs(tmp_path):
    from router.experiments import run_all
    data, pil, main, sha = _world(tmp_path)
    study, rep = load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP())
    out = run_all(study, tmp_path / "out", 200, evidence="real_main")
    cfg = json.loads((tmp_path / "out" / "config.json").read_text())
    assert cfg["evidence"] == "real_main" and out["evidence"] == "real_main"
    assert "Real main experiment" in (tmp_path / "out" / "summary.md").read_text()


# ---------- D-032 staged / reduced-scope main ----------
def _keep_main_prefix(main, k):
    lines = [l for l in main.read_text().splitlines() if TrajectoryRecord.from_json_line(l).stream_position < k]
    main.write_text("\n".join(lines) + "\n")


def test_reduced_scope_uses_exactly_the_first_n_stream_tasks(tmp_path):
    data, pil, main, sha = _world(tmp_path)
    _keep_main_prefix(main, 30)                       # collected only the first 30 of a 60-task stream
    with pytest.raises(IntegrityError, match="need 40"):
        load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP())        # default floor still enforced
    study, rep = load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP(), main_limit=30)
    assert len(study.tasks) == 30 and sorted(study.positions.values()) == list(range(30))
    prov = provenance_for(study, rep, "real_main", "spacy", CFG)
    assert prov["n_main_tasks"] == 30 and prov["main_scope"] == "first 30 of 60 stream tasks"
    assert "REDUCED SCOPE" in write_report(tmp_path, "real_main", study, rep, CFG).read_text()


def test_records_beyond_the_scope_are_ignored_not_rejected(tmp_path):
    data, pil, main, sha = _world(tmp_path)          # full 60 collected (e.g. after a later extension)
    study, rep = load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP(), main_limit=30)
    assert len(study.tasks) == 30 and rep["main"]["n_scope_records"] == 90
    assert max(study.positions.values()) == 29


def test_reduced_scope_refuses_a_gap_in_the_prefix(tmp_path):
    data, pil, main, sha = _world(tmp_path, drop="P2")   # stream task 0 is missing P2
    with pytest.raises(IntegrityError, match="first 30 stream tasks"):
        load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP(), main_limit=30)


def test_reduced_scope_limit_out_of_range_refused(tmp_path):
    data, pil, main, sha = _world(tmp_path)
    with pytest.raises(IntegrityError, match="between 1 and 60"):
        load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP(), main_limit=61)
