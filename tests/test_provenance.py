"""Collection-metadata validation, bundle provenance round trip, health-check modes, resume safety."""
import json
import pickle

import pytest
from helpers import StubFactory, make_world
from router.bundle import load_bundle, save_bundle, train_bundle
from router.config import Config
from router.data import EvalLabels
from router.experiments import Study
from router.features import RegexNLP
from router.health import Env, run_checks
from router.integrity import (IntegrityError, agent_config, assert_provenance, config_hash, make_provenance, meta_path,
                              prepare_meta, provenance_summary, read_meta, validate_meta)
from router.synthetic import synthetic_study_inputs

CFG = Config(n_main=20, n_pilot=5)
SHA = "a" * 64


def _meta(**over):
    m = {"schema": 1, "mode": "pilot", "model": CFG.model, "prompt_version": CFG.prompt_version, "seed": CFG.seed,
         "temperature": CFG.temperature, "timeout_s": CFG.timeout_s, "dataset_sha256": SHA, "n_tasks": 5,
         "n_records_expected": 15, "agent_config": agent_config(CFG)}
    m.update(over); return m


def test_matching_metadata_passes():
    validate_meta(_meta(), "pilot", SHA, 5, CFG)


@pytest.mark.parametrize("over,expect", [
    ({"dataset_sha256": "b" * 64}, "dataset_sha256"), ({"model": "other:7b"}, "model"),
    ({"prompt_version": "v-other"}, "prompt_version"), ({"seed": 1}, "seed"), ({"temperature": 0.7}, "temperature"),
    ({"timeout_s": 30.0}, "timeout_s"), ({"n_tasks": 6}, "n_tasks"), ({"n_records_expected": 14}, "n_records_expected"),
    ({"mode": "main"}, "mode"),
    ({"agent_config": {**agent_config(CFG), "search_k": 5}}, "agent_config"),
    ({"agent_config": {**agent_config(CFG), "p1_max_tool_steps": 6}}, "agent_config")])
def test_wrong_provenance_fails_explicitly(over, expect):
    with pytest.raises(IntegrityError, match=expect):
        validate_meta(_meta(**over), "pilot", SHA, 5, CFG)


def test_metadata_without_agent_config_rejected():
    m = _meta(); del m["agent_config"]
    with pytest.raises(IntegrityError, match="agent_config: missing"):
        validate_meta(m, "pilot", SHA, 5, CFG)


def test_incomplete_metadata_rejected():
    m = _meta(); del m["dataset_sha256"]
    with pytest.raises(IntegrityError, match="incomplete"):
        validate_meta(m, "pilot", SHA, 5, CFG)


def test_missing_and_corrupt_metadata_files(tmp_path):
    log = tmp_path / "t.jsonl"; log.write_text("")
    with pytest.raises(IntegrityError, match="missing"):
        read_meta(log)
    meta_path(log).write_text("{not json")
    with pytest.raises(IntegrityError, match="corrupt"):
        read_meta(log)
    meta_path(log).write_text("[1, 2]")
    with pytest.raises(IntegrityError, match="corrupt"):
        read_meta(log)


def test_resume_refused_when_config_or_dataset_changed(tmp_path):
    log = tmp_path / "t.jsonl"
    m = prepare_meta(log, "pilot", SHA, 5, CFG)
    assert m["n_records_expected"] == 15 and read_meta(log)["dataset_sha256"] == SHA
    prepare_meta(log, "pilot", SHA, 5, CFG)                       # same settings: resume allowed
    with pytest.raises(IntegrityError, match="cannot resume"):
        prepare_meta(log, "pilot", "c" * 64, 5, CFG)              # different dataset
    with pytest.raises(IntegrityError, match="cannot resume"):
        prepare_meta(log, "pilot", SHA, 5, Config(n_main=20, n_pilot=5, model="x"))


def test_records_without_metadata_not_appended_to(tmp_path):
    log = tmp_path / "t.jsonl"; log.write_text('{"x": 1}\n')
    with pytest.raises(IntegrityError, match="no metadata"):
        prepare_meta(log, "pilot", SHA, 5, CFG)


# ---------- bundle provenance ----------
def _real_study():
    tasks, outs, pos = make_world(120)
    labels = {t.task_id: EvalLabels(t.task_id, "x", (), "bridge", "hard") for t in tasks}
    return Study(tasks, labels, outs, pos, [outs[t.task_id] for t in tasks[:5]], RegexNLP(), factory=StubFactory())


def test_real_bundle_cannot_be_created_without_provenance():
    with pytest.raises(IntegrityError, match="provenance"):
        train_bundle(_real_study(), "real_pilot", "spacy")
    s = _real_study()
    prov = make_provenance(s, "real_pilot", "spacy", CFG, None, None, None)   # hashes missing
    with pytest.raises(IntegrityError, match="empty"):
        train_bundle(s, "real_pilot", "spacy", provenance=prov)


def test_real_bundle_round_trip_keeps_provenance(tmp_path):
    s = _real_study()
    prov = make_provenance(s, "real_pilot", "spacy", CFG, SHA, "d" * 64, None)
    b = train_bundle(s, "real_pilot", "spacy", provenance=prov)
    save_bundle(b, tmp_path / "b.pkl"); b2 = load_bundle(tmp_path / "b.pkl")
    p = b2.provenance
    for k in ("evidence", "dataset_sha256", "pilot_trajectory_sha256", "model", "prompt_version", "seed", "temperature",
              "timeout_s", "n_pilot_tasks", "n_main_tasks", "n_train", "n_val", "n_test", "nlp_kind", "config_hash", "created"):
        assert k in p
    assert p["evidence"] == "real_pilot" and p["dataset_sha256"] == SHA and p["config_hash"] == config_hash(CFG)
    assert (p["n_train"], p["n_val"], p["n_test"]) == (len(s.train), len(s.val), len(s.test))
    assert SHA[:12] in provenance_summary(p) and CFG.model in provenance_summary(p)


def test_synthetic_bundle_gets_auto_provenance_and_summary(tmp_path):
    t, l, o, pos, pilot = synthetic_study_inputs(200, 10, 1)
    b = train_bundle(Study(t, l, o, pos, pilot, RegexNLP(), factory=StubFactory()), "synthetic", "regex")
    save_bundle(b, tmp_path / "s.pkl"); b2 = load_bundle(tmp_path / "s.pkl")
    assert b2.provenance["evidence"] == "synthetic" and "SYNTHETIC" in provenance_summary(b2.provenance)


def test_loading_real_bundle_without_provenance_is_refused(tmp_path):
    t, l, o, pos, pilot = synthetic_study_inputs(200, 10, 1)
    b = train_bundle(Study(t, l, o, pos, pilot, RegexNLP(), factory=StubFactory()), "synthetic", "regex")
    b.source, b.provenance = "real_main", None          # forged label
    with open(tmp_path / "f.pkl", "wb") as f: pickle.dump(b, f)
    with pytest.raises(IntegrityError):
        load_bundle(tmp_path / "f.pkl")
    with pytest.raises(IntegrityError, match="says"):
        assert_provenance({"evidence": "synthetic"} | {k: 1 for k in ("dataset_sha256", "pilot_trajectory_sha256", "main_trajectory_sha256", "model", "prompt_version", "seed", "temperature", "timeout_s", "n_pilot_tasks", "n_main_tasks", "n_train", "n_val", "n_test", "nlp_kind", "config_hash", "created")}, "real_main")


def test_ui_and_cli_show_provenance(tmp_path):
    import threading, urllib.request
    from router.chat_ui import App, make_server
    from router.serve import load_corpus
    from test_serve import CORPUS, _bundle
    app = App(_bundle(), load_corpus(CORPUS), RegexNLP(), Config())
    srv = make_server(app, "127.0.0.1", 0); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        info = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/info").read())["router"]
        assert info["label"] == "Synthetic demonstration" and "SYNTHETIC" in info["provenance"] and info["train_tasks"] > 0 and info["model"]
        html = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/").read().decode()
        assert "i.router.provenance" in html and "i.router.model" in html
    finally:
        srv.shutdown()


# ---------- health modes ----------
class FakeEnv(Env):
    def __init__(self, files=(), models=("qwen2.5:3b-instruct-q4_K_M",), modules=None, py=(3, 12, 1), traj_err=None):
        self.files, self.models, self.py, self.traj_err = set(files), models, py, traj_err
        self.modules = modules if modules is not None else {"numpy", "pandas", "sklearn", "matplotlib", "requests", "rank_bm25", "spacy", "langgraph"}
    def py_version(self): return self.py
    def has_module(self, n): return n in self.modules
    def spacy_model(self, name="en_core_web_sm"): return "spacy" in self.modules
    def exists(self, p): return str(p) in self.files
    def ollama_models(self, url): return None if self.models is None else list(self.models)
    def validate(self, scope, data, cfg): return self.traj_err


def _fails(checks): return {c.name for c in checks if c.tag == "FAIL"}


def test_real_pilot_does_not_require_trajectory_files():
    checks = run_checks("real-pilot", FakeEnv(files={"d.json"}), CFG, "d.json")
    assert not _fails(checks) and not any("trajector" in c.name for c in checks)


def test_real_pilot_requires_dataset_ollama_model_spacy():
    assert "HotpotQA file" in _fails(run_checks("real-pilot", FakeEnv(), CFG, "d.json"))
    assert "ollama" in _fails(run_checks("real-pilot", FakeEnv(files={"d.json"}, models=None), CFG, "d.json"))
    assert f"model {CFG.model}" in _fails(run_checks("real-pilot", FakeEnv(files={"d.json"}, models=["other"]), CFG, "d.json"))
    f = _fails(run_checks("real-pilot", FakeEnv(files={"d.json"}, modules={"numpy", "pandas", "sklearn", "matplotlib", "requests", "rank_bm25"}), CFG, "d.json"))
    assert {"spacy", "en_core_web_sm"} <= f


def test_python_312_accepted_python_310_rejected():
    assert "python" not in _fails(run_checks("demo", FakeEnv(py=(3, 12, 0)), CFG))
    assert "python" not in _fails(run_checks("demo", FakeEnv(py=(3, 13, 1)), CFG))
    assert "python" in _fails(run_checks("demo", FakeEnv(py=(3, 10, 12)), CFG))


def test_real_main_needs_validated_pilot_but_not_main_file():
    ok = run_checks("real-main", FakeEnv(files={"d.json"}), CFG, "d.json")
    assert not _fails(ok)
    bad = run_checks("real-main", FakeEnv(files={"d.json"}, traj_err="pilot incomplete"), CFG, "d.json")
    assert "pilot trajectories complete and consistent" in _fails(bad)


def test_real_experiment_needs_validated_trajectories_not_ollama():
    c = run_checks("real-experiment", FakeEnv(files={"d.json"}, models=None), CFG, "d.json", "pilot")
    assert not _fails(c) and not any(x.name == "ollama" for x in c)
    c = run_checks("real-experiment", FakeEnv(files={"d.json"}, traj_err="missing P3"), CFG, "d.json", "main")
    assert "validated trajectories (scope=main)" in _fails(c)


def test_demo_mode_needs_no_dataset_or_ollama():
    c = run_checks("demo", FakeEnv(models=None), CFG)
    assert not any(x.name in ("ollama", "HotpotQA file") for x in c)


def test_real_pilot_script_uses_real_pilot_health_mode():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "scripts" / "real_pilot.py").read_text()
    assert '"--mode", "real-pilot"' in src and "--target" not in src and "mock" not in src.lower().replace("mock llm", "")
