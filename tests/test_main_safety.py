"""Main-study safety (D-032, D-033): reporting of invalid outputs, staged collection and extension, resume refusal,
session provenance (model digest), bundle provenance round-trip, and local-only LLM enforcement.
Fixture data only: fake LLM, generated rows. No network, no real model."""
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import make_rows
from router.bundle import load_bundle, save_bundle, train_bundle
from router.config import Config
from router.data import build_sample, load_hotpot
from router.features import RegexNLP
from router.integrity import (IntegrityError, agent_config, end_session, prepare_meta, read_meta, start_session,
                              validate_collection_files, validate_hotpot_file, validate_main_prefix)
from router.llm import FakeLLM, OllamaClient, assert_local_model
from router.real import load_real_study, provenance_for, write_report
from router.runner import run_stream
from router.schema import Status, TrajectoryRecord

CFG = Config(n_main=60, n_pilot=10, min_viable=40)
ROOT = Path(__file__).resolve().parents[1]
ENV = {"model": CFG.model, "ollama_url": CFG.ollama_url, "python": "3.12", "os": "test",
       "ollama_version": "0.40.19", "model_digest": "a" * 64}


def _answer_llm():
    """Answers every step with a final answer, so P1/P2/P3 all complete quickly."""
    def script(msgs):
        last = msgs[-1]["content"]
        return "1. q one" if "sub-questions" in last else ("SUPPORTED" if "supported by the evidence" in last
                                                         else "Final Answer: yes")
    return FakeLLM(script)


def _sample(tmp_path):
    data = tmp_path / "h.json"; data.write_text(json.dumps(make_rows(100)))
    sha = validate_hotpot_file(data, cfg=CFG)["sha256"]
    s = build_sample(load_hotpot(data), CFG.n_main, CFG.n_pilot, CFG.seed)
    return data, sha, s


def _collect_main(tmp_path, s, sha, limit, cfg=CFG):
    """What collect.py main --limit does: full-stream metadata, first `limit` stream tasks, resumable."""
    out = tmp_path / "trajectories_main.jsonl"
    items = [(t, l, s.stream_position[t.task_id]) for t, l in s.main]
    prepare_meta(out, "main", sha, len(items), cfg)
    return out, run_stream([it for it in items if it[2] < limit], _answer_llm(), out, cfg)


def _mpos(s):
    return {t.task_id: s.stream_position[t.task_id] for t, _ in s.main}


# ---------- B. staged collection, extension, refusal ----------
def test_staged_extension_300_600_1200_pattern(tmp_path):
    data, sha, s = _sample(tmp_path)
    out, n1 = _collect_main(tmp_path, s, sha, 15)            # "300"
    assert n1 == 45 and read_meta(out)["n_tasks"] == 60      # metadata records the FULL stream
    validate_main_prefix(out, _mpos(s), 15, sha, CFG)
    with pytest.raises(IntegrityError, match="first 30 stream tasks"):
        validate_main_prefix(out, _mpos(s), 30, sha, CFG)    # a stage that is not finished is never "complete"
    _, again = _collect_main(tmp_path, s, sha, 15)
    assert again == 0                                         # re-running the same stage adds nothing
    _, n2 = _collect_main(tmp_path, s, sha, 30)              # "600": extends, starts at task 16
    assert n2 == 45
    _, n3 = _collect_main(tmp_path, s, sha, 60)              # "1200"
    assert n3 == 90
    recs, rep = validate_collection_files(out, _mpos(s), "main", "main", sha, min_complete=60, cfg=CFG)
    assert len(recs) == 180 and len({r.record_id for r in recs}) == 180 and not rep["problems"]


def test_partial_main_cannot_be_trained_or_reported_as_complete(tmp_path):
    data, sha, s = _sample(tmp_path)
    out, _ = _collect_main(tmp_path, s, sha, 15)
    with pytest.raises(IntegrityError, match="need 40"):     # no --main-limit: the 900-style floor applies
        validate_collection_files(out, _mpos(s), "main", "main", sha, min_complete=CFG.min_viable, cfg=CFG)


@pytest.mark.parametrize("change", [{"temperature": 0.7}, {"seed": 7}, {"timeout_s": 60.0}, {"model": "other:7b"},
                                    {"prompt_version": "v-other"}, {"search_k": 5}, {"p1_max_tool_steps": 6},
                                    {"p2_max_subquestions": 2}])
def test_resume_refused_when_configuration_differs(tmp_path, change):
    data, sha, s = _sample(tmp_path)
    _collect_main(tmp_path, s, sha, 5)
    with pytest.raises(IntegrityError, match="cannot resume"):
        _collect_main(tmp_path, s, sha, 10, cfg=replace(CFG, **change))


def test_resume_refused_for_other_dataset(tmp_path):
    data, sha, s = _sample(tmp_path)
    _collect_main(tmp_path, s, sha, 5)
    with pytest.raises(IntegrityError, match="dataset_sha256"):
        _collect_main(tmp_path, s, "b" * 64, 10)


def test_duplicate_or_conflicting_records_refused(tmp_path):
    data, sha, s = _sample(tmp_path)
    out, _ = _collect_main(tmp_path, s, sha, 15)
    lines = out.read_text().splitlines()
    r = TrajectoryRecord.from_json_line(lines[0])
    conflicting = replace(r, predicted_answer="something else", f1=0.0, exact_match=0)
    out.write_text("\n".join(lines + [conflicting.to_json_line()]) + "\n")
    with pytest.raises(IntegrityError, match="duplicate record"):
        validate_main_prefix(out, _mpos(s), 15, sha, CFG)


# ---------- C. session provenance ----------
def test_session_log_and_model_digest_change_refused(tmp_path):
    data, sha, s = _sample(tmp_path)
    out, _ = _collect_main(tmp_path, s, sha, 2)
    sess = start_session(out, ENV)
    assert not sess["ollama_version_changed"]
    end_session(out, 6, {"ok": 6}, "completed")
    m = read_meta(out)["sessions"][-1]
    assert m["ended"] and m["n_new_records"] == 6 and m["model_digest"] == "a" * 64 and m["outcome"] == "completed"
    assert start_session(out, {**ENV, "ollama_version": "0.41.0"})["ollama_version_changed"]   # recorded, flagged
    with pytest.raises(IntegrityError, match="Model digest changed"):
        start_session(out, {**ENV, "model_digest": "b" * 64})
    with pytest.raises(IntegrityError, match="digest"):
        start_session(out, {**ENV, "model_digest": None})


# ---------- A. reporting with invalid outputs + C. provenance round-trip ----------
def _world_with_invalid(tmp_path):
    data, sha, s = _sample(tmp_path)
    pil = tmp_path / "trajectories_pilot.jsonl"
    prepare_meta(pil, "pilot", sha, len(s.pilot), CFG)
    run_stream([(t, l, i) for i, (t, l) in enumerate(s.pilot)], _answer_llm(), pil, CFG)
    out, _ = _collect_main(tmp_path, s, sha, 60)
    # Two P1 records become invalid_output, exactly as the runner records them (answer None, F1 0).
    lines = out.read_text().splitlines(); n = 0
    for i, l in enumerate(lines):
        r = TrajectoryRecord.from_json_line(l)
        if r.workflow.value == "P1" and n < 2:
            lines[i] = replace(r, status=Status.INVALID_OUTPUT, predicted_answer=None, exact_match=0, f1=0.0).to_json_line()
            n += 1
    out.write_text("\n".join(lines) + "\n")
    return data, pil, out


def test_invalid_outputs_are_reported_not_hidden(tmp_path):
    from router.experiments import run_all
    data, pil, main = _world_with_invalid(tmp_path)
    study, rep = load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP())
    assert rep["main"]["status_counts"] == {"ok": 178, "invalid_output": 2}
    res = run_all(study, tmp_path / "out", 200, evidence="real_main")
    assert res["record_status"]["overall"]["invalid_output"] == 2
    assert res["record_status"]["by_workflow"]["P1"]["invalid_output"] == 2
    cfgj = json.loads((tmp_path / "out" / "config.json").read_text())
    assert cfgj["record_status"]["overall"] == {**cfgj["record_status"]["overall"], "records": 180, "ok": 178,
                                                "invalid_output": 2}
    summ = (tmp_path / "out" / "summary.md").read_text()
    assert "ok 178, invalid_output 2" in summ and "| P1 | 60 | 58 | 2 |" in summ
    e1 = (tmp_path / "out" / "E1_characterisation.csv").read_text().splitlines()
    p1 = [l for l in e1 if l.startswith("P1,all,all")][0]
    assert ",58,2,0,0," in p1                                   # n_ok, n_invalid_output, n_timeout, n_error
    report = write_report(tmp_path / "out", "real_main", study, rep, CFG).read_text()
    assert "| P1 | 60 | 58 | 2 | 0 | 0 | 3.3% |" in report and "retries per record: 0" in report
    paired = (tmp_path / "out" / "E3_paired_deployed.csv").read_text()
    assert "router - always-P1" in paired and "d_success_lo" in paired


def test_bundle_provenance_round_trip(tmp_path):
    data, pil, main = _world_with_invalid(tmp_path)
    start_session(main, ENV)
    study, rep = load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP())
    prov = provenance_for(study, rep, "real_main", "spacy", CFG)
    b = train_bundle(study, "real_main", "spacy", provenance=prov)
    save_bundle(b, tmp_path / "b.pkl")
    p = load_bundle(tmp_path / "b.pkl").provenance
    assert p["model_digests"] == ["a" * 64] and p["ollama_versions"] == ["0.40.19"]
    assert p["record_status"]["overall"]["invalid_output"] == 2 and p["analysis_env"]["python"]
    assert p["collection_main"]["first_record_utc"] and p["collection_main"]["agent_config"] == agent_config(CFG)
    assert p["prompt_version"] == CFG.prompt_version and p["seed"] == CFG.seed


# ---------- E. local-only enforcement ----------
@pytest.mark.parametrize("url", ["http://example.com:11434", "https://localhost:11434", "http://10.0.0.5:11434",
                                 "http://api.openai.com", "http://localhost.evil.com:11434"])
def test_remote_endpoints_refused(url):
    with pytest.raises(IntegrityError, match="not a local Ollama"):
        OllamaClient(CFG.model, url)


@pytest.mark.parametrize("model", ["gpt-oss:120b-cloud", "qwen3-coder:480b-cloud", "deepseek:cloud"])
def test_cloud_models_refused(model):
    with pytest.raises(IntegrityError, match="cloud model"):
        assert_local_model("http://localhost:11434", model)


def test_configured_endpoint_and_model_are_local():
    from router.config import CFG as REAL
    assert_local_model(REAL.ollama_url, REAL.model)
    for u in ("http://localhost:11434", "http://127.0.0.1:11434"):
        assert_local_model(u, REAL.model)


def test_no_cloud_sdk_or_mock_on_the_real_path():
    code = {p: p.read_text(encoding="utf-8") for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py")}
    for p, t in code.items():
        assert not re.search(r"^\s*(import|from)\s+(openai|anthropic|google\.generativeai|cohere|mistralai)\b", t, re.M), p
    real_path = ["scripts/collect.py", "scripts/real_pilot.py", "scripts/real_main.py", "scripts/train_router.py",
                 "scripts/run_experiments.py", "scripts/validate_collection.py", "src/router/runner.py",
                 "src/router/real.py", "src/router/integrity.py"]
    for f in real_path:
        assert "MockLLM" not in (ROOT / f).read_text(encoding="utf-8"), f
    assert "OllamaClient(CFG.model, CFG.ollama_url" in (ROOT / "scripts/collect.py").read_text(encoding="utf-8")
    assert "ensure_ollama(CFG)" in (ROOT / "scripts/collect.py").read_text(encoding="utf-8")
