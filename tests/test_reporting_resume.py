"""Final reporting and resume safeguards (D-035): plain status statements, reduced-scope banner, main comparisons with
paired CIs and no significance verdict, non-ok records always fail, no test-set leakage into model selection,
extension without re-running records, and a crash-truncated file is never appended to.
Fixture data only: fake LLM, generated rows. No network, no real model."""
import json
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import StubFactory, make_world
from router.data import EvalLabels
from router.experiments import Study, build_policies, e3_baselines, run_all, select_window
from router.features import RegexNLP
from router.integrity import IntegrityError, scope_banner, status_sentences, validate_main_prefix
from router.outcomes import Outcome, outcomes_from_records
from router.real import load_real_study, write_report
from router.runner import existing_ids
from router.schema import Status, TrajectoryRecord
from test_main_safety import CFG, _collect_main, _answer_llm, _mpos, _sample, _world_with_invalid

ROOT = Path(__file__).resolve().parents[1]


def _sb(p1_inv=18, timeout=0, error=0):
    blk = lambda inv, to=0, er=0: {"records": 300, "ok": 300 - inv - to - er, "invalid_output": inv, "timeout": to,
                                   "error": er, "invalid_output_rate": inv / 300}
    by = {"P1": blk(p1_inv), "P2": blk(0, timeout), "P3": blk(0, 0, error)}
    tot = {k: sum(d[k] for d in by.values()) for k in ("records", "ok", "invalid_output", "timeout", "error")}
    return {"overall": {**tot, "invalid_output_rate": tot["invalid_output"] / tot["records"]}, "by_workflow": by}


# ---------- 1/2. plain status statements and scope banner ----------
def test_status_sentences_for_the_300_task_counts():
    s = "\n".join(status_sentences(_sb()))
    assert "900 trajectory records: 882 completed with status ok" in s
    assert "18 invalid_output, 0 timeout, 0 error" in s
    assert "none is converted into an answer" in s and "failed outcome (F1 0, success 0)" in s
    assert "P1 6.0% (18/300), P2 0.0% (0/300), P3 0.0% (0/300)" in s
    assert "P1 has a higher invalid-output rate than P2 and P3" in s
    assert "No timeouts and no runtime errors occurred." in s


def test_status_sentences_never_claim_no_timeouts_when_there_were_some():
    s = "\n".join(status_sentences(_sb(timeout=2, error=1)))
    assert "No timeouts" not in s and "Timeouts: 2; runtime errors: 1" in s
    s0 = "\n".join(status_sentences(_sb(p1_inv=0)))
    assert "No workflow produced invalid output" in s0 and "higher invalid-output rate" not in s0


def test_scope_banner_labels_every_stage_below_the_full_stream():
    from router.config import CFG as REAL
    for n in (300, 600):
        b = " ".join(scope_banner("real_main", n, REAL))
        assert "REDUCED-SCOPE, EXPLORATORY INTERIM RUN" in b and f"first {n} of 1200" in b and "below the proposal" in b
        assert "nothing here shows that the router is superior" in b
    assert "at or above the proposal minimum" in " ".join(scope_banner("real_main", 900, REAL))
    assert scope_banner("real_main", 1200, REAL) == []
    assert "EXPLORATORY PILOT" in " ".join(scope_banner("real_pilot", 50, REAL))


def test_reduced_scope_report_and_summary_state_status_and_comparisons(tmp_path):
    data, pil, main = _world_with_invalid(tmp_path)
    study, rep = load_real_study(data, main, pil, "real_main", CFG, nlp=RegexNLP(), main_limit=30)
    run_all(study, tmp_path / "out", 200, evidence="real_main")
    summ = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    report = write_report(tmp_path / "out", "real_main", study, rep, CFG).read_text(encoding="utf-8")
    for doc in (summ, report):
        assert "REDUCED-SCOPE, EXPLORATORY INTERIM RUN" in doc and "first 30 of 60" in doc
        assert "90 trajectory records" in doc and "none is converted into an answer" in doc
        assert ("No timeouts and no runtime errors occurred." in doc)
    assert "## Main comparisons" in summ
    for b in ("always-P1", "always-P2", "always-P3"):
        for replay in ("full-information", "deployed"):
            assert any(l.startswith(f"| router - {b} | {replay} |") for l in summ.splitlines()), (b, replay)
    low = summ.lower() + report.lower()
    assert "statistically significant" not in low and "router is superior" not in low.replace(
        "shows that the router is superior", "")


# ---------- 3. invalid outputs always fail; no test-set leakage ----------
def test_non_ok_record_never_counts_as_success_even_if_edited(tmp_path):
    data, pil, main = _world_with_invalid(tmp_path)
    r = TrajectoryRecord.from_json_line(main.read_text().splitlines()[0])
    for st in (Status.INVALID_OUTPUT, Status.TIMEOUT, Status.ERROR):
        forged = replace(r, status=st, predicted_answer="yes", f1=1.0, exact_match=1)
        o = outcomes_from_records([forged])[r.task_id][r.workflow.value]
        assert (o.success, o.f1, o.em, o.failed) == (0, 0.0, 0, 1)


def _study(outcomes=None):
    tasks, outs, pos = make_world(150)
    labels = {t.task_id: EvalLabels(t.task_id, "x", (), "bridge", "hard") for t in tasks}
    return Study(tasks, labels, outcomes or outs, pos, [outs[t.task_id] for t in tasks[:5]], RegexNLP(),
                 factory=StubFactory()), outs


def test_test_outcomes_do_not_influence_any_selection_or_fit():
    s, outs = _study()
    w, score = select_window(s)
    r = s.fit_router(w)
    # Flip the TEST outcomes from step k on (success, F1, cost) and rebuild. Nothing selected or fitted may change,
    # and no decision at test steps 0..k may change (step k's history holds only steps < k, as in deployment;
    # later steps legitimately see earlier test outcomes as rolling history).
    k = len(s.test) // 2
    flipped = dict(outs)
    for t in s.test[k:]:
        flipped[t] = {wf: Outcome(1 - o.success, 1.0 - o.f1, 1 - o.em, o.status, o.tokens * 3 + 7, o.latency * 2 + 1,
                                  o.rejected) for wf, o in outs[t].items()}
    s2, _ = _study(flipped)
    assert s2.test == s.test and s2.norm == s.norm
    w2, score2 = select_window(s2)
    r2 = s2.fit_router(w2)
    assert (w2, score2) == (w, score) and (r2.lam, r2.mu) == (r.lam, r.mu)
    seen = s.train + s.val + s.test[: k + 1]
    assert (r.choose(s.X(w)[s.rows(seen)]) == r2.choose(s2.X(w)[s2.rows(seen)])).all()
    assert (s.X(w)[s.rows(seen)] == s2.X(w)[s2.rows(seen)]).all()


def test_all_policies_are_evaluated_on_the_same_test_tasks():
    s, _ = _study()
    w, _ = select_window(s)
    pols, _, lam, mu = build_policies(s, w)
    for mode in ("full", "deployed"):
        _, _, runs = e3_baselines(s, w, pols, lam, mu, mode, 50)
        assert all(list(df.task_id) == list(s.test) for df in runs.values())


# ---------- 5. resume: extension, no re-runs, damaged file ----------
def test_extension_does_not_rerun_or_rewrite_existing_records(tmp_path):
    data, sha, s = _sample(tmp_path)
    out, _ = _collect_main(tmp_path, s, sha, 15)
    before = out.read_text()
    from router.integrity import prepare_meta
    from router.runner import run_stream
    llm = _answer_llm()
    items = [(t, l, s.stream_position[t.task_id]) for t, l in s.main]
    prepare_meta(out, "main", sha, len(items), CFG)
    run_stream([it for it in items if it[2] < 15], llm, out, CFG)
    assert llm.calls == 0 and out.read_text() == before                  # same stage again: no model call at all
    n = run_stream([it for it in items if it[2] < 30], llm, out, CFG)
    assert n == 45 and out.read_text().startswith(before)                # existing bytes untouched, only appended
    new_tasks = {TrajectoryRecord.from_json_line(l).task_id for l in out.read_text()[len(before):].splitlines()}
    assert all(15 <= s.stream_position[t] < 30 for t in new_tasks)
    validate_main_prefix(out, _mpos(s), 30, sha, CFG)


def test_truncated_last_line_stops_resume_and_recovers_cleanly(tmp_path):
    data, sha, s = _sample(tmp_path)
    out, _ = _collect_main(tmp_path, s, sha, 5)
    full = out.read_text()
    out.write_text(full + full.splitlines()[0][:40])                       # crash mid-write: half a record, no newline
    with pytest.raises(IntegrityError, match="LAST line"):
        existing_ids(out)
    with pytest.raises(IntegrityError, match="LAST line"):
        _collect_main(tmp_path, s, sha, 10)
    assert out.read_text().endswith(full.splitlines()[0][:40])            # nothing appended to the damaged file
    with pytest.raises(IntegrityError):
        validate_main_prefix(out, _mpos(s), 5, sha, CFG)                 # never accepted as complete
    out.write_text(full)                                                  # operator removes only the partial line
    _, n = _collect_main(tmp_path, s, sha, 10)
    assert n == 15
    validate_main_prefix(out, _mpos(s), 10, sha, CFG)


def test_missing_final_newline_stops_resume(tmp_path):
    data, sha, s = _sample(tmp_path)
    out, _ = _collect_main(tmp_path, s, sha, 3)
    out.write_text(out.read_text().rstrip("\n"))
    with pytest.raises(IntegrityError, match="newline"):
        existing_ids(out)


def test_corrupt_middle_line_is_reported_by_line_number(tmp_path):
    data, sha, s = _sample(tmp_path)
    out, _ = _collect_main(tmp_path, s, sha, 3)
    lines = out.read_text().splitlines(); lines[2] = "{broken"
    out.write_text("\n".join(lines) + "\n")
    with pytest.raises(IntegrityError, match="line 3 "):
        existing_ids(out)


# ---------- regression on the real stage-1 outputs (skipped if they are not present) ----------
@pytest.mark.skipif(not (ROOT / "results/real_main_n300/REPORT.md").exists(), reason="real stage-1 outputs absent")
def test_real_stage1_report_states_the_required_facts():
    rep = (ROOT / "results/real_main_n300/REPORT.md").read_text(encoding="utf-8")
    summ = (ROOT / "results/real_main_n300/summary.md").read_text(encoding="utf-8")
    cfgj = json.loads((ROOT / "results/real_main_n300/config.json").read_text(encoding="utf-8"))
    o = cfgj["record_status"]["overall"]
    assert (o["records"], o["ok"], o["invalid_output"], o["timeout"], o["error"]) == (900, 882, 18, 0, 0)
    for doc in (rep, summ):
        assert "REDUCED-SCOPE, EXPLORATORY INTERIM RUN" in doc
        assert "900 trajectory records: 882 completed with status ok" in doc and "18 invalid_output" in doc
        assert "none is converted into an answer" in doc
        assert "P1 has a higher invalid-output rate than P2 and P3" in doc
        assert "No timeouts and no runtime errors occurred." in doc
    assert "| router - always-P1 | full-information | 60 |" in summ
