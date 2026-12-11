"""Evidence-integrity layer: explicit failures instead of silent fallbacks.

Everything that decides "is this real evidence?" lives here so scripts and tests share one rule set.
Evidence labels: "synthetic" (mechanism demo), "real_pilot" (50-task pilot, exploratory), "real_main".
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .config import CFG, Config
from .schema import TrajectoryRecord, Workflow

EVIDENCE_LABELS = ("synthetic", "real_pilot", "real_main")
WORKFLOWS = ("P1", "P2", "P3")
DISPLAY = {"synthetic": "Synthetic demonstration", "real_pilot": "Real pilot (exploratory)",
           "real_main": "Real main experiment"}
QTYPES = {"bridge", "comparison"}
LEVELS = {"easy", "medium", "hard"}


class IntegrityError(RuntimeError):
    """Raised when evidence would be incomplete, synthetic, or otherwise not what it claims to be."""


def is_real(source: str) -> bool:
    return source in ("real_pilot", "real_main")


def display_label(source: str) -> str:
    return DISPLAY.get(source, f"UNKNOWN evidence label {source!r}")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- dataset
def validate_hotpot_file(path, require_full: bool = False, cfg: Config = CFG) -> dict:
    """Schema-check a HotpotQA distractor-setting JSON. Raises IntegrityError with a list of problems."""
    p = Path(path)
    if not p.exists():
        raise IntegrityError(
            f"Dataset file not found: {p}. Download the HotpotQA distractor TRAIN file "
            "(hotpot_train_v1.1.json; the CMU host is gone, see scripts/convert_hf_parquet.py) and pass its path.")
    try:
        rows = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise IntegrityError(f"{p} is not valid JSON: {e}") from e
    if not isinstance(rows, list) or not rows:
        raise IntegrityError(f"{p}: expected a non-empty JSON list of questions")
    problems: List[str] = []
    ids, types, levels, ctx_sizes = set(), Counter(), Counter(), Counter()
    for i, r in enumerate(rows):
        where = f"row {i}"
        miss = [k for k in ("_id", "question", "answer", "supporting_facts", "context", "type", "level") if k not in r]
        if miss:
            problems.append(f"{where}: missing {miss}"); continue
        if r["_id"] in ids:
            problems.append(f"{where}: duplicate _id {r['_id']}")
        ids.add(r["_id"])
        titles = []
        for c in r["context"]:
            if not (isinstance(c, (list, tuple)) and len(c) == 2 and isinstance(c[1], list)):
                problems.append(f"{where}: malformed context entry"); break
            titles.append(c[0])
        ctx_sizes[len(titles)] += 1
        # The official train split has ~0.9% questions with 2-9 paragraphs (D-027): valid, counted, excluded from sampling.
        if not 1 <= len(titles) <= 10:
            problems.append(f"{where}: {len(titles)} paragraphs (distractor setting has at most 10)")
        sf_titles = {t for t, _ in r["supporting_facts"]}
        if not sf_titles <= set(titles):
            problems.append(f"{where}: supporting_facts title not in context")
        if r["type"] not in QTYPES:
            problems.append(f"{where}: type {r['type']!r}")
        if r["level"] not in LEVELS:
            problems.append(f"{where}: level {r['level']!r}")
        types[r["type"]] += 1; levels[r["level"]] += 1
        if len(problems) > 20:
            break
    if problems:
        raise IntegrityError("Dataset schema problems (first 20): " + "; ".join(problems[:20]))
    need = cfg.n_main + cfg.n_pilot
    if len(rows) < need:
        raise IntegrityError(f"Dataset has {len(rows)} questions; need >= {need} (main + pilot).")
    if require_full and len(rows) < 80_000:
        raise IntegrityError(f"{len(rows)} rows: this does not look like the full official train split (~90k).")
    return {"path": str(p), "sha256": sha256_file(p), "n_questions": len(rows),
            "types": dict(types), "levels": dict(levels), "paragraphs_per_question": dict(ctx_sizes),
            "n_eligible_10_paragraphs": ctx_sizes[10]}


# ---------------------------------------------------------------- collection
def read_records(path) -> List[TrajectoryRecord]:
    p = Path(path)
    if not p.exists():
        raise IntegrityError(f"Trajectory file not found: {p}. Run scripts/collect.py first.")
    out = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(TrajectoryRecord.from_json_line(line))
            except Exception as e:  # noqa: BLE001
                raise IntegrityError(f"{p}:{n}: invalid trajectory record ({e})") from e
    return out


def validate_collection(records: Sequence[TrajectoryRecord], expected_ids: Dict[str, int], label: str,
                        min_complete: Optional[int] = None, cfg: Config = CFG, strict: bool = True) -> dict:
    """Check logged trajectories against the sample they should cover.

    expected_ids maps task_id -> stream_position. Strict mode raises unless EVERY expected task has
    all of P1/P2/P3 (or, for the main stream, at least `min_complete` do).
    """
    problems: List[str] = []
    seen: Dict[str, TrajectoryRecord] = {}
    per_task: Dict[str, set] = {}
    for r in records:
        if r.record_id in seen:
            problems.append(f"duplicate record {r.record_id}")
        seen[r.record_id] = r
        if r.task_id not in expected_ids:
            problems.append(f"{r.record_id}: task not in the {label} sample"); continue
        if r.stream_position != expected_ids[r.task_id]:
            problems.append(f"{r.record_id}: stream_position {r.stream_position} != {expected_ids[r.task_id]}")
        if r.model == "synthetic" or r.model.startswith("mock"):
            problems.append(f"{r.record_id}: model {r.model!r} is not a real model")
        if r.model != cfg.model:
            problems.append(f"{r.record_id}: model {r.model!r} != configured {cfg.model!r}")
        if r.prompt_version != cfg.prompt_version:
            problems.append(f"{r.record_id}: prompt_version {r.prompt_version!r} != {cfg.prompt_version!r}")
        if r.seed != cfg.seed:
            problems.append(f"{r.record_id}: seed {r.seed} != {cfg.seed}")
        per_task.setdefault(r.task_id, set()).add(r.workflow.value)
    complete = sorted(t for t, w in per_task.items() if w == set(WORKFLOWS))
    incomplete = sorted(set(expected_ids) - set(complete))
    missing = Counter()
    for t in incomplete:
        for w in WORKFLOWS:
            if w not in per_task.get(t, set()):
                missing[w] += 1
    status = Counter(r.status.value for r in records)
    report = {"label": label, "n_records": len(records), "n_expected_tasks": len(expected_ids),
              "n_complete_tasks": len(complete), "n_incomplete_tasks": len(incomplete),
              "missing_by_workflow": dict(missing), "status_counts": dict(status),
              "problems": problems[:50], "complete_task_ids": complete,
              "incomplete_task_ids_head": incomplete[:20]}
    if strict:
        need = len(expected_ids) if min_complete is None else min_complete
        errs = list(problems[:10])
        if len(complete) < need:
            errs.append(f"only {len(complete)} of {len(expected_ids)} tasks have all of P1/P2/P3 (need {need}); "
                        f"missing by workflow: {dict(missing)}. Re-run scripts/collect.py (it resumes).")
        if errs:
            raise IntegrityError(f"{label} collection is not usable: " + " | ".join(errs))
    return report


# ---------------------------------------------------------------- study / bundle guards
def assert_real_study(study, nlp_kind: str) -> None:
    """Refuse to treat a synthetic or regex-featured Study as real evidence."""
    if any(l.level == "synthetic" for l in study.labels.values()):
        raise IntegrityError("Study contains SYNTHETIC tasks; cannot be used as real evidence.")
    if nlp_kind != "spacy":
        raise IntegrityError("Real evidence requires spaCy features (python -m spacy download en_core_web_sm); "
                             f"got nlp_kind={nlp_kind!r}.")


def assert_bundle_real(bundle, what: str = "this operation") -> None:
    if not is_real(bundle.source):
        raise IntegrityError(f"{what} requires a bundle trained on real trajectories; "
                             f"bundle source is {bundle.source!r} ({display_label(bundle.source)}).")


def write_run_config(outdir, evidence: str, extra: Optional[dict] = None, cfg: Config = CFG) -> dict:
    if evidence not in EVIDENCE_LABELS:
        raise IntegrityError(f"unknown evidence label {evidence!r}")
    d = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.__dict__.items()}
    d = {"evidence": evidence, "evidence_display": display_label(evidence), "config": d, **(extra or {})}
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(d, indent=2, default=str), encoding="utf-8")
    return d


# ---------------------------------------------------------------- collection metadata (provenance)
META_SCHEMA = 1
META_REQUIRED = ("schema", "mode", "model", "prompt_version", "seed", "temperature", "timeout_s",
                 "dataset_sha256", "n_tasks", "n_records_expected")


# Settings that change agent behaviour and must stay fixed for a whole collection (D-033). Checked on every resume.
def agent_config(cfg: Config = CFG) -> dict:
    return {"p1_max_tool_steps": cfg.p1_max_tool_steps, "p2_max_subquestions": cfg.p2_max_subquestions,
            "search_k": cfg.search_k, "ollama_url": cfg.ollama_url}


def meta_path(jsonl) -> Path:
    return Path(jsonl).with_suffix(".meta.json")


def config_hash(cfg: Config = CFG) -> str:
    d = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.__dict__.items() if k not in ("data_dir", "results_dir")}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def read_meta(jsonl) -> dict:
    p = meta_path(jsonl)
    if not p.exists():
        raise IntegrityError(f"Collection metadata missing: {p}. Trajectories without provenance are not accepted; "
                             "re-run scripts/collect.py (it writes the metadata) or restore the file.")
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise IntegrityError(f"Collection metadata is corrupt: {p} ({e}).") from e
    if not isinstance(meta, dict):
        raise IntegrityError(f"Collection metadata is corrupt: {p} is not a JSON object.")
    return meta


def validate_meta(meta: dict, mode: str, dataset_sha256: str, expected_tasks: int, cfg: Config = CFG,
                  label: str = "collection") -> None:
    """Fail explicitly if a trajectory file was made from another dataset, config or mode."""
    miss = [k for k in META_REQUIRED if k not in meta]
    if miss:
        raise IntegrityError(f"{label} metadata is incomplete (missing {miss}).")
    want = {"schema": META_SCHEMA, "mode": mode, "model": cfg.model, "prompt_version": cfg.prompt_version,
            "seed": cfg.seed, "temperature": cfg.temperature, "timeout_s": cfg.timeout_s,
            "dataset_sha256": dataset_sha256, "n_tasks": expected_tasks, "n_records_expected": 3 * expected_tasks}
    bad = [f"{k}: logged {meta[k]!r} but expected {v!r}" for k, v in want.items() if meta[k] != v]
    if "agent_config" not in meta:
        bad.append("agent_config: missing (metadata predates D-033; see docs/decision-log.md D-033)")
    elif meta["agent_config"] != agent_config(cfg):
        bad.append(f"agent_config: logged {meta['agent_config']!r} but expected {agent_config(cfg)!r}")
    if bad:
        raise IntegrityError(f"{label} was produced with a different dataset or configuration: " + "; ".join(bad) +
                             ". Collect again with the current settings (move the old files away first).")


def prepare_meta(jsonl, mode: str, dataset_sha256: str, n_tasks: int, cfg: Config = CFG) -> dict:
    """Create the metadata for a new collection, or confirm that an existing one matches (safe resume)."""
    p = meta_path(jsonl)
    if p.exists():
        meta = read_meta(jsonl)
        validate_meta(meta, mode, dataset_sha256, n_tasks, cfg, "existing collection (cannot resume)")
    else:
        if Path(jsonl).exists() and Path(jsonl).stat().st_size > 0:
            raise IntegrityError(f"{jsonl} has records but no metadata file; refusing to append unknown-provenance data. "
                                 "Move it away to start fresh.")
        meta = {"schema": META_SCHEMA, "mode": mode, "model": cfg.model, "prompt_version": cfg.prompt_version,
                "seed": cfg.seed, "temperature": cfg.temperature, "timeout_s": cfg.timeout_s,
                "dataset_sha256": dataset_sha256, "n_tasks": n_tasks, "n_records_expected": 3 * n_tasks,
                "agent_config": agent_config(cfg), "sessions": [],
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    meta["last_started"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def validate_collection_files(jsonl, expected_ids: Dict[str, int], label: str, mode: str, dataset_sha256: str,
                              min_complete: Optional[int] = None, cfg: Config = CFG):
    """Metadata check + record check for one trajectory file. Returns (records, report)."""
    validate_meta(read_meta(jsonl), mode, dataset_sha256, len(expected_ids), cfg, label)
    recs = read_records(jsonl)
    rep = validate_collection(recs, expected_ids, label, min_complete=min_complete, cfg=cfg)
    rep["trajectory_sha256"] = sha256_file(jsonl)
    return recs, rep


def validate_main_prefix(jsonl, stream_ids: Dict[str, int], n: int, dataset_sha256: str, cfg: Config = CFG):
    """Reduced-scope main analysis (D-032). The analysed set is the first `n` tasks of the FIXED 1,200-task stream, and
    every one of them must have P1/P2/P3. Metadata and every record are still checked against the full stream, so
    records collected beyond `n` (a later extension) are allowed and ignored here. Returns (prefix records, report)."""
    if not 1 <= n <= len(stream_ids):
        raise IntegrityError(f"--main-limit must be between 1 and {len(stream_ids)}, got {n}")
    recs, rep = validate_collection_files(jsonl, stream_ids, "main", "main", dataset_sha256, min_complete=0, cfg=cfg)
    prefix = {t for t, p in stream_ids.items() if p < n}
    complete = sorted(set(rep["complete_task_ids"]) & prefix)
    if len(complete) < n:
        raise IntegrityError(f"main collection is not usable: only {len(complete)} of the first {n} stream tasks have all of "
                             f"P1/P2/P3. Re-run: python scripts/collect.py main <data> --limit {n} (it resumes).")
    recs = [r for r in recs if r.task_id in prefix]
    rep.update({"scope": f"first {n} of {len(stream_ids)} stream tasks", "n_scope_tasks": n, "n_scope_records": len(recs),
                "complete_task_ids": complete, "status_counts": dict(Counter(r.status.value for r in recs))})
    return recs, rep


# ---------------------------------------------------------------- collection sessions (D-033)
def start_session(jsonl, env: dict) -> dict:
    """Record one collection session (Ollama version, model digest, Python, OS, start time) in the metadata.
    Refuses to continue if the installed model's digest differs from any earlier session: same tag, different
    weights would silently mix two models in one study. An Ollama version change is recorded and flagged."""
    meta = read_meta(jsonl)
    sessions = meta.setdefault("sessions", [])
    if not env.get("model_digest"):
        raise IntegrityError("Could not read the installed model's digest from Ollama (/api/tags); refusing to collect "
                             "without it.")
    prev = sorted({s.get("model_digest") for s in sessions if s.get("model_digest")})
    if prev and prev != [env["model_digest"]]:
        raise IntegrityError(f"Model digest changed: earlier sessions used {prev}, Ollama now serves "
                             f"{env['model_digest']} for the same tag. Records from two different model builds cannot "
                             "be mixed in one study. Restore the original model, or start a new collection (ask first).")
    versions = sorted({s.get("ollama_version") for s in sessions if s.get("ollama_version")})
    s = {**env, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "ended": None,
         "ollama_version_changed": bool(versions) and versions != [env.get("ollama_version")]}
    sessions.append(s)
    meta_path(jsonl).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return s


def end_session(jsonl, n_new: int, new_status: Dict[str, int], outcome: str) -> None:
    meta = read_meta(jsonl)
    if meta.get("sessions"):
        meta["sessions"][-1].update({"ended": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     "n_new_records": n_new, "new_status_counts": new_status, "outcome": outcome})
        meta_path(jsonl).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def collection_provenance(jsonl, records: Sequence[TrajectoryRecord]) -> dict:
    """What the trajectory file itself can prove: first/last record time, sessions logged, models/versions used.
    Collections made before D-033 have no session log; that is reported as such, never filled in."""
    meta = read_meta(jsonl)
    ts = sorted(r.timestamp for r in records)
    entries = meta.get("sessions") or []
    sess = [s for s in entries if s.get("kind") != "observation"]
    return {"first_record_utc": ts[0] if ts else None, "last_record_utc": ts[-1] if ts else None,
            "n_sessions_logged": len(sess), "n_observations": len(entries) - len(sess),
            "model_digests": sorted({s["model_digest"] for s in entries if s.get("model_digest")}) or None,
            "ollama_versions": sorted({s["ollama_version"] for s in entries if s.get("ollama_version")}) or None,
            "session_log_note": None if sess else (
                "no session log (collected before session logging, D-033)"
                + ("; digest/version are from a labelled operator observation" if entries else "")),
            "retries": 0,  # the runner never retries: one attempt per (task, workflow); failures are recorded
            "agent_config": meta.get("agent_config")}


def status_breakdown(outcomes: Dict[str, Dict[str, object]]) -> dict:
    """Counts and rates of record statuses, overall and per workflow. `outcomes`: task -> workflow -> Outcome."""
    def block(statuses):
        c = Counter(statuses); n = len(statuses)
        d = {"records": n, **{k: c.get(k, 0) for k in ("ok", "invalid_output", "timeout", "error")}}
        d.update({f"{k}_rate": (d[k] / n if n else 0.0) for k in ("ok", "invalid_output", "timeout", "error")})
        return d
    by = {w: block([o[w].status for o in outcomes.values() if w in o]) for w in WORKFLOWS}
    return {"overall": block([o[w].status for o in outcomes.values() for w in WORKFLOWS if w in o]), "by_workflow": by}


def status_table_md(sb: dict) -> List[str]:
    rows = ["| | records | ok | invalid_output | timeout | error | invalid rate |", "|---|---|---|---|---|---|---|"]
    for name, d in [("all", sb["overall"])] + list(sb["by_workflow"].items()):
        rows.append(f"| {name} | {d['records']} | {d['ok']} | {d['invalid_output']} | {d['timeout']} | {d['error']} | "
                    f"{d['invalid_output_rate']:.1%} |")
    return rows


def status_sentences(sb: dict) -> List[str]:
    """Plain statements of the record status, generated from the counts (never hand-written), so every report says
    the same thing: totals, how non-ok records are treated, which workflow fails most, and timeouts/errors."""
    o, by = sb["overall"], sb["by_workflow"]
    out = [f"- {o['records']} trajectory records: {o['ok']} completed with status ok (a parseable final answer, which "
           f"may still be wrong), {o['invalid_output']} invalid_output, {o['timeout']} timeout, {o['error']} error.",
           "- Every non-ok record is a failed outcome (F1 0, success 0). Invalid outputs are kept as recorded failures; "
           "none is converted into an answer, dropped or retried."]
    rates = {w: d["invalid_output_rate"] for w, d in by.items() if d["records"]}
    if rates:
        txt = ", ".join(f"{w} {r:.1%} ({by[w]['invalid_output']}/{by[w]['records']})" for w, r in rates.items())
        top = max(rates.values())
        leaders = [w for w, r in rates.items() if r == top]
        if top == 0:
            out.append(f"- Invalid-output rate by workflow: {txt}. No workflow produced invalid output.")
        elif len(leaders) == 1:
            others = " and ".join(w for w in rates if w != leaders[0])
            out.append(f"- Invalid-output rate by workflow: {txt}. {leaders[0]} has a higher invalid-output rate than "
                       f"{others}.")
        else:
            out.append(f"- Invalid-output rate by workflow: {txt}. Highest rate shared by {', '.join(leaders)}.")
    if o["timeout"] == 0 and o["error"] == 0:
        out.append("- No timeouts and no runtime errors occurred.")
    else:
        out.append(f"- Timeouts: {o['timeout']}; runtime errors: {o['error']} (both counted as failures).")
    return out


def scope_banner(evidence: str, n_tasks: int, cfg: Config = CFG) -> List[str]:
    """Label every real report with what it can and cannot support. Nothing below the full stream is final."""
    if evidence == "real_pilot":
        return [f"**EXPLORATORY PILOT:** {n_tasks} tasks. No significance or generalisation claim is supported; "
                "it checks that the pipeline and logs are sane.", ""]
    if evidence == "real_main" and n_tasks < cfg.n_main:
        floor = (f"below the proposal's minimum viable size ({cfg.min_viable} tasks)" if n_tasks < cfg.min_viable
                 else f"at or above the proposal minimum ({cfg.min_viable}) but not the planned {cfg.n_main}")
        return [f"**REDUCED-SCOPE, EXPLORATORY INTERIM RUN:** first {n_tasks} of {cfg.n_main} stream tasks, {floor}. "
                "Confidence intervals are wide; a non-significant difference is not evidence of no effect, and nothing "
                "here shows that the router is superior to the baselines.", ""]
    return []


# ---------------------------------------------------------------- bundle provenance
PROVENANCE_REQUIRED = ("evidence", "dataset_sha256", "pilot_trajectory_sha256", "main_trajectory_sha256", "model",
                       "prompt_version", "seed", "temperature", "timeout_s", "n_pilot_tasks", "n_main_tasks",
                       "n_train", "n_val", "n_test", "nlp_kind", "config_hash", "created")


def make_provenance(study, evidence: str, nlp_kind: str, cfg: Config = CFG, dataset_sha256: Optional[str] = None,
                    pilot_sha256: Optional[str] = None, main_sha256: Optional[str] = None) -> dict:
    synth = evidence == "synthetic"
    return {"evidence": evidence, "dataset_sha256": dataset_sha256, "pilot_trajectory_sha256": pilot_sha256,
            "main_trajectory_sha256": main_sha256, "model": "synthetic (no model)" if synth else cfg.model,
            "prompt_version": cfg.prompt_version, "seed": cfg.seed, "temperature": cfg.temperature,
            "timeout_s": cfg.timeout_s,
            "n_pilot_tasks": len(study.tasks) if evidence == "real_pilot" else len(study.pilot),
            "n_main_tasks": 0 if evidence == "real_pilot" else len(study.tasks),
            "n_train": len(study.train), "n_val": len(study.val), "n_test": len(study.test),
            "nlp_kind": nlp_kind, "config_hash": config_hash(cfg),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def assert_provenance(prov: Optional[dict], evidence: str) -> None:
    if not isinstance(prov, dict):
        raise IntegrityError(f"A {evidence} bundle must carry provenance (dataset/trajectory hashes, model, seed, ...).")
    miss = [k for k in PROVENANCE_REQUIRED if k not in prov]
    if miss:
        raise IntegrityError(f"Bundle provenance incomplete: missing {miss}.")
    if prov["evidence"] != evidence:
        raise IntegrityError(f"Bundle provenance says {prov['evidence']!r} but bundle source is {evidence!r}.")
    if is_real(evidence):
        need = ["dataset_sha256", "pilot_trajectory_sha256", "model"] + (["main_trajectory_sha256"] if evidence == "real_main" else [])
        empty = [k for k in need if not prov.get(k)]
        if empty:
            raise IntegrityError(f"Real bundle provenance has empty fields: {empty}.")
        if prov["nlp_kind"] != "spacy":
            raise IntegrityError("Real bundle must be built with spaCy features.")


def provenance_summary(prov: Optional[dict]) -> str:
    if not prov:
        return "no provenance recorded (older or missing)"
    if prov.get("evidence") == "synthetic":
        return f"SYNTHETIC generator, seed {prov.get('seed')}; no dataset or model involved"
    sha = lambda x: (x or "none")[:12]
    return (f"model {prov.get('model')}; dataset sha256 {sha(prov.get('dataset_sha256'))}; pilot trajectories "
            f"{sha(prov.get('pilot_trajectory_sha256'))}; main trajectories {sha(prov.get('main_trajectory_sha256'))}; "
            f"seed {prov.get('seed')}; prompt {prov.get('prompt_version')}; "
            f"tasks pilot/main {prov.get('n_pilot_tasks')}/{prov.get('n_main_tasks')}; "
            f"train/val/test {prov.get('n_train')}/{prov.get('n_val')}/{prov.get('n_test')}; features {prov.get('nlp_kind')}"
            + (f"; REDUCED SCOPE: {prov['main_scope']}" if prov.get("main_scope") else "")
            + (f"; model digest {', '.join(d[:12] for d in prov['model_digests'])}" if prov.get("model_digests") else ""))
