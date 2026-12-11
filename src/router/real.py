"""Build a Study from REAL data (HotpotQA file + logged trajectories), failing loudly if anything is missing."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

from .config import CFG, Config
from .data import build_sample, load_hotpot
from .experiments import Study
from .integrity import (DISPLAY, IntegrityError, display_label, make_provenance, provenance_summary,
                        validate_collection_files, validate_hotpot_file, validate_main_prefix,
                        collection_provenance, scope_banner, status_breakdown, status_sentences,
                        status_table_md)
from .outcomes import outcomes_from_records


def require_spacy():
    from .features import SpacyNLP
    try:
        return SpacyNLP()
    except Exception as e:  # noqa: BLE001
        raise IntegrityError(
            f"spaCy model unavailable ({type(e).__name__}: {e}). Real evidence needs it: "
            "python -m pip install spacy && python -m spacy download en_core_web_sm") from e


def analysis_environment(nlp=None) -> dict:
    """Software used for THIS analysis (training/experiments). Collection-time facts live in collection metadata."""
    import platform, sys
    env = {"python": sys.version.split()[0], "os": platform.platform()}
    try:
        import spacy
        env["spacy_version"] = spacy.__version__
    except Exception:  # noqa: BLE001
        env["spacy_version"] = None
    meta = getattr(getattr(nlp, "nlp", None), "meta", None) or {}
    env["spacy_model"] = f"{meta.get('lang', '?')}_{meta.get('name', '?')}-{meta.get('version', '?')}" if meta else None
    try:
        import sklearn, numpy
        env["sklearn_version"], env["numpy_version"] = sklearn.__version__, numpy.__version__
    except Exception:  # noqa: BLE001
        pass
    return env


def load_real_study(data, main, pilot, evidence: str, cfg: Config = CFG, nlp=None,
                    main_limit: Optional[int] = None) -> Tuple[Study, dict]:
    """evidence: 'real_main' (1,200-task stream, pilot seeds history) or 'real_pilot' (50 pilot tasks only).
    Returns (study, reports); reports carries the hashes needed for bundle provenance."""
    if evidence not in ("real_main", "real_pilot"):
        raise IntegrityError(f"evidence must be real_main or real_pilot, got {evidence!r}")
    manifest = validate_hotpot_file(data, cfg=cfg)
    nlp = nlp or require_spacy()
    sample = build_sample(load_hotpot(data), cfg.n_main, cfg.n_pilot, cfg.seed)
    pilot_pos = {t.task_id: i for i, (t, _) in enumerate(sample.pilot)}
    prows, prep = validate_collection_files(pilot, pilot_pos, "pilot", "pilot", manifest["sha256"], cfg=cfg)
    pil_out = outcomes_from_records(prows)
    reports = {"dataset": manifest, "pilot": {k: v for k, v in prep.items() if k != "complete_task_ids"}}
    reports["pilot"]["collection"] = collection_provenance(pilot, prows)
    reports["analysis_env"] = analysis_environment(nlp)
    if evidence == "real_pilot":
        tasks = [t for t, _ in sample.pilot]
        labels = {t.task_id: l for t, l in sample.pilot}
        return Study(tasks, labels, {t: pil_out[t] for t in pilot_pos}, pilot_pos, [], nlp, cfg), reports
    if not main:
        raise IntegrityError("real_main needs the main trajectory file.")
    mpos = {t.task_id: sample.stream_position[t.task_id] for t, _ in sample.main}
    if main_limit is None:
        mrows, mrep = validate_collection_files(main, mpos, "main", "main", manifest["sha256"],
                                                min_complete=cfg.min_viable, cfg=cfg)
    else:   # reduced scope (D-032): the first main_limit stream tasks, all complete
        mrows, mrep = validate_main_prefix(main, mpos, main_limit, manifest["sha256"], cfg=cfg)
    complete = set(mrep["complete_task_ids"])
    reports["main"] = {k: v for k, v in mrep.items() if k != "complete_task_ids"}
    reports["main"]["collection"] = collection_provenance(main, mrows)
    mo = outcomes_from_records(mrows)
    tasks = [t for t, _ in sample.main if t.task_id in complete]
    study = Study(tasks, {t.task_id: l for t, l in sample.main}, {k: mo[k] for k in complete},
                  {t.task_id: mpos[t.task_id] for t in tasks}, [pil_out[t.task_id] for t, _ in sample.pilot], nlp, cfg)
    return study, reports


def provenance_for(study: Study, reports: dict, evidence: str, nlp_kind: str, cfg: Config = CFG) -> dict:
    prov = make_provenance(study, evidence, nlp_kind, cfg, reports["dataset"]["sha256"],
                           reports["pilot"]["trajectory_sha256"],
                           reports.get("main", {}).get("trajectory_sha256"))
    if reports.get("main", {}).get("scope"):
        prov["main_scope"] = reports["main"]["scope"]
    colls = [reports[k]["collection"] for k in ("pilot", "main") if k in reports and "collection" in reports[k]]
    prov["collection_pilot"] = reports["pilot"].get("collection")
    prov["collection_main"] = reports.get("main", {}).get("collection")
    prov["model_digests"] = sorted({d for c in colls for d in (c.get("model_digests") or [])}) or None
    prov["ollama_versions"] = sorted({v for c in colls for v in (c.get("ollama_versions") or [])}) or None
    prov["analysis_env"] = reports.get("analysis_env")
    prov["record_status"] = status_breakdown(study.outcomes)
    return prov


def write_report(outdir, evidence: str, study: Study, reports: dict, cfg: Config = CFG) -> Path:
    """REPORT.md: a clearly labelled pointer sheet. It states no finding; numbers live in summary.md and the CSVs."""
    prov = provenance_for(study, reports, evidence, type(study.nlp).__name__.replace("NLP", "").lower() or "spacy", cfg)
    sb = status_breakdown(study.outcomes)
    lines = [f"# {display_label(evidence).upper()}", ""] + scope_banner(evidence, len(study.tasks), cfg) + [
             "This report records WHAT WAS RUN. It states no finding; read `summary.md` (section \"Main comparisons\") "
             "and the CSVs for numbers with paired 95% confidence intervals.", "",
             "## Record status in brief"] + status_sentences(sb) + ["",
             f"- Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"- Provenance: {provenance_summary(prov)}",
             f"- Tasks analysed: {len(study.tasks)} (split {len(study.train)}/{len(study.val)}/{len(study.test)})",
             f"- Trajectory records: {3 * len(study.tasks)} (P1, P2, P3 per task)",
             f"- Collection status counts: pilot {reports['pilot']['status_counts']}"
             + (f"; main {reports['main']['status_counts']}" if 'main' in reports else ""), "",
             "## Record status of the analysed tasks (non-ok = failed outcome, F1 0; never converted to an answer)"]
    lines += status_table_md(sb) + [""]
    lines += ["## Provenance", f"- Configured model tag: {cfg.model}; endpoint {cfg.ollama_url} (local only)",
              f"- Prompt version {cfg.prompt_version}; seed {cfg.seed}; temperature {cfg.temperature}; timeout {cfg.timeout_s} s",
              f"- Dataset SHA-256: {reports['dataset']['sha256']}"]
    for k in ("pilot", "main"):
        if k in reports:
            c = reports[k].get("collection", {})
            lines += [f"- {k} trajectories SHA-256: {reports[k]['trajectory_sha256']}; records {reports[k]['n_records']}; "
                      f"first/last record {c.get('first_record_utc')} / {c.get('last_record_utc')}",
                      f"  - model digest(s): {c.get('model_digests')}; Ollama version(s): {c.get('ollama_versions')}; "
                      f"sessions logged: {c.get('n_sessions_logged')}, observations: {c.get('n_observations')}"
                      + (f" ({c['session_log_note']})" if c.get("session_log_note") else ""),
                      f"  - agent config: {c.get('agent_config')}; retries per record: {c.get('retries')} (one attempt each)"]
    lines += [f"- Analysis environment: {reports.get('analysis_env')}", ""]
    scope = reports.get("main", {}).get("scope")
    if scope:
        lines += [f"Scope (D-032): {scope}. See the banner at the top.", ""]
    lines += ["Files: E1_characterisation.csv, E2_learning_curve.csv, E3_baselines_*.csv, E4_*.csv, E5_*.csv, *.png, config.json."]
    p = Path(outdir) / "REPORT.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
