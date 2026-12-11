"""Environment checks per target. Pure logic: probes are injected through `Env` so it is unit-testable.

Targets:
  demo             mock/synthetic demo (no dataset, no Ollama)
  real-pilot       everything needed to START collecting the pilot: packages, spaCy + model, HotpotQA file,
                   Ollama reachable, configured model installed. Trajectory files are NOT required (collection makes them).
  real-main        real-pilot + a complete, validated pilot trajectory file (it seeds history). The main file may be absent
                   (collection creates it) or partial (collection resumes); if present it must not conflict with the config.
  real-experiment  validated complete trajectories (scope pilot: pilot only; scope main: pilot and main) + spaCy.
                   No Ollama needed: experiments replay logged outcomes.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from .config import CFG, Config

MODES = ("demo", "real-pilot", "real-main", "real-experiment")
MIN_PYTHON = (3, 11)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool

    @property
    def tag(self) -> str:
        return "PASS" if self.ok else ("FAIL" if self.required else "WARN")


class Env:
    """Real probes. Tests subclass or replace methods."""
    def py_version(self): return sys.version_info[:3]
    def has_module(self, name: str) -> bool:
        try:
            importlib.import_module(name); return True
        except Exception:  # noqa: BLE001
            return False
    def spacy_model(self, name: str = "en_core_web_sm") -> bool:
        try:
            import spacy
            spacy.load(name); return True
        except Exception:  # noqa: BLE001
            return False
    def exists(self, path) -> bool: return Path(path).exists()
    def ollama_models(self, url: str) -> Optional[List[str]]:
        try:
            import requests
            return [m["name"] for m in requests.get(url + "/api/tags", timeout=3).json().get("models", [])]
        except Exception:  # noqa: BLE001
            return None
    def validate(self, scope: str, data: str, cfg: Config) -> Optional[str]:
        """Return an error message if the trajectories for `scope` are missing/incomplete/inconsistent, else None."""
        from .integrity import IntegrityError, validate_hotpot_file
        from .data import build_sample, load_hotpot
        from .integrity import validate_collection_files
        try:
            m = validate_hotpot_file(data, cfg=cfg)
            s = build_sample(load_hotpot(data), cfg.n_main, cfg.n_pilot, cfg.seed)
            validate_collection_files(cfg.data_dir / "trajectories_pilot.jsonl", {t.task_id: i for i, (t, _) in enumerate(s.pilot)},
                                      "pilot", "pilot", m["sha256"], cfg=cfg)
            if scope == "main":
                validate_collection_files(cfg.data_dir / "trajectories_main.jsonl",
                                          {t.task_id: s.stream_position[t.task_id] for t, _ in s.main}, "main", "main",
                                          m["sha256"], min_complete=cfg.min_viable, cfg=cfg)
        except IntegrityError as e:
            return str(e)
        return None


def run_checks(mode: str, env: Env, cfg: Config = CFG, data: str = "data/hotpot_train_v1.1.json",
               scope: str = "main") -> List[Check]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    real = mode != "demo"
    needs_llm = mode in ("real-pilot", "real-main")
    out: List[Check] = []
    add = lambda n, ok, d, req=True: out.append(Check(n, bool(ok), d, req))

    v = env.py_version()
    add("python", tuple(v[:2]) >= MIN_PYTHON, f"{'.'.join(map(str, v[:3]))} (project requires >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}; newer versions are accepted)")
    for m in ("numpy", "pandas", "sklearn", "matplotlib", "requests"):
        add(m, env.has_module(m), "ok" if env.has_module(m) else f"missing: python -m pip install -r requirements.txt")
    if real:
        add("rank_bm25", env.has_module("rank_bm25"), "ok" if env.has_module("rank_bm25") else "missing: real runs must use rank-bm25 (python -m pip install rank-bm25)")
        add("spacy", env.has_module("spacy"), "ok" if env.has_module("spacy") else "missing: python -m pip install spacy")
        add("en_core_web_sm", env.spacy_model(), "ok" if env.spacy_model() else "missing: python -m spacy download en_core_web_sm")
    else:
        add("demo corpus", len(list(Path("data/demo_corpus").glob("*.txt"))) >= 5 if env.exists("data/demo_corpus") else False, "data/demo_corpus")
        add("spacy (optional for demo)", env.has_module("spacy") and env.spacy_model(), "regex features are used when absent (demo only)", False)
    add("langgraph (optional wrapper)", env.has_module("langgraph"), "plain-Python workflows are the tested path; LangGraph wrapper needs this package", False)

    if real:
        add("HotpotQA file", env.exists(data), f"{data} (download hotpot_train_v1.1.json, then: python scripts/check_data.py {data})")
    if needs_llm:
        models = env.ollama_models(cfg.ollama_url)
        add("ollama", models is not None, f"reachable at {cfg.ollama_url}" if models is not None else f"not reachable at {cfg.ollama_url}: start it with `ollama serve`")
        add(f"model {cfg.model}", models is not None and cfg.model in models,
            "installed" if models is not None and cfg.model in models else f"not installed: ollama pull {cfg.model}  (installed: {models or 'unknown'})")
    if mode == "real-main":
        err = env.validate("pilot", data, cfg) if env.exists(data) else "dataset missing"
        add("pilot trajectories complete and consistent", err is None, err or "ok (pilot seeds the history; collect it first: python scripts/collect.py pilot ...)")
        mp = cfg.data_dir / "trajectories_main.jsonl"
        add("main trajectories (optional now)", True, "present, collection will resume" if env.exists(mp) else "absent: python scripts/collect.py main ... creates it", False)
    if mode == "real-experiment":
        err = env.validate(scope, data, cfg) if env.exists(data) else "dataset missing"
        add(f"validated trajectories (scope={scope})", err is None, err or "ok")
    return out


def render(checks: List[Check]) -> int:
    fails = 0
    for c in checks:
        print(f"[{c.tag}] {c.name}: {c.detail}"); fails += c.tag == "FAIL"
    return fails
