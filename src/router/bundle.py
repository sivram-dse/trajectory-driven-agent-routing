"""Train and persist a routing bundle for serving (proposal 5.5-5.6; used by serve.py).

The bundle is everything a deployed router needs: the task+history router, a task-feature-only router
for cold start, normalisation, chosen W, frozen lam/mu, and the tail of the historical log that seeds
the rolling-history store. `source` records where the trajectories came from (synthetic or real).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .experiments import Study, select_window
from .integrity import EVIDENCE_LABELS, IntegrityError, assert_provenance, assert_real_study, is_real, make_provenance
from .outcomes import Norm, Outcome
from .router import Router


@dataclass
class Bundle:
    router: Router            # task + history features
    task_only: Router         # question features only (cold start)
    norm: Norm
    w: int
    lam: float
    mu: float
    nlp_kind: str             # "spacy" | "regex"
    source: str               # "synthetic" | "real_pilot" | "real_main"
    history_tail: List[Dict[str, Outcome]]
    n_train_tasks: int
    min_history: int = 5      # fewer completed tasks in the window than this -> cold-start path
    created: str = ""
    provenance: Optional[dict] = None   # how this bundle was made (hashes, model, seed, counts); required for real


def train_bundle(study: Study, source: str, nlp_kind: str, min_history: int = 5,
                 provenance: Optional[dict] = None) -> Bundle:
    if source not in EVIDENCE_LABELS:
        raise IntegrityError(f"bundle source must be one of {EVIDENCE_LABELS}, got {source!r}")
    if is_real(source):
        assert_real_study(study, nlp_kind)       # refuses synthetic tasks and non-spaCy features
    elif any(l.level != "synthetic" for l in study.labels.values()):
        raise IntegrityError("real tasks may not be labelled 'synthetic'; use source=real_pilot or real_main")
    if is_real(source):
        assert_provenance(provenance, source)       # real bundles cannot be created without provenance
    else:
        provenance = provenance or make_provenance(study, source, nlp_kind)
        assert_provenance(provenance, source)
    w, _ = select_window(study)
    router = study.fit_router(w, True)                 # lam, mu tuned on validation only
    task_only = study.fit_router(w, False)
    task_only.lam, task_only.mu = router.lam, router.mu
    stream = [study.outcomes[t.task_id] for t in study.tasks]
    tail = (list(study.pilot) + stream)[-max(w, 50):]
    return Bundle(router, task_only, study.norm, w, router.lam, router.mu, nlp_kind, source, tail,
                  len(study.train), min_history, datetime.now(timezone.utc).isoformat(timespec="seconds"), provenance)


def save_bundle(b: Bundle, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(b, f)


def load_bundle(path) -> Bundle:
    with open(path, "rb") as f:
        b = pickle.load(f)
    if not hasattr(b, "provenance"):
        b.provenance = None                         # bundle saved before provenance existed
    if is_real(b.source):
        assert_provenance(b.provenance, b.source)    # refuse a real-labelled bundle without provenance
    return b
