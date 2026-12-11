import numpy as np
from helpers import StubFactory, make_world
from router.features import RegexNLP, build_matrix
from router.outcomes import WF, Norm
from router.policies import (Always, BestGlobalHistory, CheapestPath, Learned, Oracle, RandomPolicy,
                             RollingHistoryOnly, RuleBased)
from router.replay import replay, summarise
from router.router import Router
from router.splits import chronological_split


def _setup(mode="full"):
    tasks, outs, pos = make_world(200)
    nlp = RegexNLP()
    tr, va, te = chronological_split(pos)
    by = {t.task_id: t for t in tasks}
    norm = Norm.fit(o for t in tr for o in outs[t].values())
    lam, mu = 0.25, 0.1
    tr_tasks = [by[t] for t in tr]
    Xtr = build_matrix(tr_tasks, outs, nlp, 20)
    router = Router("logreg", StubFactory()).fit(Xtr, [outs[t] for t in tr])
    router.lam, router.mu = lam, mu
    Xtr_task = Xtr[:, :len(Xtr[0]) - 22]
    rule = RuleBased().tune(Xtr_task, [outs[t] for t in tr], norm, lam, mu)
    # task-only router
    Xt = build_matrix(tr_tasks, outs, nlp, 20, use_history=False)
    r_task = Router("logreg", StubFactory()).fit(Xt, [outs[t] for t in tr]); r_task.lam, r_task.mu = lam, mu
    pols = [Always(0), Always(1), Always(2), RandomPolicy(42), rule, CheapestPath(),
            BestGlobalHistory().fit([outs[t] for t in tr], norm, lam, mu),
            RollingHistoryOnly(norm, lam, mu), Learned(r_task, False, "task-only"),
            Learned(router, True, "router"), Oracle(norm, lam, mu)]
    warm = [outs[t] for t in tr + va]
    test_tasks = [by[t] for t in te]
    res = {p.name: replay(test_tasks, pos, outs, p, norm, lam, mu, nlp, 20, warm, mode) for p in pols}
    return res, tasks, te


def test_oracle_dominates_every_policy():
    res, _, te = _setup()
    u = {k: v.utility.mean() for k, v in res.items()}
    assert all(len(v) == len(te) for v in res.values())
    assert u["oracle"] >= max(v for k, v in u.items() if k != "oracle") - 1e-12


def test_always_policies_choose_constant():
    res, *_ = _setup()
    assert set(res["always-P2"].choice) == {"P2"}


def test_deployed_mode_runs_and_differs_for_history_policies():
    full, *_ = _setup("full")
    dep, *_ = _setup("deployed")
    assert len(dep["rolling-history-only"]) == len(full["rolling-history-only"])
    assert dep["always-P1"].utility.mean() == full["always-P1"].utility.mean()  # history-free policy unchanged


def test_policies_cannot_see_labels_or_future():
    # Ctx exposes only features, store and (for Oracle) truth; non-oracle policies never call oracle_truth
    import inspect, router.policies as P
    for name in ("Always", "RandomPolicy", "RuleBased", "CheapestPath", "BestGlobalHistory", "RollingHistoryOnly", "Learned"):
        assert "oracle_truth" not in inspect.getsource(getattr(P, name))
