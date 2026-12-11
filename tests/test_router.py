import numpy as np
from helpers import StubFactory, make_world
from router.features import RegexNLP, build_matrix
from router.outcomes import WF, Norm, realised_utility
from router.router import Router
from router.splits import chronological_split


def _fit():
    tasks, outs, pos = make_world(150)
    nlp = RegexNLP()
    X = build_matrix(tasks, outs, nlp, 10)
    tr, va, te = chronological_split(pos)
    idx = {t.task_id: i for i, t in enumerate(tasks)}
    itr = [idx[t] for t in tr]; iva = [idx[t] for t in va]
    r = Router("logreg", StubFactory()).fit(X[itr], [outs[t] for t in tr])
    return r, X, tasks, outs, iva, va


def test_utility_formula_and_argmax():
    r, X, *_ = _fit()
    Q, C, L = r.predict_parts(X[:5])
    U = r.utilities(X[:5], 0.25, 0.1)
    assert np.allclose(U, Q - 0.25 * C - 0.1 * L)
    assert list(r.choose(X[:5], 0.25, 0.1)) == list(np.argmax(U, axis=1))


def test_high_cost_weight_prefers_cheap_workflow():
    r, X, *_ = _fit()
    assert (r.choose(X, 50.0, 0.0) == 0).mean() > 0.9   # huge lambda -> P1 (cheapest)


def test_tuning_uses_validation_only_and_grid():
    r, X, tasks, outs, iva, va = _fit()
    lam, mu, grid = r.tune(X[iva], [outs[t] for t in va])
    assert (lam, mu) in grid and len(grid) == 25
    assert grid[(lam, mu)] == max(grid.values())
    assert (r.lam, r.mu) == (lam, mu)


def test_norm_fit_on_train_range():
    tasks, outs, pos = make_world(20)
    n = Norm.fit(o for d in outs.values() for o in d.values())
    assert 0.0 <= min(n.cost(o.tokens) for d in outs.values() for o in d.values())
    assert max(n.cost(o.tokens) for d in outs.values() for o in d.values()) <= 1.0 + 1e-9


def test_sklearn_router_if_installed():
    import pytest
    pytest.importorskip("sklearn")
    tasks, outs, pos = make_world(150)
    X = build_matrix(tasks, outs, RegexNLP(), 10)
    r = Router("logreg").fit(X[:90], [outs[t.task_id] for t in tasks[:90]])
    assert r.choose(X[90:95]).shape == (5,)
    r2 = Router("tree").fit(X[:90], [outs[t.task_id] for t in tasks[:90]])
    assert r2.choose(X[90:95]).shape == (5,)


def test_tuning_scores_every_candidate_under_one_reference_utility():
    """D-017: scoring each (lam, mu) under its own weights would always pick (0, 0)."""
    r, X, tasks, outs, iva, va = _fit()
    lam, mu, grid = r.tune(X[iva], [outs[t] for t in va], ref_lam=0.25, ref_mu=0.25)
    idx = r.choose(X[iva], 0.0, 0.0)
    manual = float(np.mean([realised_utility(outs[t][WF[i]], r.norm, 0.25, 0.25) for t, i in zip(va, idx)]))
    assert abs(grid[(0.0, 0.0)] - manual) < 1e-12
    # a heavy-cost reference must push the chosen routing weights away from (0, 0)
    lam2, mu2, _ = r.tune(X[iva], [outs[t] for t in va], ref_lam=1.0, ref_mu=1.0)
    assert (lam2, mu2) != (0.0, 0.0)
