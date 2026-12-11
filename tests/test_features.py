import numpy as np
from helpers import make_world
from router.features import HistoryStore, RegexNLP, build_matrix, feature_names, features_at, task_features
from router.splits import chronological_split


def test_split_1200_is_720_240_240_and_chronological():
    pos = {f"t{i}": i for i in range(1200)}
    tr, va, te = chronological_split(pos)
    assert (len(tr), len(va), len(te)) == (720, 240, 240)
    assert max(pos[t] for t in tr) < min(pos[t] for t in va) and max(pos[t] for t in va) < min(pos[t] for t in te)


def test_history_never_sees_future():
    tasks, outs, pos = make_world(60)
    nlp = RegexNLP()
    X = build_matrix(tasks, outs, nlp, w=10)
    # change every outcome at/after position 30: rows 0..30 must be unchanged
    import copy
    outs2 = copy.deepcopy(outs)
    for t in tasks[30:]:
        for wf in outs2[t.task_id]:
            o = outs2[t.task_id][wf]
            outs2[t.task_id][wf] = type(o)(1 - o.success, 1.0 - o.f1, o.em, o.status, o.tokens * 5, o.latency * 5, o.rejected)
    X2 = build_matrix(tasks, outs2, nlp, w=10)
    assert np.array_equal(X[:31], X2[:31])      # row 30 uses tasks 0..29 only
    assert not np.array_equal(X[31:], X2[31:])  # later rows do see the changed past


def test_cold_start_uses_pilot_prior_and_window_size():
    tasks, outs, pos = make_world(30)
    nlp = RegexNLP()
    prior = [outs[t.task_id] for t in tasks[:5]]
    store = HistoryStore(prior)
    x = features_at(tasks[10], store, 20, nlp)
    assert x[-1] == 5                      # window holds the 5 pilot tasks
    assert features_at(tasks[10], HistoryStore(), 20, nlp)[-1] == 0
    assert len(x) == len(feature_names())


def test_task_features_use_question_only():
    f = task_features("Which was founded first, Alpha or Beta?", RegexNLP())
    names = feature_names(False)
    assert f[names.index("cue_comparison")] == 1.0 and f[names.index("wh_which")] == 1.0


def test_deployed_store_appends_only_chosen():
    tasks, outs, pos = make_world(5)
    s = HistoryStore(); s.append(outs[tasks[0].task_id], only="P2")
    assert list(s.entries[0]) == ["P2"]
    f = s.features(10)
    assert f[0] == 0.0  # no P1 observations -> zero stats
