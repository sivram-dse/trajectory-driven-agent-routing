import tempfile
from pathlib import Path

import numpy as np
from helpers import StubFactory, make_world, make_rows
from router.experiments import Study, make_degrader, pareto_front, run_all
from router.features import RegexNLP
from router.outcomes import Outcome
from router.stats import mcnemar_exact, paired_bootstrap_ci


def _study(n=240):
    tasks, outs, pos = make_world(n)
    import pandas as pd
    from router.data import EvalLabels
    labels = {t.task_id: EvalLabels(t.task_id, "x", (), "bridge", "hard") for t in tasks}
    pilot = [outs[t.task_id] for t in tasks[:10]]
    return Study(tasks[10:], labels, {t.task_id: outs[t.task_id] for t in tasks[10:]},
                 {t.task_id: pos[t.task_id] for t in tasks[10:]}, pilot, RegexNLP(), factory=StubFactory())


def test_bootstrap_and_mcnemar():
    m, lo, hi = paired_bootstrap_ci([1, 1, 1, 1, 0], [0, 0, 0, 0, 0], 2000, 1)
    assert m == 0.8 and lo <= m <= hi and lo > 0
    b01, b10, p = mcnemar_exact([1] * 10 + [0] * 5, [0] * 10 + [0] * 5)
    assert (b01, b10) == (0, 10) and p < 0.01
    assert mcnemar_exact([1, 0], [1, 0])[2] == 1.0


def test_degrader_only_p2_from_middle():
    d, onset = make_degrader(100, 42)
    o = Outcome(1, 1.0, 1, "ok", 100, 10.0, 0)
    assert d(onset - 1, "P2", o) is o and d(onset, "P1", o) is o
    fails = sum(d(onset + i, "P2", o).success == 0 for i in range(400))
    assert 140 < fails < 260
    assert d(onset, "P2", o).latency == 40.0


def test_pareto_front_nondominated():
    import pandas as pd
    g = pd.DataFrame({"success": [.5, .6, .6, .4], "tokens": [100, 200, 150, 120]})
    assert sorted(pareto_front(g).index.tolist()) == [0, 2]


def test_run_all_end_to_end_on_synthetic():
    s = _study()
    out_dir = Path(tempfile.mkdtemp())
    out = run_all(s, out_dir, n_boot=300)
    for f in ["E1_characterisation.csv", "E2_learning_curve.csv", "E3_baselines_full.csv", "E3_baselines_deployed.csv",
              "E4_ablation.csv", "E4_sensitivity.csv", "E4_pareto.csv", "E5_degradation.csv", "summary.md",
              "E2_learning_curve.png", "E3_baselines.png", "E4_pareto.png", "E5_p2_share.png"]:
        assert (out_dir / f).exists(), f
    import pandas as pd
    e3 = pd.read_csv(out_dir / "E3_baselines_full.csv", index_col=0)
    assert e3.loc["oracle", "utility"] >= e3.drop("oracle").utility.max() - 1e-12
    assert out["split"] == (138, 46, 46) and out["W"] in (10, 20, 50)
