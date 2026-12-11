"""End-to-end demo: synthetic log -> chronological split -> routers -> replay -> report.

Run:  python demo/run_demo.py
Everything is on SYNTHETIC data; it demonstrates the pipeline, not a result.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth  # noqa: E402
from router.schema import TrajectoryRecord, Workflow  # noqa: E402

WFS = [Workflow.P1, Workflow.P2, Workflow.P3]
OUT = HERE.parent / "results"


def utility(f1, lat, lam):
    """Linear utility U = F1 - lam * latency/100  (D-005: chosen for interpretability)."""
    return f1 - lam * lat / 100.0


def build_tables(records):
    by_task: dict[str, dict] = {}
    for r in records:
        t = by_task.setdefault(r.task_id, {"pos": r.stream_position})
        t[r.workflow] = r
    tasks = sorted(by_task, key=lambda k: by_task[k]["pos"])      # chronological by stream position
    n = len(tasks)
    a, b = int(0.6 * n), int(0.8 * n)
    split = {"train": tasks[:a], "val": tasks[a:b], "test": tasks[b:]}   # task-grouped 60/20/20
    return by_task, split


def X(ids):
    f = np.array([synth.task_features(i) for i in ids])
    return np.column_stack([np.ones(len(ids)), f[:, 0] / 20.0, f[:, 1] / 3.0])


def fit_ridge(Xm, y, alpha=1.0):
    A = Xm.T @ Xm + alpha * np.eye(Xm.shape[1])
    return np.linalg.solve(A, Xm.T @ y)


def main():
    records = synth.generate(1200, seed=42)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "synthetic_trajectories.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(r.to_json_line() + "\n")
    # round-trip check: the log re-loads and validates
    with open(OUT / "synthetic_trajectories.jsonl", encoding="utf-8") as fh:
        assert sum(1 for l in fh if TrajectoryRecord.from_json_line(l)) == len(records)

    by_task, split = build_tables(records)
    # leakage guard: no task in two segments, train strictly earlier than val/test
    seen = [set(v) for v in split.values()]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
    pos = lambda ids: [by_task[i]["pos"] for i in ids]
    assert max(pos(split["train"])) < min(pos(split["val"])) <= max(pos(split["val"])) < min(pos(split["test"]))

    def arr(ids, wf, field):
        return np.array([getattr(by_task[i][wf], field) for i in ids])

    # per-workflow predictors fitted on TRAIN only
    W = {wf: (fit_ridge(X(split["train"]), arr(split["train"], wf, "f1")),
              fit_ridge(X(split["train"]), arr(split["train"], wf, "latency_s"))) for wf in WFS}

    def route_learned(ids, lam):
        Xm = X(ids)
        U = np.column_stack([utility(Xm @ W[wf][0], Xm @ W[wf][1], lam) for wf in WFS])
        return [WFS[k] for k in U.argmax(axis=1)]

    def route_rule(ids, thr):                      # deterministic baseline: long question -> planner
        return [Workflow.P2 if synth.task_features(i)[0] > thr else Workflow.P1 for i in ids]

    def route_oracle(ids, lam):
        return [max(WFS, key=lambda w: utility(by_task[i][w].f1, by_task[i][w].latency_s, lam)) for i in ids]

    def evaluate(ids, choices, lam):
        f1 = np.array([by_task[i][w].f1 for i, w in zip(ids, choices)])
        lat = np.array([by_task[i][w].latency_s for i, w in zip(ids, choices)])
        return f1, lat, utility(f1, lat, lam)

    LAM = 0.3   # trade-off weight, fixed for the demo; tuned on validation in the real study
    # tune the rule threshold on VALIDATION only
    thr = max(range(8, 40), key=lambda t: evaluate(split["val"], route_rule(split["val"], t), LAM)[2].mean())

    ids = split["test"]
    policies = {
        "Always P1": [Workflow.P1] * len(ids),
        "Always P2": [Workflow.P2] * len(ids),
        "Always P3": [Workflow.P3] * len(ids),
        f"Rule (len>{thr} -> P2)": route_rule(ids, thr),
        "Learned router": route_learned(ids, LAM),
        "Oracle (upper bound)": route_oracle(ids, LAM),
    }
    res = {k: evaluate(ids, v, LAM) for k, v in policies.items()}

    # paired bootstrap on test utility: learned router vs best fixed policy
    best_fixed = max(["Always P1", "Always P2", "Always P3"], key=lambda k: res[k][2].mean())
    diff = res["Learned router"][2] - res[best_fixed][2]
    rng = np.random.default_rng(0)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])

    lines = [
        "# Demo results (SYNTHETIC data - pipeline demonstration, not a finding)", "",
        f"Tasks: {sum(len(v) for v in split.values())} (train/val/test = "
        f"{len(split['train'])}/{len(split['val'])}/{len(split['test'])}), chronological, task-grouped. "
        f"Utility = F1 - {LAM} x latency/100.", "",
        "| Policy | Mean F1 | Mean latency (s) | Mean utility |", "|---|---|---|---|",
    ]
    for k, (f1, lat, u) in res.items():
        lines.append(f"| {k} | {f1.mean():.3f} | {lat.mean():.1f} | {u.mean():.3f} |")
    mix = {w.value: int(sum(c is w for c in policies['Learned router'])) for w in WFS}
    lines += ["", f"Learned router vs {best_fixed}: utility gain {diff.mean():+.3f} "
              f"(paired bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}]).", f"Learned router path mix on test: {mix}."]
    (OUT / "demo_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # sanity: oracle must be >= every other policy (milestone M11 check)
    assert all(res["Oracle (upper bound)"][2].mean() >= v[2].mean() - 1e-9 for v in res.values())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for k, (f1, lat, _) in res.items():
        ax.scatter(lat.mean(), f1.mean(), s=70, label=k)
    ax.set_xlabel("Mean latency (s)"); ax.set_ylabel("Mean F1")
    ax.set_title("Quality vs cost on test split (SYNTHETIC)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "quality_vs_cost.png", dpi=150)


if __name__ == "__main__":
    main()
