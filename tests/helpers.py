"""Synthetic HotpotQA-format rows for TESTS ONLY (not real data, no findings)."""
import json
import random


def make_rows(n, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        qtype = "comparison" if i % 3 == 0 else "bridge"
        level = ["easy", "medium", "hard"][i % 3 if i % 2 else (i // 2) % 3]
        ents = [f"Ent{i}A", f"Ent{i}B"]
        ctx = [[ents[0], [f"{ents[0]} was founded in {1900 + i}.", f"It is located in City{i}."]],
               [ents[1], [f"{ents[1]} was founded in {1950 + i}."]]]
        for j in range(8):
            ctx.append([f"Distractor{i}_{j}", [f"Unrelated sentence number {j} about topic{rng.randint(0, 99)}."]])
        rng.shuffle(ctx)
        q = (f"Which was founded first, {ents[0]} or {ents[1]}?" if qtype == "comparison"
             else f"In which city is {ents[0]} located?")
        rows.append({"_id": f"id{i:05d}", "question": q,
                     "answer": ents[0] if qtype == "comparison" else f"City{i}",
                     "supporting_facts": [[ents[0], 0], [ents[1], 0]],
                     "context": ctx, "type": qtype, "level": level})
    return rows


def write_rows(path, n, seed=0):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(make_rows(n, seed), f)


# ---- synthetic outcomes for pipeline TESTS ONLY (assume heterogeneity; never a finding) ----
def make_world(n=120, seed=0):
    import os, tempfile
    from router.data import load_hotpot
    from router.outcomes import Outcome
    d = tempfile.mkdtemp(); p = os.path.join(d, "h.json"); write_rows(p, n, seed)
    pairs = load_hotpot(p)
    rng = random.Random(seed)
    tasks = [t for t, _ in pairs]
    outs = {}
    for t, lab in pairs:
        hard = lab.qtype == "comparison"
        o = {}
        for wf, (base, tok, lat) in {"P1": (0.6, 300, 10.0), "P2": (0.7, 700, 25.0), "P3": (0.75, 1100, 40.0)}.items():
            p_ok = base + (0.15 if (hard and wf != "P1") else 0.0) - (0.2 if (hard and wf == "P1") else 0.0)
            ok = rng.random() < p_ok
            f1 = 1.0 if ok else rng.choice([0.0, 0.2])
            o[wf] = Outcome(int(f1 >= 0.5), f1, int(f1 == 1.0), "ok", int(tok * rng.uniform(0.8, 1.2)),
                            lat * rng.uniform(0.8, 1.2), 0)
        outs[t.task_id] = o
    pos = {t.task_id: i for i, t in enumerate(tasks)}
    return tasks, outs, pos


class IdScaler:
    def fit(self, X): return self
    def transform(self, X): return X


class _Ridge:
    def fit(self, X, y):
        A = np.c_[X, np.ones(len(X))]
        self.w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ np.asarray(y, float))
        return self
    def predict(self, X): return np.c_[np.atleast_2d(X), np.ones(len(np.atleast_2d(X)))] @ self.w


class _Clf(_Ridge):
    def predict_proba(self, X):
        p = np.clip(self.predict(X), 0, 1)
        return np.column_stack([1 - p, p])


class StubFactory:
    """numpy stand-ins with the sklearn interface, to test router logic without scikit-learn."""
    def clf(self): return _Clf()
    def tree(self, depth): return _Clf()
    def reg(self): return _Ridge()
    def scaler(self): return IdScaler()


import numpy as np  # noqa: E402
