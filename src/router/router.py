"""Per-workflow predictors and linear-utility router (proposal 5.6; milestone M10). REVIEW(siv).

For each workflow p: Q-hat = P(correct) (logistic regression, or depth<=4 tree as the interpretable
alternative); C-hat, L-hat = ridge regression on log1p(tokens), log1p(latency), min-max normalised
with TRAINING statistics. U(p,t) = Q-hat - lam*C-hat - mu*L-hat; route to argmax. lam, mu are picked
from a grid on the validation segment only.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import CFG
from .outcomes import WF, Norm, Outcome, realised_utility


class SkFactory:
    """scikit-learn models (the project's stack). Injectable so router logic is testable offline."""
    def clf(self):
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=1000)

    def tree(self, depth: int):
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=depth, random_state=CFG.seed)

    def reg(self):
        from sklearn.linear_model import Ridge
        return Ridge(alpha=1.0)

    def scaler(self):
        from sklearn.preprocessing import StandardScaler
        return StandardScaler()


class _Const:
    def __init__(self, p): self.p = p
    def predict_proba(self, X): return np.column_stack([1 - self.p * np.ones(len(X)), self.p * np.ones(len(X))])


class Router:
    def __init__(self, kind: str = "logreg", factory=None, tree_depth: int = CFG.tree_max_depth):
        assert kind in ("logreg", "tree")
        self.kind, self.f, self.depth = kind, factory or SkFactory(), tree_depth
        self.q: Dict[str, object] = {}
        self.c: Dict[str, object] = {}
        self.l: Dict[str, object] = {}
        self.norm: Optional[Norm] = None
        self.scaler = None
        self.lam = self.mu = 0.0

    # ---- training (training segment only) ----
    def fit(self, X: np.ndarray, train_outcomes: Sequence[Dict[str, Outcome]], norm: Optional[Norm] = None) -> "Router":
        self.norm = norm or Norm.fit(o for d in train_outcomes for o in d.values())
        self.scaler = self.f.scaler().fit(X) if hasattr(self.f, "scaler") else None
        Xs = self._x(X)
        for wf in WF:
            y = np.array([d[wf].success for d in train_outcomes])
            if len(set(y.tolist())) < 2:
                self.q[wf] = _Const(float(y.mean()))
            else:
                m = self.f.clf() if self.kind == "logreg" else self.f.tree(self.depth)
                self.q[wf] = m.fit(Xs, y)
            cy = np.array([self.norm.cost(d[wf].tokens) for d in train_outcomes])
            ly = np.array([self.norm.latency(d[wf].latency) for d in train_outcomes])
            self.c[wf] = self.f.reg().fit(Xs, cy)
            self.l[wf] = self.f.reg().fit(Xs, ly)
        return self

    def _x(self, X):
        return self.scaler.transform(X) if self.scaler is not None else X

    # ---- prediction ----
    def predict_parts(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xs = self._x(np.atleast_2d(X))
        Q = np.column_stack([self.q[w].predict_proba(Xs)[:, 1] for w in WF])
        C = np.column_stack([self.c[w].predict(Xs) for w in WF])
        L = np.column_stack([self.l[w].predict(Xs) for w in WF])
        return Q, C, L

    def utilities(self, X: np.ndarray, lam: Optional[float] = None, mu: Optional[float] = None) -> np.ndarray:
        lam = self.lam if lam is None else lam
        mu = self.mu if mu is None else mu
        Q, C, L = self.predict_parts(X)
        return Q - lam * C - mu * L

    def choose(self, X: np.ndarray, lam: Optional[float] = None, mu: Optional[float] = None) -> np.ndarray:
        """Index of the highest-utility workflow per row (ties -> cheaper/lower index)."""
        return np.argmax(self.utilities(X, lam, mu), axis=1)

    # ---- tuning (validation segment only) ----
    def tune(self, X_val: np.ndarray, val_outcomes: Sequence[Dict[str, Outcome]],
             lam_grid=CFG.lambda_grid, mu_grid=CFG.mu_grid,
             ref_lam: float = CFG.ref_lambda, ref_mu: float = CFG.ref_mu
             ) -> Tuple[float, float, Dict[Tuple[float, float], float]]:
        """Pick routing weights (lam, mu) from the grid on the validation segment only, then freeze them.

        Every candidate is scored under the SAME reference utility (ref_lam, ref_mu). Scoring each
        candidate under its own weights would always pick (0, 0), because a smaller penalty always gives a
        larger number (D-017). Ties go to the smaller lam+mu, then lexicographic.
        """
        grid: Dict[Tuple[float, float], float] = {}
        for lam in lam_grid:
            for mu in mu_grid:
                idx = self.choose(X_val, lam, mu)
                grid[(lam, mu)] = float(np.mean([realised_utility(d[WF[i]], self.norm, ref_lam, ref_mu)
                                                 for d, i in zip(val_outcomes, idx)]))
        best = max(grid, key=lambda k: (round(grid[k], 12), -(k[0] + k[1]), -k[0], -k[1]))
        self.lam, self.mu = best
        return best[0], best[1], grid
