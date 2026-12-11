"""Experiments E1-E5 over logged trajectories (proposal 7, 8; milestone M12). REVIEW(siv).

Everything is an offline replay of logged outcomes: no LLM calls. Model and weight choices
(window W, lambda, mu, rule thresholds) use train/validation only; the test segment is touched
only for the final reported numbers.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import CFG, Config
from .data import EvalLabels, Task
from .features import HistoryStore, build_matrix, feature_names
from .outcomes import WF, Norm, Outcome, realised_utility
from .policies import (Always, BestGlobalHistory, CheapestPath, Learned, Oracle, RandomPolicy,
                       RollingHistoryOnly, RuleBased)
from .replay import replay, summarise
from .router import Router
from .splits import chronological_split
from .stats import mcnemar_exact, paired_bootstrap_ci

N_HIST = len(feature_names(True)) - len(feature_names(False))


@dataclass
class Study:
    tasks: List[Task]                       # main stream, in order
    labels: Dict[str, EvalLabels]           # evaluation/reporting only
    outcomes: Dict[str, Dict[str, Outcome]]
    positions: Dict[str, int]
    pilot: List[Dict[str, Outcome]]         # pilot outcomes in pilot order (cold-start prior)
    nlp: object
    cfg: Config = CFG
    factory: object = None                  # model factory (None -> scikit-learn)

    def __post_init__(self):
        self.tasks = sorted(self.tasks, key=lambda t: self.positions[t.task_id])
        self.by = {t.task_id: t for t in self.tasks}
        self.train, self.val, self.test = chronological_split(self.positions, self.cfg.split)
        self.norm = Norm.fit(o for t in self.train for o in self.outcomes[t].values())
        self._X: Dict[Tuple[int, bool], np.ndarray] = {}

    # ---- helpers ----
    def X(self, w: int, use_history: bool = True) -> np.ndarray:
        k = (w, use_history)
        if k not in self._X:
            self._X[k] = build_matrix(self.tasks, self.outcomes, self.nlp, w, self.pilot, use_history)
        return self._X[k]

    def rows(self, ids: Sequence[str]) -> List[int]:
        ix = {t.task_id: i for i, t in enumerate(self.tasks)}
        return [ix[i] for i in ids]

    def outs(self, ids): return [self.outcomes[i] for i in ids]

    def fit_router(self, w: int, use_history: bool = True, kind: str = "logreg",
                   train_ids: Optional[Sequence[str]] = None) -> Router:
        """Fit on the training segment (or a prefix of it), then tune lam, mu on validation only."""
        train_ids = list(train_ids if train_ids is not None else self.train)
        X = self.X(w, use_history)
        # normalisation fixed to the full training segment so utilities are comparable across E2 fractions
        r = Router(kind, self.factory).fit(X[self.rows(train_ids)], self.outs(train_ids), self.norm)
        r.tune(X[self.rows(self.val)], self.outs(self.val), self.cfg.lambda_grid, self.cfg.mu_grid,
               self.cfg.ref_lambda, self.cfg.ref_mu)
        return r

    def warm(self, upto: str = "val") -> List[Dict[str, Outcome]]:
        ids = self.train + (self.val if upto == "val" else [])
        return list(self.pilot) + [self.outcomes[i] for i in ids]

    def run(self, policy, ids: Sequence[str], lam: float, mu: float, w: int, mode: str = "full",
            degrade=None, warm_upto: str = "val") -> pd.DataFrame:
        return replay([self.by[i] for i in ids], self.positions, self.outcomes, policy, self.norm, lam, mu,
                      self.nlp, w, self.warm(warm_upto), mode, degrade)


# ---------------- E1 ----------------
def e1_characterisation(s: Study) -> pd.DataFrame:
    rows = []
    for wf in WF:
        for grp, ids in [("all", list(s.outcomes))]:
            os_ = [s.outcomes[i][wf] for i in ids]
            rows.append(_wf_row(wf, "all", "all", os_))
        for key, getter in (("type", lambda l: l.qtype), ("level", lambda l: l.level)):
            for val in sorted({getter(l) for l in s.labels.values()}):
                ids = [i for i in s.outcomes if getter(s.labels[i]) == val]
                rows.append(_wf_row(wf, key, val, [s.outcomes[i][wf] for i in ids]))
    return pd.DataFrame(rows)


def _wf_row(wf, key, val, os_):
    return {"workflow": wf, "group": key, "value": val, "n_tasks": len(os_),
            "n_ok": sum(o.status == "ok" for o in os_), "n_invalid_output": sum(o.status == "invalid_output" for o in os_),
            "n_timeout": sum(o.status == "timeout" for o in os_), "n_error": sum(o.status == "error" for o in os_),
            "em": np.mean([o.em for o in os_]), "f1": np.mean([o.f1 for o in os_]),
            "success_rate": np.mean([o.success for o in os_]), "failure_rate": np.mean([o.failed for o in os_]),
            "completion_rate": np.mean([o.status == "ok" for o in os_]),
            "invalid_output_rate": np.mean([o.status == "invalid_output" for o in os_]),
            "timeout_rate": np.mean([o.status == "timeout" for o in os_]),
            "error_rate": np.mean([o.status == "error" for o in os_]),
            "verifier_rejection_rate": (np.mean([o.rejected for o in os_]) if wf == "P3" else float("nan")),
            "tokens": np.mean([o.tokens for o in os_]), "latency_s": np.mean([o.latency for o in os_])}


# ---------------- model selection ----------------
def select_window(s: Study) -> Tuple[int, Dict[int, float]]:
    """W in {10,20,50} chosen on the VALIDATION segment (5.5): best tuned validation utility."""
    score = {}
    for w in s.cfg.window_choices:
        r = s.fit_router(w)
        idx = r.choose(s.X(w)[s.rows(s.val)])
        score[w] = float(np.mean([realised_utility(s.outcomes[t][WF[i]], s.norm, s.cfg.ref_lambda, s.cfg.ref_mu)
                                  for t, i in zip(s.val, idx)]))
    best = max(score, key=lambda w: (round(score[w], 12), -w))
    return best, score


def build_policies(s: Study, w: int):
    router = s.fit_router(w, True)
    lam, mu = s.cfg.ref_lambda, s.cfg.ref_mu      # evaluation prices, identical for every policy (D-017)
    task_only = s.fit_router(w, False)
    task_only.lam, task_only.mu = router.lam, router.mu   # same routing weights for a clean ablation
    Xt = s.X(w, False)[s.rows(s.train)]
    rule = RuleBased().tune(Xt, s.outs(s.train), s.norm, lam, mu)
    tree = s.fit_router(w, True, kind="tree")        # interpretable alternative (depth-limited tree)
    pols = [RandomPolicy(s.cfg.seed), Always(0), Always(1), Always(2), rule, CheapestPath(),
            BestGlobalHistory().fit(s.outs(s.train), s.norm, lam, mu), RollingHistoryOnly(s.norm, lam, mu),
            Learned(task_only, False, "task-feature-only"), Learned(router, True, "router"),
            Learned(tree, True, "tree-router"), Oracle(s.norm, lam, mu)]
    return pols, router, lam, mu


# ---------------- E3 ----------------
def e3_baselines(s: Study, w: int, pols, lam: float, mu: float, mode: str = "full", n_boot: int = None):
    n_boot = n_boot or s.cfg.n_bootstrap
    runs = {p.name: s.run(p, s.test, lam, mu, w, mode) for p in pols}
    summ = pd.DataFrame({k: summarise(v) for k, v in runs.items()}).T
    base = [k for k in runs if k not in ("router", "oracle")]
    best = max(base, key=lambda k: summ.loc[k, "utility"])
    d_u = paired_bootstrap_ci(runs["router"].utility, runs[best].utility, n_boot, s.cfg.seed)
    d_f = paired_bootstrap_ci(runs["router"].f1, runs[best].f1, n_boot, s.cfg.seed)
    b01, b10, p = mcnemar_exact(runs["router"].success, runs[best].success)
    cmp = {"strongest_baseline": best, "dutility": d_u, "df1": d_f, "mcnemar_b01": b01, "mcnemar_b10": b10,
           "mcnemar_p": p, "n_test_tasks": len(s.test)}
    return summ, cmp, runs


def e3_paired_table(runs: Dict[str, pd.DataFrame], n_boot: int, seed: int) -> pd.DataFrame:
    """Router minus EACH other policy on the same test tasks (paired by task). Effect sizes with 95% bootstrap CIs
    that resample tasks (one paired difference per task), plus exact McNemar on success. Oracle is an upper bound."""
    rows = []
    r = runs["router"]
    for name, b in runs.items():
        if name == "router":
            continue
        assert list(b.task_id) == list(r.task_id), "policies must be compared on identical test tasks"
        du, dul, duh = paired_bootstrap_ci(r.utility, b.utility, n_boot, seed)
        df_, dfl, dfh = paired_bootstrap_ci(r.f1, b.f1, n_boot, seed)
        ds, dsl, dsh = paired_bootstrap_ci(r.success, b.success, n_boot, seed)
        b01, b10, p = mcnemar_exact(r.success, b.success)
        rows.append({"comparison": f"router - {name}", "n_test_tasks": len(r), "d_utility": du, "d_utility_lo": dul,
                     "d_utility_hi": duh, "d_f1": df_, "d_f1_lo": dfl, "d_f1_hi": dfh, "d_success": ds,
                     "d_success_lo": dsl, "d_success_hi": dsh, "router_only_success": b10,
                     "baseline_only_success": b01, "mcnemar_p": p})
    return pd.DataFrame(rows)


# ---------------- E2 ----------------
def e2_learning_curve(s: Study, w: int, fracs=(0.25, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    rows = []
    for f in fracs:
        ids = s.train[: max(2, int(round(len(s.train) * f)))]
        r = s.fit_router(w, True, train_ids=ids)
        run = s.run(Learned(r, True, "router"), s.test, s.cfg.ref_lambda, s.cfg.ref_mu, w)
        rows.append({"train_fraction": f, "n_train_tasks": len(ids), "route_lam": r.lam, "route_mu": r.mu,
                     "test_utility": run.utility.mean(), "test_success": run.success.mean()})
    return pd.DataFrame(rows)


# ---------------- E4 ----------------
def e4_ablation_sensitivity(s: Study, w: int, router: Router, task_only: Router, lam: float, mu: float):
    abl = {}
    for name, r, hist in (("task+history", router, True), ("task-only", task_only, False)):
        abl[name] = summarise(s.run(Learned(r, hist, name), s.test, lam, mu, w))
    grid = []
    for l in s.cfg.lambda_grid:
        for m in s.cfg.mu_grid:
            idx = router.choose(s.X(w)[s.rows(s.test)], l, m)
            os_ = [s.outcomes[t][WF[i]] for t, i in zip(s.test, idx)]
            grid.append({"lam": l, "mu": m,
                         "utility_ref": np.mean([realised_utility(o, s.norm, s.cfg.ref_lambda, s.cfg.ref_mu) for o in os_]),
                         "success": np.mean([o.success for o in os_]), "tokens": np.mean([o.tokens for o in os_]),
                         "latency": np.mean([o.latency for o in os_])})
    g = pd.DataFrame(grid)
    return pd.DataFrame(abl).T, g, pareto_front(g)


def pareto_front(g: pd.DataFrame) -> pd.DataFrame:
    """Non-dominated points: maximise success, minimise tokens."""
    keep = []
    for i, r in g.iterrows():
        dom = ((g.success >= r.success) & (g.tokens <= r.tokens) & ((g.success > r.success) | (g.tokens < r.tokens))).any()
        if not dom: keep.append(i)
    return g.loc[keep].sort_values("tokens")


# ---------------- E5 ----------------
def make_degrader(n_steps: int, seed: int, p_fail: float = 0.5, extra_latency: float = 30.0):
    """From the middle of the test stream: P2 outcome fails with prob 0.5 and gains +30 s latency."""
    onset = n_steps // 2
    def degrade(step: int, wf: str, o: Outcome) -> Outcome:
        if step < onset or wf != "P2":
            return o
        failed = random.Random(seed * 7919 + step).random() < p_fail
        if failed:
            return Outcome(0, 0.0, 0, "error", o.tokens, o.latency + extra_latency, 0)
        return Outcome(o.success, o.f1, o.em, o.status, o.tokens, o.latency + extra_latency, o.rejected)
    return degrade, onset


def e5_degradation(s: Study, w: int, pols, lam: float, mu: float, mode: str = "deployed", block: int = 20):
    degrade, onset = make_degrader(len(s.test), s.cfg.seed)
    runs = {p.name: s.run(p, s.test, lam, mu, w, mode, degrade) for p in pols}
    rows, share = [], {}
    for k, df in runs.items():
        pre, post = df[df.step < onset], df[df.step >= onset]
        rows.append({"policy": k, "utility_pre": pre.utility.mean(), "utility_post": post.utility.mean(),
                     "p2_share_pre": (pre.choice == "P2").mean(), "p2_share_post": (post.choice == "P2").mean()})
        share[k] = (df.choice == "P2").astype(float).rolling(block, min_periods=1).mean().values
    summ = pd.DataFrame(rows)
    rec = {}
    for k in ("router", "rolling-history-only"):
        if k in runs:
            pre_share = summ.set_index("policy").loc[k, "p2_share_pre"]
            sh = share[k]
            after = [i - onset for i in range(onset + block, len(sh)) if sh[i] <= pre_share / 2]
            rec[k] = after[0] if (pre_share > 0 and after) else None   # steps after onset; None = never recovered
    return summ, share, onset, rec


# ---------------- driver ----------------
def run_all(s: Study, outdir: Path, n_boot: Optional[int] = None, evidence: str = "synthetic") -> Dict[str, object]:
    from .integrity import write_run_config
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    from .integrity import status_breakdown
    sb = status_breakdown(s.outcomes)
    write_run_config(outdir, evidence, {"n_tasks": len(s.tasks), "split": (len(s.train), len(s.val), len(s.test)),
                                        "n_trajectory_records": sb["overall"]["records"], "record_status": sb,
                                        "n_pilot_tasks_as_history": len(s.pilot), "nlp": type(s.nlp).__name__})
    e1 = e1_characterisation(s); e1.to_csv(outdir / "E1_characterisation.csv", index=False)
    w, wscore = select_window(s)
    pols, router, lam, mu = build_policies(s, w)
    task_only = [p for p in pols if p.name == "task-feature-only"][0].router
    e3, cmp, runs_f = e3_baselines(s, w, pols, lam, mu, "full", n_boot)
    e3d, cmpd, runs_d = e3_baselines(s, w, pols, lam, mu, "deployed", n_boot)
    e3.to_csv(outdir / "E3_baselines_full.csv"); e3d.to_csv(outdir / "E3_baselines_deployed.csv")
    nb = n_boot or s.cfg.n_bootstrap
    pf, pd_ = e3_paired_table(runs_f, nb, s.cfg.seed), e3_paired_table(runs_d, nb, s.cfg.seed)
    pf.to_csv(outdir / "E3_paired_full.csv", index=False); pd_.to_csv(outdir / "E3_paired_deployed.csv", index=False)
    e2 = e2_learning_curve(s, w); e2.to_csv(outdir / "E2_learning_curve.csv", index=False)
    e4a, e4g, e4p = e4_ablation_sensitivity(s, w, router, task_only, lam, mu)
    e4a.to_csv(outdir / "E4_ablation.csv"); e4g.to_csv(outdir / "E4_sensitivity.csv", index=False)
    e4p.to_csv(outdir / "E4_pareto.csv", index=False)
    e5, share, onset, rec = e5_degradation(s, w, pols, lam, mu, "deployed")
    e5.to_csv(outdir / "E5_degradation.csv", index=False)
    e5f, _, _, recf = e5_degradation(s, w, pols, lam, mu, "full")
    e5f.to_csv(outdir / "E5_degradation_full.csv", index=False)
    out = {"W": w, "W_val_scores": wscore, "eval_lambda": lam, "eval_mu": mu,
           "routing_lambda": router.lam, "routing_mu": router.mu, "E3_full": cmp, "E3_deployed": cmpd,
           "E5_onset_step": onset, "E5_recovery_steps": rec, "E5_recovery_steps_full": recf, "evidence": evidence,
           "n_tasks": len(s.tasks), "n_records": 3 * len(s.tasks), "record_status": sb,
           "split": (len(s.train), len(s.val), len(s.test))}
    make_plots(s, outdir, e2, e3, e4g, e4p, share, onset)
    write_summary(outdir, out, e3, e3d, pf, pd_, cfg=s.cfg)
    return out


def make_plots(s, outdir, e2, e3, e4g, e4p, share, onset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(6, 4)); ax.plot(e2.n_train_tasks, e2.test_utility, "o-")
    ax.set_xlabel("distinct training tasks"); ax.set_ylabel("test utility"); ax.set_title("E2 learning curve")
    f.tight_layout(); f.savefig(outdir / "E2_learning_curve.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(figsize=(7, 4)); e3.utility.plot.barh(ax=ax); ax.set_xlabel("mean test utility")
    ax.set_title("E3 baselines (full-information replay)"); f.tight_layout(); f.savefig(outdir / "E3_baselines.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(figsize=(6, 4)); ax.scatter(e4g.tokens, e4g.success, alpha=.5, label="(lam, mu) grid")
    ax.plot(e4p.tokens, e4p.success, "r-o", label="Pareto frontier"); ax.set_xlabel("mean tokens")
    ax.set_ylabel("success rate"); ax.legend(); ax.set_title("E4 quality vs cost"); f.tight_layout()
    f.savefig(outdir / "E4_pareto.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(figsize=(7, 4))
    for k in ("router", "rolling-history-only", "always-P2"):
        if k in share: ax.plot(share[k], label=k)
    ax.axvline(onset, color="k", ls="--"); ax.set_xlabel("test step"); ax.set_ylabel("rolling P2 share")
    ax.legend(); ax.set_title("E5 traffic routed to P2"); f.tight_layout(); f.savefig(outdir / "E5_p2_share.png", dpi=150); plt.close(f)


MAIN_BASELINES = ("always-P1", "always-P2", "always-P3")


def _ci(v, lo, hi) -> str:
    return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def main_comparisons_md(pf: pd.DataFrame, pdep: pd.DataFrame) -> List[str]:
    """Router minus each single-workflow policy, paired over the SAME test tasks, with 95% bootstrap CIs that
    resample tasks. Reported as effect sizes with intervals; no significance verdict is attached."""
    rows = ["| comparison | replay | test tasks | d F1 [95% CI] | d success [95% CI] | d utility [95% CI] | "
            "router-only / baseline-only successes | exact McNemar p |", "|---|---|---|---|---|---|---|---|"]
    for replay_name, tab in (("full-information", pf), ("deployed", pdep)):
        if tab is None:
            continue
        for b in MAIN_BASELINES:
            m = tab[tab.comparison == f"router - {b}"]
            if m.empty:
                continue
            r = m.iloc[0]
            rows.append(f"| router - {b} | {replay_name} | {int(r.n_test_tasks)} | {_ci(r.d_f1, r.d_f1_lo, r.d_f1_hi)} | "
                        f"{_ci(r.d_success, r.d_success_lo, r.d_success_hi)} | "
                        f"{_ci(r.d_utility, r.d_utility_lo, r.d_utility_hi)} | "
                        f"{int(r.router_only_success)} / {int(r.baseline_only_success)} | {r.mcnemar_p:.3f} |")
    return rows + ["", "Reading: positive = router better. Each difference is paired by task; the CI resamples test tasks. "
                   "Six comparisons are shown without multiplicity correction, so no single interval is a "
                   "significance verdict. A CI that includes 0 means no difference is detectable at this sample size; "
                   "it is not evidence that the policies are equal."]


def write_summary(outdir: Path, out: dict, e3, e3d, pf=None, pdep=None, cfg: Config = CFG):
    from .integrity import display_label, scope_banner, status_sentences, status_table_md
    sb = out.get("record_status")
    o = sb["overall"] if sb else None
    lines = ["# Experiment summary (auto-generated)", "", f"**Evidence: {display_label(out['evidence'])}**", ""]
    lines += scope_banner(out["evidence"], out["n_tasks"], cfg)
    lines += [f"Distinct tasks: {out['n_tasks']}; trajectory records: {out['n_records']}"
              + (f" (ok {o['ok']}, invalid_output {o['invalid_output']}, timeout {o['timeout']}, error {o['error']})" if o else "")
              + f"; split train/val/test: {out['split']}", ""]
    if sb:
        lines += ["## Record status (every non-ok record counts as a failed task outcome, F1 = 0)"] + status_sentences(sb)
        lines += [""] + status_table_md(sb) + [""]
    if pf is not None or pdep is not None:
        lines += ["## Main comparisons: router vs each single workflow (paired, same test tasks, 95% CI over tasks)"]
        lines += main_comparisons_md(pf, pdep) + [""]
    lines += [
             f"Chosen on validation: W={out['W']} (scores {out['W_val_scores']}); routing lambda={out['routing_lambda']}, mu={out['routing_mu']}",
             f"All policies are evaluated under the same reference utility: lambda={out['eval_lambda']}, mu={out['eval_mu']}", "",
             "## E3 (full-information replay)", "```\n" + e3.round(4).to_string() + "\n```", "", f"Comparison: {out['E3_full']}", "",
             "## E3 (deployed replay: history from chosen workflow only)", "```\n" + e3d.round(4).to_string() + "\n```", "",
             f"Comparison: {out['E3_deployed']}", "",
             "## E3 paired effect sizes: router minus each policy, same test tasks, 95% bootstrap CI over tasks",
             "Full-information replay:", "```\n" + (pf.round(4).to_string(index=False) if pf is not None else "n/a") + "\n```",
             "Deployed replay:", "```\n" + (pdep.round(4).to_string(index=False) if pdep is not None else "n/a") + "\n```",
             "Note: the 'strongest baseline' above is the best non-router policy by TEST utility. Choosing it on test can "
             "only make the comparison harder for the router (conservative). Oracle is an upper bound, not a baseline.", "",
             f"## E5: degradation onset at test step {out['E5_onset_step']}; recovery steps (deployed): {out['E5_recovery_steps']}; (full-information): {out['E5_recovery_steps_full']}"]
    (outdir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
