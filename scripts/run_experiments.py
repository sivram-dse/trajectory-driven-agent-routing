"""Run E1-E5 from LOGGED trajectories (no LLM calls).
  python scripts/run_experiments.py --evidence real-main  --data D --main M --pilot P --out results/real_main
  python scripts/run_experiments.py --evidence real-pilot --data D --pilot P --out results/real_pilot   (exploratory)
Refuses synthetic data, incomplete logs, metadata mismatches and missing spaCy. Writes REPORT.md with the evidence label."""
import argparse, sys
sys.path.insert(0, "src")
from pathlib import Path
from router.experiments import run_all
from router.integrity import IntegrityError
from router.real import load_real_study, write_report

ap = argparse.ArgumentParser()
ap.add_argument("--evidence", choices=["real-main", "real-pilot"], required=True)
ap.add_argument("--data", required=True); ap.add_argument("--pilot", required=True); ap.add_argument("--main")
ap.add_argument("--out", default=None); ap.add_argument("--n-boot", type=int, default=None)
ap.add_argument("--main-limit", type=int, help="real-main reduced scope (D-032): first N stream tasks")
a = ap.parse_args()
ev = a.evidence.replace("-", "_")
if ev == "real_main" and not a.main:
    sys.exit("--evidence real-main needs --main")
try:
    study, rep = load_real_study(a.data, a.main, a.pilot, ev, main_limit=a.main_limit)
    print(f"tasks used: {len(study.tasks)} | split {len(study.train)}/{len(study.val)}/{len(study.test)}")
    outdir = Path(a.out or f"results/{ev}")
    out = run_all(study, outdir, a.n_boot, evidence=ev)
    print("report:", write_report(outdir, ev, study, rep))
except IntegrityError as e:
    sys.exit(f"EXPERIMENT REFUSED: {e}")
print(out)
if ev == "real_pilot":
    print("NOTE: 50-task pilot results are EXPLORATORY; no significance claim is supported.")
