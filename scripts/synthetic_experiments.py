"""One command: run E1-E5 on SYNTHETIC trajectories (pipeline demonstration, NOT findings).
  python scripts/synthetic_experiments.py [--out results/synthetic_experiments] [--n 400]"""
import argparse, sys
sys.path.insert(0, "src")
from pathlib import Path
from router.config import CFG
from router.experiments import Study, run_all
from router.features import RegexNLP, SpacyNLP
from router.synthetic import synthetic_study_inputs

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/synthetic_experiments"); ap.add_argument("--n", type=int, default=400)
ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args()
try:
    nlp = SpacyNLP()
except Exception:  # noqa: BLE001
    print("WARNING: spaCy unavailable; synthetic run uses RegexNLP."); nlp = RegexNLP()
tasks, labels, outs, pos, pilot = synthetic_study_inputs(a.n, CFG.n_pilot, CFG.seed)
out = run_all(Study(tasks, labels, outs, pos, pilot, nlp), Path(a.out), a.n_boot, evidence="synthetic")
(Path(a.out) / "README_SYNTHETIC.txt").write_text("SYNTHETIC DEMONSTRATION. These numbers come from a generator, "
                                                 "not from a model run. They are not findings.\n")
print(out); print("SYNTHETIC DEMONSTRATION: not findings. Outputs in", a.out)
