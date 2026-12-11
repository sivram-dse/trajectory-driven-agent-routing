"""Environment health check. Exit 1 if anything REQUIRED for the chosen mode is missing.
  python scripts/health_check.py                          # demo
  python scripts/health_check.py --mode real-pilot --data data/hotpot_train_v1.1.json
  python scripts/health_check.py --mode real-main --data ...
  python scripts/health_check.py --mode real-experiment --scope pilot|main --data ..."""
import argparse, sys
sys.path.insert(0, "src")
from router.config import CFG
from router.health import MODES, Env, render, run_checks

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=MODES, default="demo")
ap.add_argument("--target", choices=["demo", "real"], help=argparse.SUPPRESS)   # old spelling: real -> real-pilot
ap.add_argument("--scope", choices=["pilot", "main"], default="main")
ap.add_argument("--data", default="data/hotpot_train_v1.1.json")
a = ap.parse_args()
mode = "real-pilot" if a.target == "real" else a.mode
fails = render(run_checks(mode, Env(), CFG, a.data, a.scope))
print("\nRESULT:", "NOT READY" if fails else "READY", f"for mode={mode}")
sys.exit(1 if fails else 0)
