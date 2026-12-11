"""Real main run, end to end, stopping at the first failure (non-zero exit). Staged collection (D-032):
  python scripts/real_main.py --data data/hotpot_train_v1.1.json --limit 300
Later, to extend the SAME run (already-collected tasks are skipped):  ... --limit 600
Order: health (real-main: pilot validated, Ollama, model) -> LLM smoke test -> collect main (first N stream tasks,
resumable, keeps Windows awake) -> validate (first N complete + provenance) -> train bundle -> experiments + REPORT.md.
Outputs per scope: models/real_main_n<N>_bundle.pkl, results/real_main_n<N>/. No mock, synthetic or fallback paths."""
import argparse, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
ap.add_argument("--limit", type=int, required=True, help="number of stream tasks to collect/analyse (e.g. 300)")
a = ap.parse_args()
py, D, P, M, N = sys.executable, a.data, "data/trajectories_pilot.jsonl", "data/trajectories_main.jsonl", str(a.limit)
bundle, out = f"models/real_main_n{N}_bundle.pkl", f"results/real_main_n{N}"
steps = [
    ("health check (real-main)", [py, "scripts/health_check.py", "--mode", "real-main", "--data", D],
     "Fix every [FAIL] line above. The pilot must be complete and match the current config (prompt version, model, seed)."),
    ("LLM smoke test", [py, "scripts/smoke_llm.py"], "The real model must answer P1, P2 and P3 validly (`ollama list`)."),
    (f"collect main (first {N} stream tasks)", [py, "scripts/collect.py", "main", D, "--limit", N],
     "Re-run this same command to resume. Never delete data/trajectories_main.jsonl to 'fix' a mismatch; ask first."),
    ("validate main (completeness + provenance)", [py, "scripts/validate_collection.py", "--data", D, "--pilot", P,
                                                   "--main", M, "--main-limit", N], "Re-run to resume collection."),
    ("train real_main bundle", [py, "scripts/train_router.py", "--source", "real_main", "--data", D, "--pilot", P,
                                "--main", M, "--main-limit", N, "--out", bundle], "See TRAINING REFUSED above."),
    ("experiments + report", [py, "scripts/run_experiments.py", "--evidence", "real-main", "--data", D, "--pilot", P,
                              "--main", M, "--main-limit", N, "--out", out], "See EXPERIMENT REFUSED above."),
]
for name, cmd, hint in steps:
    print(f"\n=== {name} ===", flush=True)
    if subprocess.call(cmd) != 0:
        print(f"\nSTOPPED at step '{name}'.\nWhat to do: {hint}", file=sys.stderr)
        sys.exit(1)
print(f"\nREAL MAIN COMPLETE: first {N} stream tasks. Report: {out}/REPORT.md")
print(f"Demo with this bundle: python scripts/chat_ui.py --bundle {bundle}")
