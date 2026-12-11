"""Real pilot, end to end, stopping at the first failure with an actionable message (non-zero exit).
  python scripts/real_pilot.py --data data/hotpot_train_v1.1.json
Order: dataset check -> health (real-pilot) -> LLM smoke test -> collect pilot (resumable) -> validate completeness and
provenance -> train real_pilot bundle -> exploratory experiments + REPORT.md.
There is NO fallback to a mock LLM, synthetic trajectories, regex features, another model or another dataset."""
import argparse, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
py, D, P = sys.executable, a.data, "data/trajectories_pilot.jsonl"
steps = [
    ("dataset check", [py, "scripts/check_data.py", D], "Download hotpot_train_v1.1.json (distractor setting) and pass its path."),
    ("health check (real-pilot)", [py, "scripts/health_check.py", "--mode", "real-pilot", "--data", D],
     "Fix every [FAIL] line above (install packages / spaCy model, `ollama serve`, `ollama pull <model>`)."),
    ("LLM smoke test", [py, "scripts/smoke_llm.py"], "The real model must answer P1, P2 and P3 validly. Check `ollama list` and the model tag in src/router/config.py."),
    ("collect pilot", [py, "scripts/collect.py", "pilot", D], "Re-run this same command to resume. A config/dataset mismatch means move the old data/trajectories_pilot.* files away."),
    ("validate pilot (completeness + provenance)", [py, "scripts/validate_collection.py", "--data", D, "--pilot", P],
     "Re-run collect to fill missing records, or move mismatched files away and collect again."),
    ("train real_pilot bundle", [py, "scripts/train_router.py", "--source", "real_pilot", "--data", D, "--pilot", P],
     "Needs spaCy en_core_web_sm; real bundles are never trained on regex features or synthetic data."),
    ("exploratory experiments + report", [py, "scripts/run_experiments.py", "--evidence", "real-pilot", "--data", D, "--pilot", P],
     "See the EXPERIMENT REFUSED message above."),
]
for name, cmd, hint in steps:
    print(f"\n=== {name} ===", flush=True)
    if subprocess.call(cmd) != 0:
        print(f"\nSTOPPED at step '{name}'.\nWhat to do: {hint}", file=sys.stderr)
        sys.exit(1)
print("\nREAL PILOT COMPLETE (exploratory evidence, 50 tasks). Report: results/real_pilot/REPORT.md")
print("Demo with the real_pilot bundle: python scripts/chat_ui.py --bundle models/real_pilot_bundle.pkl")
