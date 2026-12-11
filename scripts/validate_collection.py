"""Check logged trajectories: completeness (P1/P2/P3 per task) AND provenance metadata (dataset hash, model, prompt,
seed, temperature, timeout, task/record counts, mode).
  python scripts/validate_collection.py --data D --pilot data/trajectories_pilot.jsonl [--main data/trajectories_main.jsonl]"""
import argparse, json, sys
sys.path.insert(0, "src")
from router.config import CFG
from router.data import build_sample, load_hotpot
from router.integrity import IntegrityError, validate_collection_files, validate_hotpot_file, validate_main_prefix

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--pilot", required=True); ap.add_argument("--main")
ap.add_argument("--main-limit", type=int, help="reduced scope (D-032): require the first N stream tasks to be complete")
a = ap.parse_args()
try:
    m = validate_hotpot_file(a.data)
    s = build_sample(load_hotpot(a.data), CFG.n_main, CFG.n_pilot, CFG.seed)
    reps = [validate_collection_files(a.pilot, {t.task_id: i for i, (t, _) in enumerate(s.pilot)}, "pilot", "pilot", m["sha256"])[1]]
    if a.main:
        mpos = {t.task_id: s.stream_position[t.task_id] for t, _ in s.main}
        reps.append(validate_main_prefix(a.main, mpos, a.main_limit, m["sha256"])[1] if a.main_limit else
                    validate_collection_files(a.main, mpos, "main", "main", m["sha256"], min_complete=CFG.min_viable)[1])
except IntegrityError as e:
    sys.exit(f"COLLECTION INVALID: {e}")
for r in reps:
    r.pop("complete_task_ids"); print(json.dumps(r, indent=2))
print("COLLECTION OK (completeness and provenance verified)")
