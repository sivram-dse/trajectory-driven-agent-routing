"""Validate the HotpotQA file and write data/dataset_manifest.json (hash, counts, sample-id hash).
  python scripts/check_data.py data/hotpot_train_v1.1.json
Exits non-zero with an explicit message if the file is missing or malformed."""
import hashlib, json, sys
sys.path.insert(0, "src")
from router.config import CFG
from router.data import build_sample, load_hotpot
from router.integrity import IntegrityError, validate_hotpot_file

if len(sys.argv) < 2:
    sys.exit("usage: python scripts/check_data.py <hotpot_train_v1.1.json>")
try:
    m = validate_hotpot_file(sys.argv[1])
except IntegrityError as e:
    sys.exit(f"DATA CHECK FAILED: {e}")
s = build_sample(load_hotpot(sys.argv[1]), CFG.n_main, CFG.n_pilot, CFG.seed)
ids = [t.task_id for t, _ in sorted(s.main, key=lambda p: s.stream_position[p[0].task_id])]
m.update({"seed": CFG.seed, "n_main": len(s.main), "n_pilot": len(s.pilot),
          "main_stream_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
          "pilot_ids_sha256": hashlib.sha256("\n".join(t.task_id for t, _ in s.pilot).encode()).hexdigest()})
(CFG.data_dir / "dataset_manifest.json").write_text(json.dumps(m, indent=2))
print(json.dumps(m, indent=2)); print("DATA CHECK OK")
