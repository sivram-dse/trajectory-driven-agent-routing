"""Collect trajectories with the real model. Resumable (idempotent by task:workflow).
  python scripts/collect.py pilot data/hotpot_train_v1.1.json
  python scripts/collect.py main  data/hotpot_train_v1.1.json
Fails explicitly if the dataset, Ollama or the model is unavailable. Writes <log>.meta.json (model, prompt version,
seed, temperature, timeout, dataset sha256, sizes). Resuming with a different dataset/config is refused."""
import sys
sys.path.insert(0, "src")
from router.config import CFG
from router.data import build_sample, load_hotpot
from collections import Counter
from router.integrity import IntegrityError, end_session, prepare_meta, start_session, validate_hotpot_file
from router.llm import OllamaClient, ollama_environment
from router.runner import run_stream
from router.serve import ensure_ollama

import argparse
ap = argparse.ArgumentParser(usage="python scripts/collect.py pilot|main <hotpot_train_v1.1.json> [--limit N]")
ap.add_argument("mode", choices=["pilot", "main"]); ap.add_argument("data")
ap.add_argument("--limit", type=int, default=None,
                help="main only: collect the first N tasks of the fixed stream (staged collection, D-032); "
                     "re-run with a larger N to extend")
a = ap.parse_args()
mode, path = a.mode, a.data
if a.limit is not None and (mode != "main" or not 1 <= a.limit <= CFG.n_main):
    sys.exit(f"--limit applies to main only and must be 1..{CFG.n_main}")
try:
    manifest = validate_hotpot_file(path)
except IntegrityError as e:
    sys.exit(f"ERROR: {e}")
ensure_ollama(CFG)   # exits with an explicit message if Ollama or the model tag is missing
s = build_sample(load_hotpot(path), CFG.n_main, CFG.n_pilot, CFG.seed)
llm = OllamaClient(CFG.model, CFG.ollama_url, CFG.timeout_s, CFG.seed, CFG.temperature)
if mode == "pilot":
    items = [(t, l, i) for i, (t, l) in enumerate(s.pilot)]
    out = CFG.data_dir / "trajectories_pilot.jsonl"
else:
    items = [(t, l, s.stream_position[t.task_id]) for t, l in s.main]   # s.main is in stream order
    out = CFG.data_dir / "trajectories_main.jsonl"
n_stream = len(items)   # metadata always records the FULL stream, so a later, larger --limit can resume the same file
if a.limit is not None:
    items = [it for it in items if it[2] < a.limit]
    print(f"staged collection: first {len(items)} of {n_stream} stream tasks", flush=True)
try:
    prepare_meta(out, mode, manifest["sha256"], n_stream, CFG)
    sess = start_session(out, ollama_environment(CFG.ollama_url, CFG.model))   # refuses a changed model digest
except IntegrityError as e:
    sys.exit(f"ERROR: {e}")
print(f"session: Ollama {sess['ollama_version']}, model digest {sess['model_digest'][:12]}, Python {sess['python']}"
      + ("  WARNING: Ollama version differs from earlier sessions (recorded)" if sess["ollama_version_changed"] else ""),
      flush=True)
new_status = Counter()
# Keep Windows out of (Modern) Standby while collecting: standby throttles or freezes runs and corrupts latency (D-028, D-030).
_awake = sys.platform == "win32"
if _awake:
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    print("keep-awake: on (Windows will not sleep during collection; the display may still turn off)", flush=True)
def _on_record(r):
    new_status[r.status.value] += 1
    print(r.record_id, r.status.value, f"{r.latency_s:.0f}s", flush=True)
outcome = "interrupted"
try:
    n = run_stream(items, llm, out, CFG, on_record=_on_record)
    outcome = "completed"
finally:
    end_session(out, sum(new_status.values()), dict(new_status), outcome)
    if _awake:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
print("new records:", n, "| next: python scripts/validate_collection.py --data", path, "--pilot data/trajectories_pilot.jsonl")
