"""Plain-assert tests (run: python tests/test_demo.py, or pytest if installed)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]
import synth  # noqa: E402


def test_same_seed_same_log():
    a = [r.to_json_line() for r in synth.generate(50, seed=1)]
    b = [r.to_json_line() for r in synth.generate(50, seed=1)]
    assert a == b


def test_three_records_per_task_share_stream_position():
    recs = synth.generate(30, seed=2)
    assert len(recs) == 90
    pos = {}
    for r in recs:
        pos.setdefault(r.task_id, set()).add(r.stream_position)
    assert all(len(p) == 1 for p in pos.values())


def test_features_are_question_only():
    synth.generate(5, seed=3)
    assert len(synth.task_features("syn-0000")) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
