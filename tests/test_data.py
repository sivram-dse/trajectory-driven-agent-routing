import os
import tempfile
from collections import Counter

from helpers import write_rows
from router.data import Task, build_sample, load_hotpot, stratified_sample


def _pairs(n=600):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "h.json")
    write_rows(p, n)
    return load_hotpot(p)


def test_same_seed_same_ids():
    pairs = _pairs()
    a = [t.task_id for t, _ in stratified_sample(pairs, 120, 42)]
    b = [t.task_id for t, _ in stratified_sample(list(reversed(pairs)), 120, 42)]
    assert a == b and len(a) == 120
    c = [t.task_id for t, _ in stratified_sample(pairs, 120, 43)]
    assert a != c


def test_strata_proportional():
    pairs = _pairs()
    full = Counter((l.qtype, l.level) for _, l in pairs)
    samp = Counter((l.qtype, l.level) for _, l in stratified_sample(pairs, 120, 1))
    for k, v in full.items():
        assert abs(samp[k] - 120 * v / len(pairs)) <= 1


def test_pilot_disjoint_and_stream_fixed():
    pairs = _pairs()
    s = build_sample(pairs, 200, 20, 42)
    main = {t.task_id for t, _ in s.main}
    pilot = {t.task_id for t, _ in s.pilot}
    assert len(main) == 200 and len(pilot) == 20 and not main & pilot
    assert sorted(s.stream_position.values()) == list(range(200))
    s2 = build_sample(pairs, 200, 20, 42)
    assert [t.task_id for t, _ in s.main] == [t.task_id for t, _ in s2.main]
    assert s.stream_position == s2.stream_position


def test_task_view_has_no_labels():
    t, _ = _pairs(10)[0]
    assert set(Task.__dataclass_fields__) == {"task_id", "question", "paragraphs"}
    assert len(t.paragraphs) == 10


def test_short_context_questions_never_sampled():
    pairs = _pairs()
    short = {t.task_id for t, _ in pairs[::7]}
    pairs = [(Task(t.task_id, t.question, t.paragraphs[:8]) if t.task_id in short else t, l) for t, l in pairs]
    s = build_sample(pairs, 200, 20, 42)
    used = {t.task_id for t, _ in s.main} | {t.task_id for t, _ in s.pilot}
    assert not used & short
    assert all(len(t.paragraphs) == 10 for t, _ in s.main + s.pilot)
