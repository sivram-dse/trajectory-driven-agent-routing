"""Official HotpotQA EM / F1 (proposal section 8; milestone M3).

Logic follows the official hotpot_evaluate_v1.py (normalise: lower, strip punctuation,
drop articles, fix whitespace; yes/no/noanswer need exact match). Malformed or missing
answers score 0. Cross-checked in tests/test_scoring_official.py against a reference written from a published copy of the
official script (not the official file itself); see docs/limitations.md.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Optional, Tuple


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))


def f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (p in special or g in special) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def score(pred: Optional[str], gold: str) -> Tuple[int, float]:
    """(EM, F1); missing/blank prediction => (0, 0.0)."""
    if pred is None or not pred.strip():
        return 0, 0.0
    return exact_match(pred, gold), f1(pred, gold)
