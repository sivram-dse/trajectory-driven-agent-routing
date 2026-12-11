"""Reference implementation of the HotpotQA answer metrics used ONLY to cross-check src/router/scoring.py.

PROVENANCE (be honest at the viva): the official file hotpot_evaluate_v1.py (github.com/hotpotqa/hotpot) could not be
downloaded in the build environment. This reference was written from the behaviour of a published copy of that script
(THUDM/CogQA, hotpot_evaluate_v1.py): normalize = white_space_fix(remove_articles(remove_punc(lower(s)))); EM = normalised
equality; F1 = token-overlap via Counter intersection with (0,0,0) when no overlap or when either normalised string is
yes/no/noanswer and they differ. It is NOT the official file. To fully verify, diff against the official script on real
predictions (see docs/limitations.md).
"""
import re
import string
from collections import Counter


def normalize_answer(s):
    def remove_articles(text): return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text): return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def f1_score(prediction, ground_truth):
    np_, ng = normalize_answer(prediction), normalize_answer(ground_truth)
    zero = (0, 0, 0)
    if np_ in ["yes", "no", "noanswer"] and np_ != ng:
        return zero
    if ng in ["yes", "no", "noanswer"] and np_ != ng:
        return zero
    pt, gt = np_.split(), ng.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return zero
    precision, recall = 1.0 * same / len(pt), 1.0 * same / len(gt)
    return (2 * precision * recall) / (precision + recall), precision, recall


def exact_match_score(prediction, ground_truth):
    return normalize_answer(prediction) == normalize_answer(ground_truth)
