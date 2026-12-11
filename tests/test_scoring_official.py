"""Cross-check scoring.py against a documented reference of the official HotpotQA metric (see fixture docstring)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
import hotpot_official_reference as ref  # noqa: E402
from router.scoring import exact_match, f1, normalize_answer, score  # noqa: E402

CASES = [  # (prediction, gold)
    ("Paris", "Paris"), ("paris", "PARIS"), ("The Paris", "Paris"), ("a  dog", "dog"), ("An apple.", "apple"),
    ("  New   York  ", "new york"), ("New York City", "New York"), ("Barack Obama", "Obama"), ("Obama", "Barack Obama"),
    ("yes", "yes"), ("Yes.", "yes"), ("yes it is", "yes"), ("no", "yes"), ("noanswer", "noanswer"), ("noanswer", "no"),
    ("yes", "Yes, indeed"), ("cat", "dog"), ("", "dog"), ("   ", "dog"), ("the", "a"), ("1,000", "1000"),
    ("O'Brien", "OBrien"), ("U.S.A.", "USA"), ("Eiffel Tower, Paris", "The Eiffel Tower"), ("red red blue", "red blue blue"),
    ("a b c d", "d c b a"), ("Marie Curie (physicist)", "Marie Curie"),
]


def test_matches_reference_on_fixed_cases():
    for p, g in CASES:
        assert normalize_answer(p) == ref.normalize_answer(p), (p,)
        assert exact_match(p, g) == int(ref.exact_match_score(p, g)), (p, g)
        assert abs(f1(p, g) - ref.f1_score(p, g)[0]) < 1e-12, (p, g)


def test_hand_computed_values():
    assert exact_match("The Beatles.", "beatles") == 1                 # articles, punctuation, case
    assert normalize_answer("  a   Dog\t") == "dog"                    # whitespace and article
    assert abs(f1("New York City", "New York") - 0.8) < 1e-12         # P=2/3, R=1
    assert abs(f1("Barack Obama", "Obama") - 2 / 3) < 1e-12           # P=1/2, R=1
    assert abs(f1("red red blue", "red blue blue") - 2 / 3) < 1e-12   # multiset overlap = 2 of 3
    assert f1("yes it is", "yes") == 0.0 and f1("Yes.", "yes") == 1.0  # yes/no need exact normalised match
    assert f1("no", "yes") == 0.0 and f1("noanswer", "no") == 0.0
    assert f1("cat", "dog") == 0.0


def test_malformed_and_missing_answers_score_zero():
    assert score(None, "x") == (0, 0.0)
    assert score("", "x") == (0, 0.0)
    assert score("   \n", "x") == (0, 0.0)
    assert score("!!!", "x") == (0, 0.0)       # punctuation-only normalises to empty -> no overlap
    assert score("x", "x") == (1, 1.0)
