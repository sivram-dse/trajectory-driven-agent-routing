from router.scoring import exact_match, f1, normalize_answer, score


def test_normalize():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"


def test_em_f1():
    assert exact_match("the Paris", "paris") == 1
    assert abs(f1("New York City", "New York") - 0.8) < 1e-9
    assert f1("cat", "dog") == 0.0


def test_yes_no_special():
    assert f1("yes it is", "yes") == 0.0
    assert f1("Yes", "yes") == 1.0
    assert f1("no", "yes") == 0.0


def test_malformed_scores_zero():
    assert score(None, "x") == (0, 0.0)
    assert score("   ", "x") == (0, 0.0)
    assert score("x", "x") == (1, 1.0)
