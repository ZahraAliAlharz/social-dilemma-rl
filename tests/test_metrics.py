from social_dilemma_rl.metrics import cooperation_rate, gini


def test_gini_perfect_equality_is_zero():
    assert gini([5, 5, 5, 5]) == 0.0


def test_gini_perfect_inequality_approaches_one():
    n = 100
    values = [0] * (n - 1) + [1]
    g = gini(values)
    assert g > 0.9


def test_gini_empty_or_zero_total_is_zero():
    assert gini([]) == 0.0
    assert gini([0, 0, 0]) == 0.0


def test_cooperation_rate():
    assert cooperation_rate([(0, 0), (0, 0), (0, 1), (1, 1)]) == 0.5
    assert cooperation_rate([]) == 0.0
