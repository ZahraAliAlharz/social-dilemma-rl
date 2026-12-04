import statistics

from social_dilemma_rl.metrics import bootstrap_ci, cooperation_rate, gini, iqm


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


def test_iqm_of_uniform_values_is_that_value():
    assert iqm([3.0] * 10) == 3.0


def test_iqm_drops_extreme_outlier_more_than_mean_does():
    values = [1.0] * 9 + [1000.0]
    assert iqm(values) < statistics.mean(values)
    assert iqm(values) == 1.0  # the outlier falls entirely outside [0.25n, 0.75n]


def test_iqm_empty_is_zero():
    assert iqm([]) == 0.0


def test_iqm_of_four_values_is_mean_of_middle_two():
    # n=4: window [0.25n, 0.75n] = [1, 3] exactly covers sorted indices 1 and 2.
    assert iqm([4.0, 1.0, 3.0, 2.0]) == 2.5


def test_bootstrap_ci_contains_the_sample_mean():
    values = [2.0, 4.0, 6.0, 8.0, 10.0]
    lo, hi = bootstrap_ci(values, seed=0)
    assert lo <= statistics.mean(values) <= hi


def test_bootstrap_ci_narrows_around_a_constant():
    lo, hi = bootstrap_ci([5.0] * 20, seed=0)
    assert lo == hi == 5.0


def test_bootstrap_ci_empty_is_zero_zero():
    assert bootstrap_ci([]) == (0.0, 0.0)
