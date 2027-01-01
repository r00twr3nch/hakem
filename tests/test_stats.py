import pytest

from hakem.stats import bootstrap, kappa, sign_test


def test_interval_matches_the_normal_approximation():
    # 41 better, 22 worse, 57 tie: standard error 6.45 points.
    interval = bootstrap([1] * 41 + [-1] * 22 + [0] * 57)
    assert interval.mean == pytest.approx(19 / 120)
    assert interval.low == pytest.approx(0.158 - 1.96 * 0.0645, abs=0.01)
    assert interval.high == pytest.approx(0.158 + 1.96 * 0.0645, abs=0.01)
    assert not interval.includes_zero


def test_same_input_same_interval():
    assert bootstrap([1, 0, -1, 1]) == bootstrap([1, 0, -1, 1])


def test_all_ties_include_zero():
    assert bootstrap([0] * 10).includes_zero


@pytest.mark.parametrize(
    ("wins", "losses", "expected"),
    [(0, 0, 1), (5, 5, 1), (5, 0, 0.0625), (0, 6, 0.03125), (8, 2, 0.109375)],
)
def test_sign_test(wins, losses, expected):
    assert sign_test(wins, losses) == pytest.approx(expected)


def test_kappa_textbook_case():
    pairs = [("a", "a")] * 20 + [("a", "b")] * 5 + [("b", "a")] * 10 + [("b", "b")] * 15
    assert kappa(pairs) == pytest.approx(0.4)


def test_kappa_extremes():
    assert kappa([("a", "a"), ("b", "b")]) == 1
    assert kappa([("a", "b"), ("b", "a")]) == -1
    assert kappa([("a", "a"), ("a", "b")]) == 0  # the judge always says the same thing
    assert kappa([("a", "a")] * 5) is None
    assert kappa([]) is None
