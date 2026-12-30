import numpy as np
import pytest
from scipy.stats import norm

from scorecard.portfolio import Book, stress_table, stressed_pd


def book(n=3000, **changes):
    rng = np.random.default_rng(0)
    return Book(**({"pd": rng.uniform(0.02, 0.4, n), "exposure": np.ones(n)} | changes))


def test_stressed_pd_by_hand():
    # Basel's conditional PD: N((N^-1(PD) + sqrt(R) N^-1(q)) / sqrt(1 - R)).
    expected = norm.cdf((norm.ppf(0.05) + 0.2 * norm.ppf(0.999)) / np.sqrt(0.96))
    assert stressed_pd(0.05, 0.999) == pytest.approx(expected)


def test_stress_averages_back_to_the_pd():
    q = (np.arange(20_000) + 0.5) / 20_000
    assert np.mean([stressed_pd(0.1, v) for v in q[::20]]) == pytest.approx(0.1, abs=1e-3)


def test_no_correlation_means_no_bad_years():
    assert stressed_pd(0.1, 0.999, correlation=0) == pytest.approx(0.1)


def test_simulation_agrees_with_the_formula():
    b = book()
    losses = b.simulate(8000)
    assert losses.mean() == pytest.approx(b.loss_rate(), rel=0.02)
    assert np.quantile(losses, 0.99) == pytest.approx(b.loss_rate(0.99), rel=0.03)
    assert (b.simulate(600) == b.simulate(600)).all()


def test_one_large_client_makes_the_tail_worse():
    exposure = np.ones(3000)
    exposure[0] = 1500
    b = book(exposure=exposure)
    assert np.quantile(b.simulate(4000), 0.99) > 1.2 * b.loss_rate(0.99)


def test_stress_table_worsens_down_the_page():
    t = stress_table(book(), margin=0.15)
    assert t["loss_rate"].is_monotonic_increasing
    assert t["profit_rate"].is_monotonic_decreasing


@pytest.mark.parametrize("changes", [
    {"pd": np.array([0.0]), "exposure": np.ones(1)},
    {"pd": np.array([0.1]), "exposure": np.zeros(1)},
    {"pd": np.array([0.1]), "exposure": np.ones(2)},
    {"correlation": 1.0},
])
def test_impossible_books_are_refused(changes):
    with pytest.raises(ValueError):
        book(**changes)
