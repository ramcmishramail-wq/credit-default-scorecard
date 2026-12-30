import numpy as np
import pytest

from scorecard.binning import FeatureBinning, fit_binning, merge_equal


def sample(slope=2.0, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    return x, (rng.uniform(size=n) < 1 / (1 + np.exp(1 - slope * (x - 0.5)))).astype(int)


@pytest.mark.parametrize("slope", [-3.0, 0.2, 3.0])
@pytest.mark.parametrize("seed", range(5))
def test_bins_are_monotonic_and_large_enough(slope, seed):
    x, y = sample(slope, seed=seed)
    b = fit_binning("x", x, y, max_bins=5, min_share=0.05)
    steps = np.diff(b.bad_rate)
    assert (steps > 0).all() or (steps < 0).all()
    assert len(b.woe) <= 5
    assert min(b.count) >= 0.05 * len(x)
    assert sum(b.count) == len(x)


def test_woe_and_iv_by_hand():
    # x = 0: 30 good, 10 bad. x = 1: 10 good, 30 bad.
    x = np.repeat([0, 0, 1, 1], [30, 10, 10, 30])
    y = np.repeat([0, 1, 0, 1], [30, 10, 10, 30])
    b = fit_binning("x", x, y)
    assert b.woe == pytest.approx((np.log(3), -np.log(3)))
    assert b.iv == pytest.approx(np.log(3))


def test_counts_agree_with_assignment():
    x, y = sample()
    b = fit_binning("x", x, y)
    which = b.assign(x)
    assert tuple(np.bincount(which)) == b.count
    assert [y[which == i].mean() for i in range(len(b.count))] == pytest.approx(b.bad_rate)


def test_edges_belong_to_the_lower_bin():
    b = FeatureBinning("x", (1.0, 2.0), (0.1, 0.2, 0.3), (1, 1, 1), (0.1, 0.1, 0.1), 0.1)
    assert b.assign([1.0, 1.0001, 2.0, 99.0, -99.0]).tolist() == [0, 1, 1, 2, 0]


def test_constant_feature_carries_nothing():
    b = fit_binning("x", np.ones(100), np.tile([0, 1], 50))
    assert b.edges == () and b.iv == 0


def test_merging_equal_points_matches_the_joined_sample():
    x, y = sample()
    b = fit_binning("x", x, y, max_bins=4)
    merged, points = merge_equal(b, [30, 10, 10, 0])
    assert points == (30, 10, 0)
    assert merged.edges == (b.edges[0], b.edges[2])
    assert sum(merged.count) == len(x)
    which = merged.assign(x)
    assert [y[which == i].mean() for i in range(3)] == pytest.approx(merged.bad_rate)


def test_heavily_tied_feature():
    rng = np.random.default_rng(1)
    x = np.where(rng.uniform(size=3000) < 0.9, 0, rng.integers(1, 5, 3000))
    y = (rng.uniform(size=3000) < np.where(x > 0, 0.6, 0.1)).astype(int)
    b = fit_binning("x", x, y)
    assert b.edges[0] == 0 and b.bad_rate[-1] > 0.5


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="both 0 and 1"):
        fit_binning("x", [1, 2], [0, 0])
    with pytest.raises(ValueError, match="missing"):
        fit_binning("x", [1, np.nan], [0, 1])
    x, y = sample()
    with pytest.raises(ValueError, match="missing"):
        fit_binning("x", x, y).assign([np.nan])
