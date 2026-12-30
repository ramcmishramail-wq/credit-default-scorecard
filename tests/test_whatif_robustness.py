import numpy as np
import pytest

from scorecard.data import STATUS, TARGET
from scorecard.features import build_features
from scorecard.robustness import study_robustness
from scorecard.whatif import next_month, score_path


@pytest.fixture(scope="module")
def accounts(parts):
    return parts.valid.head(300)


def test_history_moves_one_month(accounts):
    new = next_month(accounts, "pays a tenth", spending=50)
    owed = accounts["bill_1"].clip(lower=0)
    assert (new["status_2"] == accounts["status_1"]).all()
    assert (new["bill_6"] == accounts["bill_5"]).all()
    assert np.allclose(new["paid_1"], owed / 10)
    assert np.allclose(new["bill_1"], accounts["bill_1"] - owed / 10 + 50)
    assert (new["limit"] == accounts["limit"]).all()


def test_missing_counts_up_only_when_something_is_owed(accounts):
    new = next_month(accounts, "misses")
    owes = accounts["bill_1"] > 0
    assert (new.loc[owes, "status_1"] > accounts.loc[owes, "status_1"].clip(lower=0)).all()
    assert (new.loc[~owes, "status_1"] == 0).all()


def test_input_is_not_changed(accounts):
    before = accounts.copy()
    next_month(accounts, "misses")
    assert before.equals(accounts)


def test_paying_never_scores_below_missing(card, accounts):
    good = score_path(card, accounts, "pays a tenth", 6)
    bad = score_path(card, accounts, "misses", 6)
    assert (good[0] == bad[0]).all()
    assert (good.loc[:, 1:] >= bad.loc[:, 1:]).all().all()


def test_old_delays_leave_the_record_after_six_months(accounts):
    for _ in range(6):
        accounts = next_month(accounts, "pays in full", spending=100)
    assert (accounts[STATUS] <= 0).all().all()


@pytest.mark.parametrize("arguments", [("wins the lottery", 0), ("misses", -1)])
def test_bad_scenarios_are_refused(accounts, arguments):
    with pytest.raises(ValueError):
        next_month(accounts, *arguments)


def test_recalibration_keeps_the_ranking(card, accounts):
    x = build_features(accounts)
    new = card.recalibrate(x, 0.05)
    assert new.predict_pd(x).mean() == pytest.approx(0.05, abs=0.001)
    assert len(set(new.score(x) - card.score(x))) == 1


def test_robustness_is_measured_and_repeatable(parts):
    x, y = build_features(parts.train), parts.train[TARGET]
    fresh = build_features(parts.valid)
    a, b = (study_robustness(x, y, fresh, refits=4, seed=5) for _ in range(2))
    assert a.summary() == b.summary()
    assert a.auc.min() > 0.72
    assert (a.pd_low <= a.pd_high).all()


def test_core_features_survive_every_resample(parts):
    """The first version kept or dropped its strongest feature on a coin toss."""
    r = study_robustness(
        build_features(parts.train), parts.train[TARGET], build_features(parts.valid), refits=15
    )
    for f in ("months_late_now", "times_late_6m", "paid_avg", "utilisation_avg"):
        assert r.selected[f] >= 0.9, f
