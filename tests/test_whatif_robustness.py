import numpy as np
import pytest

from scorecard.data import STATUS, TARGET
from scorecard.features import build_features
from scorecard.robustness import study_robustness
from scorecard.whatif import next_month, score_path, usual_spending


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


def test_clients_keep_spending_as_before(card, accounts):
    # A steady client who pays 100 of every bill and stays at 500 must spend 100 a month.
    steady = accounts.head(1).assign(**{f"bill_{m}": 500.0 for m in range(1, 7)},
                                     **{f"paid_{m}": 100.0 for m in range(1, 7)})
    assert usual_spending(steady).tolist() == [100]
    assert (usual_spending(accounts) >= 0).all()
    default = score_path(card, accounts, "pays in full", 3)
    same = score_path(card, accounts, "pays in full", 3, usual_spending(accounts))
    assert default.equals(same)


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
    assert 0 < a.calibration_by_chance < np.median(a.calibration_error) < 0.03
    assert (a.ceiling < 0.9).all()
    assert (a.pd_low <= a.pd_high).all()


def test_same_features_survive_every_resample(card, parts):
    """The first version kept or dropped its strongest feature on a coin toss."""
    r = study_robustness(
        build_features(parts.train), parts.train[TARGET], build_features(parts.valid), refits=15
    )
    for f, share in r.selected.items():
        assert share >= 0.9 if f in card.features else share <= 0.4, f
