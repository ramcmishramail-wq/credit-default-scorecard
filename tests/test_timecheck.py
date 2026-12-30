from scorecard.data import MONTHS
from scorecard.timecheck import OUTCOMES, check_over_time, status_codes


def test_only_earlier_months_predict_an_outcome():
    for month, window in OUTCOMES.values():
        assert min(window) == month + 1 and max(window) <= max(MONTHS)


def test_ranking_holds_up_in_later_months(parts):
    t = check_over_time(parts.train, parts.valid).set_index("outcome_month")
    assert list(t.index) == ["July", "August", "September"]
    assert (t["auc"] > t["auc_latest_delay"] + 0.02).all()
    assert (t["auc_rebuilt"] - t["auc"]).max() < 0.01
    assert t.loc["July", "auc"] == t.loc["July", "auc_rebuilt"]
    assert t.loc["August", "calibration_error"] < 0.02


def test_status_codes_show_the_change_in_september(parts):
    t = status_codes(parts.train)
    assert t.sum().round(9).eq(1).all()
    assert t.loc[1, "September"] > 0.1 > 0.01 > t.loc[1, "August"]
