import gzip

import numpy as np
import pandas as pd
import pytest

from scorecard.data import DEMOGRAPHIC_COLUMNS, TARGET, clean, load_raw, split, validate_accounts
from scorecard.features import DESCRIPTIONS, RISK_DIRECTION, build_features, format_range


def account(**changes):
    row = {"limit": 1000.0}
    for m in range(1, 7):
        row |= {f"status_{m}": 0, f"bill_{m}": 500.0, f"paid_{m}": 100.0}
    return pd.DataFrame([row | changes])


def test_matches_the_published_counts(raw):
    assert len(raw) == 30_000
    assert raw[TARGET].sum() == 6_636


def test_edited_file_is_refused(tmp_path):
    path = tmp_path / "x.csv.gz"
    path.write_bytes(gzip.compress(b"ID\n1\n"))
    with pytest.raises(ValueError, match="checksum"):
        load_raw(path)


def test_clean_drops_repeats_and_undocumented_codes(raw):
    df = clean(raw)
    assert len(raw) - len(df) == 35
    assert set(df["education"]) == {1, 2, 3, 4}
    assert set(df["marriage"]) == {1, 2, 3}


def test_split_is_disjoint_complete_and_stratified(raw, parts):
    ids = [set(p["id"]) for p in (parts.train, parts.valid, parts.test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(map(len, ids)) == len(clean(raw))
    rates = [p[TARGET].mean() for p in (parts.train, parts.valid, parts.test)]
    assert max(rates) - min(rates) < 0.001


def test_split_is_repeatable(raw, parts):
    again = split(clean(raw))
    assert again.test["id"].tolist() == parts.test["id"].tolist()


@pytest.mark.parametrize(
    "changes", [{"limit": 0}, {"status_1": 12}, {"paid_3": -1}, {"bill_2": np.nan}, {"limit": "x"}]
)
def test_impossible_accounts_are_refused(changes):
    with pytest.raises(ValueError):
        validate_accounts(account(**changes))


def test_missing_column_is_named():
    with pytest.raises(ValueError, match="paid_6"):
        validate_accounts(account().drop(columns="paid_6"))


def test_features_by_hand():
    f = build_features(
        account(status_1=2, status_2=-1, status_4=1, bill_1=800.0, bill_2=400.0, paid_1=100.0,
                bill_3=600.0, paid_2=0.0, bill_6=200.0)
    ).iloc[0]
    assert f["months_late_now"] == 2
    assert f["worst_late_6m"] == 2
    assert f["times_late_6m"] == 2
    assert f["worst_late_prior"] == 1
    assert f["utilisation_now"] == pytest.approx(0.8)
    assert f["utilisation_change"] == pytest.approx(0.6)
    # The latest payment (paid_1) is set against the statement before it (bill_2).
    assert f["payment_ratio_now"] == pytest.approx(100 / 400)
    assert f["missed_payments"] == 1
    assert f["paid_recent"] == pytest.approx(50)
    assert f["months_billed"] == 6


def test_an_earlier_window_never_looks_at_later_months():
    window = (4, 5, 6)
    before = build_features(account(status_4=2, bill_5=0.0), window)
    later = {f"{c}_{m}": 9 for c in ("status", "bill", "paid") for m in (1, 2, 3)}
    pd.testing.assert_frame_equal(
        before, build_features(account(status_4=2, bill_5=0.0, **later), window)
    )
    assert before.loc[0, ["months_late_now", "months_billed"]].tolist() == [2, 2]


def test_nothing_owed_counts_as_paid():
    f = build_features(account(**{f"bill_{m}": -5.0 for m in range(1, 7)},
                               **{f"paid_{m}": 0.0 for m in range(1, 7)})).iloc[0]
    assert f["payment_ratio_avg"] == 1
    assert f["missed_payments"] == 0
    assert f["months_billed"] == 0


def test_features_ignore_demographics_target_and_other_rows(parts):
    rows = parts.train.head(50)
    changed = rows.assign(**{c: 1 for c in DEMOGRAPHIC_COLUMNS}, **{TARGET: 0})
    pd.testing.assert_frame_equal(build_features(rows), build_features(changed))
    pd.testing.assert_frame_equal(build_features(rows).tail(5), build_features(rows.tail(5)))


def test_ranges_read_naturally():
    late = (0.0, 1.0)
    assert [format_range("months_late_now", late, i) for i in range(3)] == ["0", "1", "2 or more"]
    times = (0.0, 3.0, 5.0)
    labels = [format_range("times_late_6m", times, i) for i in range(4)]
    assert labels == ["0", "1 to 3", "4 to 5", "6"]
    assert format_range("paid_avg", (0.0, 2049.6), 0) == "0"
    assert format_range("paid_avg", (0.0, 2049.6), 1) == "over 0, up to 2,050"
    assert format_range("utilisation_avg", (0.414,), 1) == "over 41%"


def test_every_feature_is_described(parts):
    names = set(build_features(parts.train.head()).columns)
    assert names == set(DESCRIPTIONS) == set(RISK_DIRECTION)
