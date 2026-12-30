import json

import numpy as np
import pandas as pd
import pytest

from scorecard.data import TARGET
from scorecard.features import RISK_DIRECTION, build_features
from scorecard.metrics import auc, brier, calibration_error
from scorecard.model import Scaling, Scorecard, fit_scorecard


@pytest.fixture(scope="module")
def valid(parts):
    return build_features(parts.valid)


def test_scaling_means_what_it_says():
    s = Scaling(600, 20, 40)
    odds = [(1 - p) / p for p in s.pd_from_score([600, 640, 560])]
    assert odds == pytest.approx([20, 40, 10])
    assert s.score_from_pd(s.pd_from_score(517)) == pytest.approx(517)


def test_points_follow_the_expected_direction(card):
    for f in card.features:
        steps = np.diff(card.points[f]) * RISK_DIRECTION[f]
        assert (steps <= 0).all(), f
        assert min(card.points[f]) == 0


def test_score_adds_up(card, valid):
    total = card.base_points + card.contributions(valid).sum(axis=1)
    assert (card.score(valid) == total).all()


def test_accuracy_and_calibration(card, parts, valid):
    p = card.predict_pd(valid)
    assert auc(parts.valid[TARGET], p) > 0.75
    assert calibration_error(parts.valid[TARGET], p) < 0.02


def test_every_range_is_calibrated(card, parts):
    """Weights per bin should leave no range of any feature too harsh or too kind."""
    x, y = build_features(parts.train), parts.train[TARGET].to_numpy()
    p = card.predict_pd(x)
    for f in card.features:
        which = card.binnings[f].assign(x[f])
        for i in range(len(card.points[f])):
            assert p[which == i].mean() == pytest.approx(y[which == i].mean(), abs=0.015), (f, i)


def test_own_bin_weights_beat_the_classic_scorecard(card, parts, valid):
    x, y = build_features(parts.train), parts.train[TARGET]
    classic = fit_scorecard(x, y, own_bin_weights=False)
    assert classic.features == card.features
    y = parts.valid[TARGET]
    assert brier(y, card.predict_pd(valid)) < brier(y, classic.predict_pd(valid))


def test_neighbouring_bins_never_share_points(card):
    for f in card.features:
        assert (np.diff(card.points[f]) != 0).all()


def test_becoming_later_never_raises_the_score(card, parts):
    accounts = parts.valid.head(500)
    worse = accounts.assign(status_1=np.minimum(accounts["status_1"].clip(lower=0) + 1, 9))
    assert (card.score(build_features(worse)) <= card.score(build_features(accounts))).all()


def test_reasons_are_the_largest_shortfalls(card, valid):
    rows = valid.head(200)
    gap = card.contributions(rows) - pd.Series(card.average_points)
    for (_, g), reasons in zip(gap.iterrows(), card.reasons(rows, top=2), strict=True):
        losses = sorted(v for v in g if v <= -0.5)[:2]
        assert [r["points_vs_average"] for r in reasons] == [round(v, 1) for v in losses]


def test_json_round_trip(card, valid, tmp_path):
    card.save(tmp_path / "m.json")
    again = Scorecard.load(tmp_path / "m.json")
    assert again == card
    assert (again.score(valid) == card.score(valid)).all()


def test_unknown_or_broken_model_files_are_refused(card, tmp_path):
    path = tmp_path / "m.json"
    path.write_text('{"format": 99}')
    with pytest.raises(ValueError, match="cannot|not a scorecard"):
        Scorecard.load(path)
    card.save(path)
    body = json.loads(path.read_text())
    body["points"][card.features[0]].pop()
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="one points value per bin"):
        Scorecard.load(path)


def test_missing_feature_is_named(card, valid):
    with pytest.raises(ValueError, match=card.features[0]):
        card.score(valid.drop(columns=card.features[0]))
