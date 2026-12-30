import json

import numpy as np
import pandas as pd
import pytest

from scorecard.data import TARGET
from scorecard.features import RISK_DIRECTION, build_features
from scorecard.ladder import overstated_top
from scorecard.metrics import auc, brier, calibration_error
from scorecard.model import Scaling, Scorecard, _fit_steps, fit_scorecard


@pytest.fixture(scope="module")
def valid(parts):
    return build_features(parts.valid)


def test_scaling_means_what_it_says():
    s = Scaling(600, 20, 40)
    odds = [(1 - p) / p for p in s.pd_from_score([600, 640, 560])]
    assert odds == pytest.approx([20, 40, 10])
    assert s.score_from_pd(s.pd_from_score(517)) == pytest.approx(517)


def test_risk_levels_off_at_the_ceiling():
    s = Scaling(600, 20, 40, ceiling=0.75)
    assert s.pd_from_score(600) == pytest.approx(1 / 21)
    assert s.pd_from_score(-5000) == pytest.approx(0.75)
    assert s.pd_from_score(1000) / s.pd_from_score(1040) == pytest.approx(2, abs=0.01)
    assert s.score_from_pd(s.pd_from_score([300, 517])) == pytest.approx([300, 517])
    with pytest.raises(ValueError, match="between 0 and 0.750"):
        s.score_from_pd(0.8)
    with pytest.raises(ValueError, match="ceiling"):
        Scaling(ceiling=0.04)


def test_cutoff_is_the_lowest_score_worth_keeping(card):
    cutoff = card.cutoff(1 / 6)
    at, below = card.scaling.pd_from_score([cutoff, cutoff - 1])
    assert at <= 1 / 6 < below
    # Where even the worst client is worth keeping, everyone passes.
    assert card.cutoff(0.9) == card.base_points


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
    """No range of any feature is too harsh or too kind by more than chance explains."""
    x, y = build_features(parts.train), parts.train[TARGET].to_numpy()
    p = card.predict_pd(x)
    for f in card.features:
        which = card.binnings[f].assign(x[f])
        for i in range(len(card.points[f])):
            here = which == i
            chance = np.sqrt((p[here] * (1 - p[here])).sum()) / here.sum()
            assert abs(p[here].mean() - y[here].mean()) < 2.5 * chance, (f, i)


def test_each_form_improves_on_the_one_before(card, parts, valid):
    x, y = build_features(parts.train), parts.train[TARGET]
    forms = [fit_scorecard(x, y, form=form) for form in ("classic", "ranges")] + [card]
    assert all(f.features == card.features for f in forms)
    errors = [brier(parts.valid[TARGET], f.predict_pd(valid)) for f in forms]
    assert errors[0] > errors[1] > errors[2]
    with pytest.raises(ValueError, match="form"):
        fit_scorecard(x, y, form="cubic")


def test_ceiling_stops_overstating_the_riskiest_clients(card, parts):
    accounts = pd.concat([parts.train, parts.valid])
    x, y = build_features(accounts), accounts[TARGET].to_numpy()
    without = fit_scorecard(build_features(parts.train), parts.train[TARGET], form="ranges")
    assert overstated_top(y, without.predict_pd(x)) > 0.05
    assert abs(overstated_top(y, card.predict_pd(x))) < 0.03


def test_ceiling_fit_does_not_depend_on_where_it_starts(card, parts):
    """The ceiling makes the problem non-convex, so check for other answers."""
    x, y = build_features(parts.train), parts.train[TARGET].to_numpy()
    fits = [_fit_steps(card.binnings, x, y, ceiling=True, start=s) for s in (0.01, 0.1, 0.5)]
    assert [c for _, _, c in fits] == pytest.approx([card.scaling.ceiling] * 3, abs=0.002)
    for f in card.features:
        assert np.ptp([w[f] for _, w, _ in fits], axis=0).max() < 0.02, f


def test_credit_limit_is_left_out_by_choice(card, parts):
    assert "by choice" in card.dropped["credit_limit"]
    x, y = build_features(parts.train), parts.train[TARGET]
    assert "credit_limit" in fit_scorecard(x, y, exclude=()).features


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
