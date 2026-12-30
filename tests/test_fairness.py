import numpy as np
import pandas as pd
import pytest

from scorecard.data import TARGET
from scorecard.fairness import ATTRIBUTES, audit, group_labels, point_gaps, rebuild_without
from scorecard.features import build_features
from scorecard.policy import Economics


def test_audit_compares_groups():
    n = 200
    clients = pd.DataFrame({"sex": [1] * n + [2] * n, "age": 35, "education": 2, "marriage": 1})
    y = np.tile([0, 0, 0, 1], n // 2)
    ok = np.r_[np.tile([True, False], n // 2), np.ones(n, bool)]
    t = audit(clients, y, np.linspace(0, 1, 2 * n), ok).set_index("group")
    assert t.loc["male", "impact_ratio"] == 0.5
    assert t.loc["female", "impact_ratio"] == 1
    assert "under 30" not in t.index
    # The interval holds the ratio, and nothing can be said about a group against itself.
    assert t.loc["male", "impact_low"] < 0.5 < t.loc["male", "impact_high"]
    assert t.loc["female", ["impact_low", "impact_high"]].tolist() == [1, 1]


def test_point_gaps_add_up_to_the_gap_in_scores(card, parts):
    clients = parts.valid
    x = build_features(clients)
    score, p = card.score(x), card.predict_pd(x)
    gaps = point_gaps(card, clients, audit(clients, clients[TARGET], p, score >= 518))
    assert len(gaps) == len(card.features)
    labels = group_labels(clients)
    for attribute, (name, by_feature) in zip(ATTRIBUTES, gaps.items(), strict=True):
        mean = [score[labels[attribute] == group].mean() for group in name.split(" vs ")]
        assert by_feature.sum() == pytest.approx(mean[0] - mean[1])


def test_rebuilding_without_a_part_shows_its_price(parts):
    t = rebuild_without(parts.train.head(9000), Economics(), repeats=1).set_index("scorecard")
    assert t.index[0] == "as built"
    assert t["lowest_ratio"].between(0.5, 1).all()
    built = t.loc["as built"]
    assert built["auc"] - t.loc["without late record", "auc"] > 0.03
    assert abs(built["auc"] - t.loc["with the credit limit", "auc"]) < 0.005
