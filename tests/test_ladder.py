from scorecard.ladder import RUNGS, STEP_FROM, climb


def test_ladder(parts):
    t = climb(parts.train.head(6000), repeats=1).set_index("rung")
    assert list(t.index) == list(RUNGS)
    assert t["auc"].between(0.7, 0.85).all()
    assert (t["folds"] == 5).all()
    for rung, base in STEP_FROM.items():
        assert abs(t.loc[rung, "auc"] - t.loc[base, "auc"] - t.loc[rung, "auc_step"]) < 1e-9
        assert 0 <= t.loc[rung, "folds_better"] <= 5
