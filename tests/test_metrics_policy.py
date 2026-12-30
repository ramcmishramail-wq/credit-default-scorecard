import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from scorecard import metrics
from scorecard.fairness import audit
from scorecard.policy import Economics, best_cutoff, cutoff_table


@pytest.fixture
def scored():
    rng = np.random.default_rng(3)
    p = np.round(rng.beta(2, 5, 4000), 2)  # rounding creates ties
    return (rng.uniform(size=4000) < p).astype(int), p


def test_ranking_metrics_match_reference_libraries(scored):
    y, p = scored
    assert metrics.auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert metrics.ks(y, p) == pytest.approx(ks_2samp(p[y == 1], p[y == 0]).statistic)


def test_calibration_error_spots_a_biased_model(scored):
    y, p = scored
    assert metrics.calibration_error(y, p) < 0.03
    assert metrics.calibration_error(y, np.clip(p + 0.2, 0, 1)) > 0.15


def test_chance_calibration_error_shrinks_with_sample_size(scored):
    _, p = scored
    many = metrics.calibration_noise(np.tile(p, 4), draws=50)
    assert 0 < many < metrics.calibration_noise(p, draws=50) < 0.03


def test_capture_rate():
    assert metrics.capture_rate([1, 0, 0, 1], [0.9, 0.1, 0.2, 0.3], share=0.25) == 0.5


def test_bootstrap_brackets_the_estimate_and_repeats(scored):
    y, p = scored
    low, high = metrics.bootstrap(y, metrics.auc, p, draws=200)
    assert low < metrics.auc(y, p) < high
    assert metrics.bootstrap(y, metrics.auc, p, draws=200) == (low, high)


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert metrics.psi(a, rng.normal(size=5000)) < 0.02
    assert metrics.psi(a, rng.normal(1, 1, 5000)) > 0.25


def test_metrics_need_both_outcomes():
    with pytest.raises(ValueError):
        metrics.auc([0, 0], [0.1, 0.2])


def test_break_even_has_zero_expected_profit():
    e = Economics(0.6, 0.2)
    p = e.break_even_pd
    assert (1 - p) * e.margin - p * e.loss_given_default == pytest.approx(0)


def test_cutoffs_by_hand():
    y, score = np.array([1, 0, 0, 1]), np.array([400, 500, 600, 500])
    e = Economics(0.5, 0.1)
    t = cutoff_table(y, score, [400, 500, 600, 700], e)
    assert t["approval_rate"].tolist() == [1, 0.75, 0.25, 0]
    assert t["profit_per_client"].tolist() == pytest.approx([-0.2, -0.075, 0.025, 0])
    assert t["defaulters_declined"].tolist() == [0, 0.5, 1, 1]
    assert 500 < best_cutoff(y, score, e) <= 600


def test_audit_compares_groups():
    n = 200
    clients = pd.DataFrame({"sex": [1] * n + [2] * n, "age": 35, "education": 2, "marriage": 1})
    y = np.tile([0, 0, 0, 1], n // 2)
    ok = np.r_[np.tile([True, False], n // 2), np.ones(n, bool)]
    t = audit(clients, y, np.linspace(0, 1, 2 * n), ok).set_index("group")
    assert t.loc["male", "impact_ratio"] == 0.5
    assert t.loc["female", "impact_ratio"] == 1
    assert "under 30" not in t.index
