"""The numbers quoted by hand in the README and model card must match the last report."""

import json
import re

import pandas as pd
import pytest

from conftest import ROOT
from scorecard.features import build_features
from scorecard.model import Scorecard


@pytest.fixture(scope="module")
def results():
    return json.loads((ROOT / "docs/results.json").read_text())


def words(path: str) -> str:
    """The text with line breaks removed, so a quote may span lines."""
    return re.sub(r"\s+", " ", (ROOT / path).read_text(encoding="utf-8"))


def points(share: float) -> str:
    return f"{share * 100:.1f} points"


def test_readme(results):
    text = words("README.md")
    ours, other = results["scorecard"]["test"], results["challenger"]["test"]
    gain = results["challenger"]
    low, high = gain["auc_gain_interval"]
    assert f"| {ours['auc']:.3f} | {other['auc']:.3f} |" in text
    assert f"| {points(ours['calibration_error'])} | {points(other['calibration_error'])} |" in text
    assert f"{gain['auc_gain']:.3f} of AUC (95% interval {low:.3f} to {high:.3f})" in text


def test_readme_example():
    card = Scorecard.load(ROOT / "models/scorecard.json")
    x = build_features(pd.read_csv(ROOT / "examples/accounts.csv").head(1))
    text = words("README.md")
    assert f"id 1, score {card.score(x)[0]}, pd {card.predict_pd(x)[0]:.4f}, review" in text
    for reason in card.reasons(x)[0]:
        assert f"{reason['points_vs_average']:+.0f})" in text
    assert len(card.features) == 8 and "eight features" in text


def test_model_card(results):
    text = words("docs/model_card.md")
    ours = results["scorecard"]
    assert f"and {ours['test']['auc']:.3f}. The changes" in text
    top = results["riskiest_tenth"]["scorecard"]
    assert f"predicted {top['predicted']:.0%} defaults and {top['observed']:.0%} occurred" in text
    error, chance = ours["test"]["calibration_error"], ours["calibration_error_by_chance"]
    assert f"{error:.3f} on the test clients, where chance alone gives {chance:.3f}" in text
    ratios = results["impact_ratios"]
    assert min(ratios, key=ratios.get) == "high school"
    assert f"lowest impact ratio is {ratios['high school']:.2f}" in text


def test_method(results):
    text, ladder = words("docs/method.md"), results["ladder"]
    without, with_ = ladder["ranges"]["overstated_top"], ladder["scorecard"]["overstated_top"]
    assert f"riskiest 2.5% of clients by {without * 100:.0f} points" in text
    assert f"gap is about {abs(with_) * 100:.0f} point" in text
    card = Scorecard.load(ROOT / "models/scorecard.json")
    spread = results["robustness"]["ceiling"]
    assert f"ceiling is {card.scaling.ceiling:.0%}, and between {spread['p5']:.0%} and " in text
    assert set(card.features) == {f for f, v in results["robustness"]["selected"].items() if v == 1}
