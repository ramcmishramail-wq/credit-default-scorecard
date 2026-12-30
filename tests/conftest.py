from pathlib import Path

import pytest

from scorecard.data import TARGET, clean, load_raw, split
from scorecard.features import build_features
from scorecard.model import fit_scorecard

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def raw():
    return load_raw(ROOT / "data/uci_credit_default.csv.gz")


@pytest.fixture(scope="session")
def parts(raw):
    return split(clean(raw))


@pytest.fixture(scope="session")
def card(parts):
    return fit_scorecard(build_features(parts.train), parts.train[TARGET])
