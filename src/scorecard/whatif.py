"""Roll a client forward month by month and watch the score respond.

A score reacts to history, so "what would raise it?" is a question about future behaviour.
Each step adds a new month, drops the oldest one, and rebuilds every feature from the result,
so linked features always move together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import BILL, PAID, STATUS, validate_accounts
from .features import build_features
from .model import Scorecard

SCENARIOS = ("pays in full", "pays a tenth", "misses")


def usual_spending(accounts: pd.DataFrame) -> pd.Series:
    """New purchases in an average month, worked out from balances and payments.

    A balance grows by what is spent and shrinks by what is paid. Interest and fees cannot be
    told apart from purchases, so they are included.
    """
    grown = accounts[BILL[0]] - accounts[BILL[-1]]
    return ((grown + accounts[PAID[:-1]].sum(axis=1)) / (len(BILL) - 1)).clip(lower=0)


def next_month(
    accounts: pd.DataFrame, scenario: str, spending: float | pd.Series = 0.0
) -> pd.DataFrame:
    """History one month later. Interest and fees are ignored; ``spending`` is new purchases.

    Paying in full or a tenth of the bill is taken to bring the account up to date.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of: {', '.join(SCENARIOS)}")
    if np.any(np.asarray(spending) < 0):
        raise ValueError("spending must not be negative")
    validate_accounts(accounts)
    owed = accounts["bill_1"].clip(lower=0)
    out = accounts.copy()
    for columns in (STATUS, BILL, PAID):
        out[columns[1:]] = accounts[columns[:-1]].to_numpy()
    share = {"pays in full": 1.0, "pays a tenth": 0.1, "misses": 0.0}[scenario]
    paid = owed * share
    out["paid_1"] = paid
    out["bill_1"] = accounts["bill_1"] - paid + spending
    if scenario == "misses":
        behind = accounts["status_1"].clip(lower=0) + 1
        # A client who owes nothing has nothing to miss.
        out["status_1"] = behind.clip(upper=9).where(owed > 0, 0)
    else:
        out["status_1"] = -1 if scenario == "pays in full" else 0
    return out


def score_path(
    card: Scorecard,
    accounts: pd.DataFrame,
    scenario: str,
    months: int = 6,
    spending: float | None = None,
) -> pd.DataFrame:
    """Score of each account now (column 0) and after each further month of the scenario.

    Clients keep spending as they did over the last six months unless ``spending`` is given.
    """
    if months < 1:
        raise ValueError("months must be at least 1")
    if spending is None:
        spending = usual_spending(accounts)
    path = {0: card.score(build_features(accounts))}
    for m in range(1, months + 1):
        accounts = next_month(accounts, scenario, spending)
        path[m] = card.score(build_features(accounts))
    return pd.DataFrame(path, index=accounts.index)
