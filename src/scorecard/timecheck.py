"""Does a scorecard built on one month still work in a later month, on other clients?

The outcome of interest, default in October, has a single date, so it cannot be tested through
time. The repayment record can. Here the same recipe predicts who will be at least two months
behind next month, from the three months before. It is built once, on one set of clients in
July, and then applied unchanged to other clients in July, August and September.
"""

from __future__ import annotations

import pandas as pd

from .data import STATUS
from .features import build_features
from .metrics import auc, calibration_error
from .model import fit_scorecard

# Outcome month as numbered in the data (1 = September), and the three months before it.
OUTCOMES = {"July": (3, (4, 5, 6)), "August": (2, (3, 4, 5)), "September": (1, (2, 3, 4))}
BEHIND = 2


def check_over_time(build: pd.DataFrame, others: pd.DataFrame) -> pd.DataFrame:
    """Build on the July outcome of ``build``; measure every month on ``others``.

    Two yardsticks go with it: a scorecard rebuilt for each month, which shows what age has
    cost, and ranking by the latest delay alone.
    """
    rows, card = [], None
    for name, (month, window) in OUTCOMES.items():
        rebuilt = fit_scorecard(build_features(build, window), build[f"status_{month}"] >= BEHIND)
        card = card or rebuilt  # the first month is July
        x = build_features(others, window)
        behind = (others[f"status_{month}"] >= BEHIND).astype(int)
        p = card.predict_pd(x)
        rows.append({
            "outcome_month": name,
            "clients": len(others),
            "auc": auc(behind, p),
            "auc_rebuilt": auc(behind, rebuilt.predict_pd(x)),
            "auc_latest_delay": auc(behind, x["months_late_now"]),
            "predicted": p.mean(),
            "actual": behind.mean(),
            "calibration_error": calibration_error(behind, p),
        })
    return pd.DataFrame(rows)


def status_codes(accounts: pd.DataFrame) -> pd.DataFrame:
    """Share of clients with each repayment status, by month. Codes above 2 are pooled."""
    months = ["September", "August", "July", "June", "May", "April"]
    return pd.DataFrame({
        month: accounts[column].clip(upper=3).value_counts(normalize=True)
        for month, column in zip(months, STATUS, strict=True)
    }).fillna(0.0).sort_index()
