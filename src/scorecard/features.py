"""Turn six months of account history into behavioural features.

Demographics are deliberately not used here: they are kept for the fairness audit only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import BILL, PAID, STATUS, validate_accounts

DESCRIPTIONS = {
    "months_late_now": "Months behind in the latest month",
    "worst_late_6m": "Worst delay in the last 6 months",
    "times_late_6m": "Number of months paid late, last 6 months",
    "worst_late_prior": "Worst delay in the 5 months before the latest",
    "credit_limit": "Credit limit",
    "utilisation_now": "Share of the limit in use now",
    "utilisation_avg": "Average share of the limit in use",
    "utilisation_change": "Change in limit use over 6 months",
    "payment_ratio_now": "Share of the last bill that was paid",
    "payment_ratio_avg": "Average share of each bill that was paid",
    "paid_avg": "Average monthly payment",
    "paid_smallest": "Smallest monthly payment",
    "missed_payments": "Months with a bill due but nothing paid",
}

# What a credit officer would expect: +1 when more means riskier, -1 when more means safer.
# A feature whose data says the opposite is left out, because it could not be explained.
RISK_DIRECTION = {
    "months_late_now": 1,
    "worst_late_6m": 1,
    "times_late_6m": 1,
    "worst_late_prior": 1,
    "credit_limit": -1,
    "utilisation_now": 1,
    "utilisation_avg": 1,
    "utilisation_change": 1,
    "payment_ratio_now": -1,
    "payment_ratio_avg": -1,
    "paid_avg": -1,
    "paid_smallest": -1,
    "missed_payments": 1,
}


def build_features(accounts: pd.DataFrame) -> pd.DataFrame:
    """Compute the candidate features for each account. Every row stands on its own."""
    validate_accounts(accounts)
    limit = accounts["limit"].to_numpy(float)
    # -2, -1 and 0 all mean "not behind"; only positive codes count months of delay.
    late = np.clip(accounts[STATUS].to_numpy(float), 0, None)
    bill = accounts[BILL].to_numpy(float)
    paid = accounts[PAID].to_numpy(float)

    use = bill / limit[:, None]
    # The payment made in month m settles the statement of the month before it (m + 1).
    due, settled = bill[:, 1:], paid[:, :-1]
    owed = due > 0
    ratio = np.where(owed, np.clip(settled / np.where(owed, due, 1.0), 0, 1), 1.0)

    out = {
        "months_late_now": late[:, 0],
        "worst_late_6m": late.max(axis=1),
        "times_late_6m": (late > 0).sum(axis=1).astype(float),
        "worst_late_prior": late[:, 1:].max(axis=1),
        "credit_limit": limit,
        "utilisation_now": use[:, 0],
        "utilisation_avg": use.mean(axis=1),
        "utilisation_change": use[:, 0] - use[:, 5],
        "payment_ratio_now": ratio[:, 0],
        "payment_ratio_avg": ratio.mean(axis=1),
        "paid_avg": paid.mean(axis=1),
        "paid_smallest": paid.min(axis=1),
        "missed_payments": (owed & (settled <= 0)).sum(axis=1).astype(float),
    }
    return pd.DataFrame(out, index=accounts.index)
