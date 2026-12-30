"""Turn six months of account history into behavioural features.

Demographics are deliberately not used here: they are kept for the fairness audit only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .data import MONTHS, validate_accounts

DESCRIPTIONS = {
    "months_late_now": "Months behind in the latest month",
    "worst_late_6m": "Worst delay in the last 6 months",
    "times_late_6m": "Number of months paid late, last 6 months",
    "worst_late_prior": "Worst delay in the 5 months before the latest",
    "credit_limit": "Credit limit (NT$)",
    "utilisation_now": "Share of the limit in use now",
    "utilisation_avg": "Average share of the limit in use",
    "utilisation_change": "Change in limit use over 6 months",
    "payment_ratio_now": "Share of the last bill that was paid",
    "payment_ratio_avg": "Average share of each bill that was paid",
    "paid_avg": "Average monthly payment (NT$)",
    "paid_smallest": "Smallest monthly payment (NT$)",
    "missed_payments": "Months with a bill due but nothing paid",
    "paid_recent": "Average payment, last 2 months (NT$)",
    "months_billed": "Months with a bill, last 6 months",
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
    "paid_recent": -1,
    "months_billed": -1,  # no recent bills means no recent evidence of paying them
}

MONEY = {"credit_limit", "paid_avg", "paid_smallest", "paid_recent"}
COUNTS = {
    "months_late_now", "worst_late_6m", "times_late_6m", "worst_late_prior", "missed_payments",
    "months_billed",
}
# These counts cannot go higher.
MOST = {"times_late_6m": 6, "missed_payments": 5, "months_billed": 6}


def format_value(feature: str, value: float) -> str:
    """A value the way a person would write it: 2, 1,204 or 41%."""
    return f"{value:,.0f}" if feature in MONEY | COUNTS else f"{value:.0%}"


def format_range(feature: str, edges: tuple[float, ...], i: int) -> str:
    """The values that fall in bin ``i``, which holds ``edges[i-1] < x <= edges[i]``."""
    if not edges:
        return "any"
    if feature in COUNTS:
        low = 0 if i == 0 else int(edges[i - 1]) + 1
        if i == len(edges):
            return str(low) if low == MOST.get(feature) else f"{low} or more"
        return str(low) if low == int(edges[i]) else f"{low} to {int(edges[i])}"
    if i == 0:
        # Payments and limits cannot be negative, so "up to 0" is just 0.
        zero = feature in MONEY and edges[0] == 0
        return "0" if zero else f"up to {format_value(feature, edges[0])}"
    low = f"over {format_value(feature, edges[i - 1])}"
    return low if i == len(edges) else f"{low}, up to {format_value(feature, edges[i])}"


def build_features(accounts: pd.DataFrame, window: Sequence[int] = MONTHS) -> pd.DataFrame:
    """Compute the candidate features for each account. Every row stands on its own.

    ``window`` lists the months to look at, latest first. Leave it alone to score; the check
    over time uses shorter, earlier windows.
    """
    validate_accounts(accounts)
    limit = accounts["limit"].to_numpy(float)
    # -2, -1 and 0 all mean "not behind"; only positive codes count months of delay.
    late = np.clip(accounts[[f"status_{m}" for m in window]].to_numpy(float), 0, None)
    bill = accounts[[f"bill_{m}" for m in window]].to_numpy(float)
    paid = accounts[[f"paid_{m}" for m in window]].to_numpy(float)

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
        "utilisation_change": use[:, 0] - use[:, -1],
        "payment_ratio_now": ratio[:, 0],
        "payment_ratio_avg": ratio.mean(axis=1),
        "paid_avg": paid.mean(axis=1),
        "paid_smallest": paid.min(axis=1),
        "missed_payments": (owed & (settled <= 0)).sum(axis=1).astype(float),
        "paid_recent": paid[:, :2].mean(axis=1),
        "months_billed": (bill > 0).sum(axis=1).astype(float),
    }
    return pd.DataFrame(out, index=accounts.index)
