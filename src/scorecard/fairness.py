"""Check how decisions differ between groups the model never sees, why, and at what price.

Three questions, in the order a reviewer would ask them:

- ``audit``: are some groups kept less often than others?
- ``point_gaps``: which parts of the score make the difference?
- ``rebuild_without``: would a scorecard without one of those parts be fairer, and what
  would it cost?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import TARGET
from .features import DESCRIPTIONS, build_features
from .metrics import auc
from .model import EXCLUDED, Scorecard, fit_scorecard
from .policy import Economics

GROUPS = {
    "sex": {1: "male", 2: "female"},
    "education": {1: "graduate school", 2: "university", 3: "high school", 4: "other education"},
    "marriage": {1: "married", 2: "single", 3: "other marital status"},
}
AGE_BANDS = ([0, 29, 39, 49, 120], ["under 30", "30 to 39", "40 to 49", "50 and over"])
ATTRIBUTES = ("sex", "age", "education", "marriage")

# Parts of the score to rebuild without. A part goes as a whole, so that a close relative
# cannot take the place of the feature that was removed.
PARTS = {
    "late record": ("months_late_now", "worst_late_6m", "times_late_6m", "worst_late_prior"),
    "missed and part payments": ("missed_payments", "payment_ratio_now", "payment_ratio_avg"),
    "payment amounts": ("paid_avg", "paid_smallest", "paid_recent"),
    "limit use": ("utilisation_now", "utilisation_avg", "utilisation_change"),
    "months with a bill": ("months_billed",),
}


def group_labels(clients: pd.DataFrame) -> pd.DataFrame:
    out = {name: clients[name].map(codes) for name, codes in GROUPS.items()}
    out["age"] = pd.cut(clients["age"], AGE_BANDS[0], labels=AGE_BANDS[1]).astype(str)
    return pd.DataFrame(out)


def _approval_by_group(labels: pd.Series, approved, min_clients: int) -> pd.DataFrame:
    """Clients and approval rate per group, leaving out groups too small to judge."""
    table = pd.Series(np.asarray(approved, bool)).groupby(labels.to_numpy()).agg(["size", "mean"])
    return table[table["size"] >= min_clients]


def audit(
    clients: pd.DataFrame, y, pd_, approved, min_clients: int = 100, draws: int = 2000
) -> pd.DataFrame:
    """One row per group. ``impact_ratio`` compares approval with the best-treated group.

    ``impact_low`` and ``impact_high`` bound it with 95% confidence, from redrawing the clients
    of each group. ``good_approval_rate`` is approval among clients who did not default, so it
    is not affected by groups having different default rates.
    """
    labels = group_labels(clients)
    frame = pd.DataFrame({"y": np.asarray(y), "pd": np.asarray(pd_), "ok": np.asarray(approved)})
    rng = np.random.default_rng(0)
    rows = []
    for attribute in ATTRIBUTES:
        table = _approval_by_group(labels[attribute], approved, min_clients)
        if table.empty:
            continue
        best = table["mean"].idxmax()
        redrawn = {
            group: rng.binomial(int(n), rate, draws) / n
            for group, (n, rate) in table.iterrows()
        }
        for group, (n, rate) in table.iterrows():
            g = frame[(labels[attribute] == group).to_numpy()]
            low, high = np.quantile(redrawn[group] / redrawn[best], [0.025, 0.975])
            rows.append({
                "attribute": attribute,
                "group": group,
                "clients": int(n),
                "default_rate": g["y"].mean(),
                "predicted_pd": g["pd"].mean(),
                "approval_rate": rate,
                "impact_ratio": rate / table["mean"].max(),
                "impact_low": low,
                "impact_high": high,
                "good_approval_rate": g.loc[g["y"] == 0, "ok"].mean(),
                "auc": auc(g["y"], g["pd"]) if g["y"].nunique() == 2 else np.nan,
            })
    return pd.DataFrame(rows)


def point_gaps(card: Scorecard, clients: pd.DataFrame, audited: pd.DataFrame) -> pd.DataFrame:
    """Why the least-kept group of each attribute scores lower than the most-kept one.

    A score is a sum, so the difference between two groups' average scores splits exactly into
    one part per feature. Columns are named "group vs group"; rows are features.
    """
    labels = group_labels(clients)
    points = card.contributions(build_features(clients))
    out = {}
    for attribute, part in audited.groupby("attribute", sort=False):
        low = part.loc[part["approval_rate"].idxmin(), "group"]
        high = part.loc[part["approval_rate"].idxmax(), "group"]
        means = [points[(labels[attribute] == g).to_numpy()].mean() for g in (low, high)]
        out[f"{low} vs {high}"] = means[0] - means[1]
    return pd.DataFrame(out).rename(index=DESCRIPTIONS)


def _held_out_pd(x: pd.DataFrame, y: np.ndarray, fold: np.ndarray, k: int, exclude) -> tuple:
    fit, held = fold != k, fold == k
    card = fit_scorecard(x[fit].reset_index(drop=True), y[fit], exclude=exclude)
    return held, card.predict_pd(x[held])


def rebuild_without(
    accounts: pd.DataFrame,
    economics: Economics,
    repeats: int = 2,
    seed: int = 0,
    min_clients: int = 400,
) -> pd.DataFrame:
    """Search for a fairer scorecard: leave out one part at a time and compare.

    Clients are scored by 5-fold cross-validation, and everyone whose PD is at or below the
    break-even PD is kept. ``lowest_ratio`` is the lowest impact ratio of any group.
    """
    x, y = build_features(accounts), accounts[TARGET].to_numpy()
    labels = group_labels(accounts)
    variants = {"as built": tuple(EXCLUDED), "with the credit limit": ()}
    variants |= {f"without {part}": (*EXCLUDED, *names) for part, names in PARTS.items()}
    rng = np.random.default_rng(seed)
    folds = [rng.permutation(len(y)) % 5 for _ in range(repeats)]
    jobs = [(name, r, k) for name in variants for r in range(repeats) for k in range(5)]
    held_out = Parallel(n_jobs=-1)(
        delayed(_held_out_pd)(x, y, folds[r], k, variants[name]) for name, r, k in jobs
    )
    pds = {(name, r): np.empty(len(y)) for name in variants for r in range(repeats)}
    for (name, r, _), (held, p) in zip(jobs, held_out, strict=True):
        pds[name, r][held] = p

    rows = []
    for name in variants:
        runs = []
        for r in range(repeats):
            p = pds[name, r]
            keep = p <= economics.break_even_pd
            ratios = {}
            for attribute in ATTRIBUTES:
                rate = _approval_by_group(labels[attribute], keep, min_clients)["mean"]
                ratios |= {group: v / rate.max() for group, v in rate.items()}
            runs.append({"auc": auc(y, p), "profit": economics.profit(y, keep), **ratios})
        mean = pd.DataFrame(runs).mean()
        ratios = mean.drop(["auc", "profit"])
        rows.append({
            "scorecard": name,
            "auc": mean["auc"],
            "profit_per_client": mean["profit"],
            "lowest_ratio": ratios.min(),
            "lowest_group": ratios.idxmin(),
        })
    return pd.DataFrame(rows)
