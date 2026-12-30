"""Measures of ranking, calibration and stability. PD is always "higher = riskier"."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check(y, p) -> tuple[np.ndarray, np.ndarray]:
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("y and p must be one-dimensional and equally long")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("y must contain both 0 and 1")
    return y, p


def auc(y, p) -> float:
    """Chance that a random defaulter ranks above a random non-defaulter; ties count half."""
    y, p = _check(y, p)
    _, group, size = np.unique(p, return_inverse=True, return_counts=True)
    rank = (np.cumsum(size) - (size - 1) / 2)[group]
    bads = y.sum()
    goods = len(y) - bads
    return float((rank[y == 1].sum() - bads * (bads + 1) / 2) / (bads * goods))


def gini(y, p) -> float:
    return 2 * auc(y, p) - 1


def ks(y, p) -> float:
    """Largest gap between the score distributions of defaulters and the rest."""
    y, p = _check(y, p)
    _, group = np.unique(p, return_inverse=True)
    bad = np.cumsum(np.bincount(group, weights=y)) / y.sum()
    good = np.cumsum(np.bincount(group, weights=1 - y)) / (1 - y).sum()
    return float(np.abs(good - bad).max())


def brier(y, p) -> float:
    y, p = _check(y, p)
    return float(np.mean((p - y) ** 2))


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Predicted against observed default rate in equal-sized groups, safest first."""
    y, p = _check(y, p)
    group = pd.qcut(p, bins, labels=False, duplicates="drop")
    frame = pd.DataFrame({"group": group, "predicted": p, "observed": y, "clients": 1})
    return (
        frame.groupby("group")
        .agg(predicted=("predicted", "mean"), observed=("observed", "mean"),
             clients=("clients", "sum"))
        .reset_index(drop=True)
    )


def calibration_error(y, p, bins: int = 10) -> float:
    """Average gap between predicted and observed rate, weighted by group size."""
    t = calibration_table(y, p, bins)
    return float(np.average((t["predicted"] - t["observed"]).abs(), weights=t["clients"]))


def calibration_noise(p, draws: int = 200, bins: int = 10, seed: int = 0) -> float:
    """Calibration error a perfect model would still show, from luck alone.

    Outcomes are redrawn from the predictions themselves, so every gap left is chance.
    """
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    return float(np.mean([
        calibration_error((rng.random(len(p)) < p).astype(int), p, bins) for _ in range(draws)
    ]))


def capture_rate(y, p, share: float = 0.1) -> float:
    """Share of all defaulters found in the riskiest ``share`` of clients."""
    y, p = _check(y, p)
    n = max(1, round(len(y) * share))
    return float(y[np.argsort(-p, kind="stable")[:n]].sum() / y.sum())


def summary(y, p) -> dict[str, float]:
    return {
        "auc": auc(y, p),
        "gini": gini(y, p),
        "ks": ks(y, p),
        "brier": brier(y, p),
        "calibration_error": calibration_error(y, p),
        "capture_top_10pct": capture_rate(y, p),
    }


def bootstrap(y, statistic, *predictions, draws: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of ``statistic(y, *predictions)``, resampling clients.

    Passing two predictions resamples them together, which gives a paired comparison.
    """
    y = np.asarray(y)
    predictions = [np.asarray(p) for p in predictions]
    rng = np.random.default_rng(seed)
    values = []
    while len(values) < draws:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            values.append(statistic(y[i], *(p[i] for p in predictions)))
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index between a reference sample and a new one."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if not len(expected) or not len(actual):
        raise ValueError("both samples must hold at least one value")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(edges, expected), minlength=len(edges) + 1)
    a = np.bincount(np.searchsorted(edges, actual), minlength=len(edges) + 1)
    # Half a client per bin keeps empty bins finite.
    e = (e + 0.5) / (e + 0.5).sum()
    a = (a + 0.5) / (a + 0.5).sum()
    return float(((a - e) * np.log(a / e)).sum())
