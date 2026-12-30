"""From single clients to a whole book: expected loss, bad years and the loss distribution.

Defaults are linked by one shared factor, the state of the economy (the Vasicek model behind
the Basel capital formula). Given the factor, clients default independently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

# Asset correlation the Basel framework sets for revolving retail credit (CRE31).
REVOLVING_CORRELATION = 0.04


def _check(pd_, correlation: float) -> np.ndarray:
    pd_ = np.asarray(pd_, dtype=float)
    if not ((pd_ > 0) & (pd_ < 1)).all():
        raise ValueError("every PD must lie strictly between 0 and 1")
    if not 0 <= correlation < 1:
        raise ValueError("correlation must be at least 0 and below 1")
    return pd_


def stressed_pd(pd_, severity: float, correlation: float = REVOLVING_CORRELATION) -> np.ndarray:
    """PD when the economy is as bad as its worst ``1 - severity`` of outcomes.

    ``severity=0.99`` is a 1-in-100 period. The average over all severities is the PD itself.
    """
    pd_ = _check(pd_, correlation)
    if not 0 < severity < 1:
        raise ValueError("severity must lie strictly between 0 and 1")
    shift = np.sqrt(correlation) * norm.ppf(severity)
    return norm.cdf((norm.ppf(pd_) + shift) / np.sqrt(1 - correlation))


@dataclass(frozen=True)
class Book:
    """A set of clients: their PDs, what they owe, and the share lost when one defaults."""

    pd: np.ndarray
    exposure: np.ndarray
    loss_given_default: float = 0.75
    correlation: float = REVOLVING_CORRELATION

    def __post_init__(self) -> None:
        _check(self.pd, self.correlation)
        if len(self.pd) != len(self.exposure) or (np.asarray(self.exposure) < 0).any():
            raise ValueError("exposure needs one value of 0 or more per client")
        if not np.sum(self.exposure) > 0:
            raise ValueError("the book must hold some exposure")
        if not 0 < self.loss_given_default <= 1:
            raise ValueError("loss_given_default must be in (0, 1]")

    def loss_rate(self, severity: float | None = None) -> float:
        """Loss as a share of exposure: expected, or at a given severity."""
        p = self.pd if severity is None else stressed_pd(self.pd, severity, self.correlation)
        return float(self.loss_given_default * np.average(p, weights=self.exposure))

    def simulate(self, draws: int = 20_000, seed: int = 0) -> np.ndarray:
        """Simulated loss rates, including the luck of which individual clients default."""
        rng = np.random.default_rng(seed)
        limit = norm.ppf(self.pd)
        weight = np.asarray(self.exposure) / np.sum(self.exposure)
        out = np.empty(draws)
        for start in range(0, draws, 500):
            economy = rng.standard_normal((min(500, draws - start), 1))
            p = norm.cdf(
                (limit - np.sqrt(self.correlation) * economy) / np.sqrt(1 - self.correlation)
            )
            out[start : start + 500] = (rng.random(p.shape) < p) @ weight
        return out * self.loss_given_default


STRESS = {"Average": None, "1 in 10": 0.9, "1 in 100": 0.99, "1 in 1,000": 0.999}


def stress_table(book: Book, margin: float) -> pd.DataFrame:
    """Loss and profit in ever worse periods. Margin is earned on what does not default."""
    rows = []
    for name, severity in STRESS.items():
        loss = book.loss_rate(severity)
        default = loss / book.loss_given_default
        rows.append({
            "period": name,
            "default_rate": default,
            "loss_rate": loss,
            "profit_rate": margin * (1 - default) - loss,
        })
    return pd.DataFrame(rows)
