"""Turn a score into a decision, and show what that decision costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Economics:
    """Money per unit of exposure. Illustrative assumptions, not taken from the data."""

    loss_given_default: float = 0.75
    margin: float = 0.15

    def __post_init__(self) -> None:
        if not 0 < self.loss_given_default <= 1 or self.margin <= 0:
            raise ValueError("loss_given_default must be in (0, 1] and margin positive")

    @property
    def break_even_pd(self) -> float:
        """The PD at which expected margin equals expected loss."""
        return self.margin / (self.margin + self.loss_given_default)

    def profit(self, y, approved) -> float:
        """Realised profit per client in the whole book, equal exposure each."""
        y, approved = np.asarray(y), np.asarray(approved, bool)
        gain = np.where(y == 1, -self.loss_given_default, self.margin)
        return float(np.where(approved, gain, 0.0).mean())


def cutoff_table(y, score, cutoffs, economics: Economics) -> pd.DataFrame:
    """Approval rate, default rate and profit when scores at or above a cutoff pass."""
    y, score = np.asarray(y), np.asarray(score)
    rows = []
    for c in cutoffs:
        ok = score >= c
        rows.append({
            "cutoff": int(c),
            "approval_rate": ok.mean(),
            "default_rate_approved": y[ok].mean() if ok.any() else np.nan,
            "defaulters_declined": (~ok & (y == 1)).sum() / max(y.sum(), 1),
            "profit_per_client": economics.profit(y, ok),
        })
    return pd.DataFrame(rows)


def best_cutoff(y, score, economics: Economics) -> int:
    """Cutoff with the highest realised profit. Choose it on the validation sample."""
    score = np.asarray(score)
    cutoffs = np.arange(score.min(), score.max() + 2)
    table = cutoff_table(y, score, cutoffs, economics)
    return int(table.loc[table["profit_per_client"].idxmax(), "cutoff"])
