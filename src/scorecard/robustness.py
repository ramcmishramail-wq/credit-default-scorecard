"""Would another sample of clients have produced a different scorecard?

The scorecard is rebuilt from scratch, binning and selection included, on bootstrap samples
of the development clients. Each rebuild is judged on the clients its sample left out.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import auc, calibration_error
from .model import fit_scorecard


@dataclass(frozen=True)
class Robustness:
    refits: int
    auc: np.ndarray  # one value per refit, on clients left out of its sample
    calibration_error: np.ndarray
    selected: dict[str, float]  # share of refits that kept each feature
    pd_low: np.ndarray  # 5th and 95th percentile of each fresh client's PD over refits
    pd_high: np.ndarray

    def summary(self) -> dict:
        def spread(values):
            low, mid, high = np.quantile(values, [0.05, 0.5, 0.95])
            return {"p5": float(low), "median": float(mid), "p95": float(high)}

        return {
            "refits": self.refits,
            "auc": spread(self.auc),
            "calibration_error": spread(self.calibration_error),
            "selected": self.selected,
            "median_pd_range": float(np.median(self.pd_high - self.pd_low)),
        }


def study_robustness(
    features: pd.DataFrame, y, fresh: pd.DataFrame, refits: int = 50, seed: int = 0
) -> Robustness:
    """Refit on ``refits`` bootstrap samples. ``fresh`` clients are only scored, never fitted."""
    if refits < 2:
        raise ValueError("at least 2 refits are needed to measure a spread")
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    aucs, errors, pds, kept = [], [], [], Counter()
    for _ in range(refits):
        rows = rng.integers(0, len(y), len(y))
        out = np.setdiff1d(np.arange(len(y)), rows)
        card = fit_scorecard(features.iloc[rows].reset_index(drop=True), y[rows])
        p = card.predict_pd(features.iloc[out])
        aucs.append(auc(y[out], p))
        errors.append(calibration_error(y[out], p))
        pds.append(card.predict_pd(fresh))
        kept.update(card.features)
    low, high = np.quantile(np.array(pds), [0.05, 0.95], axis=0)
    return Robustness(
        refits=refits,
        auc=np.array(aucs),
        calibration_error=np.array(errors),
        selected={f: kept[f] / refits for f in sorted(features, key=lambda f: (-kept[f], f))},
        pd_low=low,
        pd_high=high,
    )
