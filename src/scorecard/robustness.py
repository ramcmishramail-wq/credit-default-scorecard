"""Would another sample of clients have produced a different scorecard?

The scorecard is rebuilt from scratch, binning and selection included, on bootstrap samples
of the development clients. Each rebuild is judged on the clients its sample left out.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .metrics import auc, calibration_error, calibration_noise, calibration_table
from .model import fit_scorecard


@dataclass(frozen=True)
class Robustness:
    refits: int
    auc: np.ndarray  # one value per refit, on clients left out of its sample
    calibration_error: np.ndarray
    calibration_by_chance: float  # what a perfect model would show on as many clients
    top_gap: np.ndarray  # predicted minus actual default rate in the riskiest tenth
    ceiling: np.ndarray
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
            "calibration_error_by_chance": self.calibration_by_chance,
            "riskiest_tenth_gap": spread(self.top_gap),
            "ceiling": spread(self.ceiling),
            "selected": self.selected,
            "median_pd_range": float(np.median(self.pd_high - self.pd_low)),
        }


def _refit(features: pd.DataFrame, y: np.ndarray, fresh: pd.DataFrame, seed) -> tuple:
    rows = np.random.default_rng(seed).integers(0, len(y), len(y))
    out = np.setdiff1d(np.arange(len(y)), rows)
    card = fit_scorecard(features.iloc[rows].reset_index(drop=True), y[rows])
    p = card.predict_pd(features.iloc[out])
    top = calibration_table(y[out], p).iloc[-1]
    return (
        auc(y[out], p), calibration_error(y[out], p), calibration_noise(p, draws=10),
        top["predicted"] - top["observed"], card.scaling.ceiling, card.features,
        card.predict_pd(fresh),
    )


def study_robustness(
    features: pd.DataFrame, y, fresh: pd.DataFrame, refits: int = 50, seed: int = 0
) -> Robustness:
    """Refit on ``refits`` bootstrap samples. ``fresh`` clients are only scored, never fitted."""
    if refits < 2:
        raise ValueError("at least 2 refits are needed to measure a spread")
    y = np.asarray(y, dtype=int)
    # One seed per refit, so the answer does not depend on how the work is shared out.
    seeds = np.random.SeedSequence(seed).spawn(refits)
    runs = Parallel(n_jobs=-1)(delayed(_refit)(features, y, fresh, s) for s in seeds)
    aucs, errors, noise, top_gaps, ceilings, names, pds = zip(*runs, strict=True)
    kept = Counter(f for features_kept in names for f in features_kept)
    low, high = np.quantile(np.array(pds), [0.05, 0.95], axis=0)
    return Robustness(
        refits=refits,
        auc=np.array(aucs),
        calibration_error=np.array(errors),
        calibration_by_chance=float(np.mean(noise)),
        top_gap=np.array(top_gaps),
        ceiling=np.array(ceilings),
        selected={f: kept[f] / refits for f in sorted(features, key=lambda f: (-kept[f], f))},
        pd_low=low,
        pd_high=high,
    )
