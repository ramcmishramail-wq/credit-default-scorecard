"""What does each step from a simple scorecard to a black box buy?

Every rung is cross-validated on the development clients, on the same folds, so rungs can be
compared pair by pair. The test clients play no part.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .benchmark import challenger_inputs, new_challenger
from .data import TARGET
from .features import build_features
from .metrics import auc, brier
from .model import fit_scorecard

RUNGS = {
    "classic": "Classic scorecard: one weight per feature",
    "ranges": "One weight per range",
    "scorecard": "This scorecard: one weight per range and a ceiling",
    "interactions": "Gradient boosting on the same features",
    "all_inputs": "Gradient boosting on all inputs",
    "curves": "Smooth curves instead of ranges, no ceiling",
    "split": "Two scorecards, for clients late now and not late",
}
IDEAS = ("curves", "split")  # tried next to the scorecard, not steps on the way up
# What each rung is compared with.
STEP_FROM = {
    "ranges": "classic",
    "scorecard": "ranges",
    "interactions": "scorecard",
    "all_inputs": "interactions",
    **dict.fromkeys(IDEAS, "scorecard"),
}


def _two_scorecards(x: pd.DataFrame, y: np.ndarray, new: pd.DataFrame) -> np.ndarray:
    """Segmentation, the usual way to give a scorecard an interaction."""
    p = np.empty(len(new))
    for late in (True, False):
        fit, use = (x["months_late_now"] > 0) == late, (new["months_late_now"] > 0) == late
        card = fit_scorecard(x[fit].reset_index(drop=True), y[fit.to_numpy()])
        p[use.to_numpy()] = card.predict_pd(new[use])
    return p


def overstated_top(y: np.ndarray, p: np.ndarray, share: float = 0.025) -> float:
    """Predicted minus actual default rate among the riskiest ``share`` of clients."""
    top = p >= np.quantile(p, 1 - share)
    return float(p[top].mean() - y[top].mean())


def _one_round(
    x: pd.DataFrame, everything: pd.DataFrame, y: np.ndarray, held: np.ndarray, settings: dict
) -> dict[str, tuple[float, float, float]]:
    """AUC, Brier score and overstated top of every rung, fitted on the other clients."""
    fit = ~held
    x_fit, y_fit = x[fit].reset_index(drop=True), y[fit]
    cards = {form: fit_scorecard(x_fit, y_fit, form=form)
             for form in ("classic", "ranges", "ceiling")}
    same = x[cards["ceiling"].features]

    def boosted(table: pd.DataFrame, **extra) -> np.ndarray:
        model = new_challenger(**settings, **extra).fit(table[fit], y_fit)
        return model.predict_proba(table[held])[:, 1]

    predictions = {
        "classic": cards["classic"].predict_pd(x[held]),
        "ranges": cards["ranges"].predict_pd(x[held]),
        "scorecard": cards["ceiling"].predict_pd(x[held]),
        "interactions": boosted(same),
        "all_inputs": boosted(everything),
        "curves": boosted(same, interaction_cst="no_interactions"),
        "split": _two_scorecards(x_fit, y_fit, x[held]),
    }
    return {
        rung: (auc(y[held], p), brier(y[held], p), overstated_top(y[held], p))
        for rung, p in predictions.items()
    }


def climb(
    accounts: pd.DataFrame, settings: dict | None = None, repeats: int = 2, seed: int = 0
) -> pd.DataFrame:
    """Repeated 5-fold cross-validation of every rung. ``settings`` tune the boosting rungs."""
    y = accounts[TARGET].to_numpy()
    x, everything = build_features(accounts), challenger_inputs(accounts)
    rng = np.random.default_rng(seed)
    folds = [rng.permutation(len(y)) % 5 for _ in range(repeats)]
    rounds = Parallel(n_jobs=-1)(
        delayed(_one_round)(x, everything, y, fold == k, settings or {})
        for fold in folds
        for k in range(5)
    )
    rows = []
    for rung, label in RUNGS.items():
        scores = np.array([r[rung] for r in rounds])
        row = {"rung": rung, "label": label, "folds": len(rounds),
               "auc": scores[:, 0].mean(), "brier": scores[:, 1].mean(),
               "overstated_top": scores[:, 2].mean(),
               "auc_step": np.nan, "brier_step": np.nan, "folds_better": pd.NA}
        if rung in STEP_FROM:
            step = scores - np.array([r[STEP_FROM[rung]] for r in rounds])
            row |= {"auc_step": step[:, 0].mean(), "brier_step": step[:, 1].mean(),
                    "folds_better": int((step[:, 0] > 0).sum())}
        rows.append(row)
    return pd.DataFrame(rows).astype({"folds_better": "Int64"})
