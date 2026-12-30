"""What does each step from a simple scorecard to a black box buy?

Every rung is cross-validated on the development clients, on the same folds, so rungs can be
compared pair by pair. The test clients play no part.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .benchmark import challenger_inputs, new_challenger
from .data import TARGET
from .features import build_features
from .metrics import auc, brier
from .model import fit_scorecard

RUNGS = {
    "classic": "Classic scorecard, one weight per feature",
    "scorecard": "This scorecard, one weight per range",
    "curves": "Same features, smooth curves instead of ranges",
    "interactions": "Same features, which may also interact",
    "all_inputs": "All inputs: gradient boosting",
    "split": "Two scorecards, for clients late now and not late",
}
# What each rung is compared with.
STEP_FROM = {
    "scorecard": "classic",
    "curves": "scorecard",
    "interactions": "curves",
    "all_inputs": "interactions",
    "split": "scorecard",
}


def _two_scorecards(x: pd.DataFrame, y: np.ndarray, new: pd.DataFrame) -> np.ndarray:
    """Segmentation, the usual way to give a scorecard an interaction."""
    p = np.empty(len(new))
    for late in (True, False):
        fit, use = (x["months_late_now"] > 0) == late, (new["months_late_now"] > 0) == late
        card = fit_scorecard(x[fit].reset_index(drop=True), y[fit.to_numpy()])
        p[use.to_numpy()] = card.predict_pd(new[use])
    return p


def climb(
    accounts: pd.DataFrame, settings: dict | None = None, repeats: int = 2, seed: int = 0
) -> pd.DataFrame:
    """Repeated 5-fold cross-validation of every rung. ``settings`` tune the boosting rungs."""
    settings = settings or {}
    y = accounts[TARGET].to_numpy()
    x, everything = build_features(accounts), challenger_inputs(accounts)
    rng = np.random.default_rng(seed)
    scores: dict[str, list[tuple[float, float]]] = {rung: [] for rung in RUNGS}
    for _ in range(repeats):
        fold = rng.permutation(len(y)) % 5
        for k in range(5):
            fit, held = fold != k, fold == k
            x_fit, y_fit = x[fit].reset_index(drop=True), y[fit]
            card = fit_scorecard(x_fit, y_fit)
            classic = fit_scorecard(x_fit, y_fit, own_bin_weights=False)

            def boosted(
                table: pd.DataFrame, fit=fit, held=held, y_fit=y_fit, **extra
            ) -> np.ndarray:
                model: HistGradientBoostingClassifier = new_challenger(**settings, **extra)
                return model.fit(table[fit], y_fit).predict_proba(table[held])[:, 1]

            predictions = {
                "classic": classic.predict_pd(x[held]),
                "scorecard": card.predict_pd(x[held]),
                "curves": boosted(x[card.features], interaction_cst="no_interactions"),
                "interactions": boosted(x[card.features]),
                "all_inputs": boosted(everything),
                "split": _two_scorecards(x_fit, y_fit, x[held]),
            }
            for rung, p in predictions.items():
                scores[rung].append((auc(y[held], p), brier(y[held], p)))

    rows = []
    for rung, label in RUNGS.items():
        a, b = np.array(scores[rung]).T
        step = a - np.array(scores[STEP_FROM[rung]])[:, 0] if rung in STEP_FROM else None
        rows.append({
            "rung": rung,
            "label": label,
            "auc": float(a.mean()),
            "brier": float(b.mean()),
            "step": None if step is None else float(step.mean()),
            "folds_better": None if step is None else int((step > 0).sum()),
            "folds": len(a),
        })
    return pd.DataFrame(rows).astype({"step": float, "folds_better": "Int64"})
