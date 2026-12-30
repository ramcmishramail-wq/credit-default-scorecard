"""Gradient boosting challenger: how much accuracy does the simple scorecard give up?"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .data import ACCOUNT_COLUMNS, DEMOGRAPHIC_COLUMNS
from .features import build_features

GRID = {"max_leaf_nodes": [7, 15], "learning_rate": [0.03, 0.06], "min_samples_leaf": [50, 200]}


def challenger_inputs(accounts: pd.DataFrame, demographics: bool = False) -> pd.DataFrame:
    """Raw account history plus the built features, optionally with demographics."""
    columns = ACCOUNT_COLUMNS + (DEMOGRAPHIC_COLUMNS if demographics else [])
    return pd.concat([accounts[columns], build_features(accounts)], axis=1)


def new_challenger(**settings) -> HistGradientBoostingClassifier:
    """An untrained challenger."""
    fixed = {"max_iter": 200, "l2_regularization": 1.0, "early_stopping": False, "random_state": 0}
    return HistGradientBoostingClassifier(**(fixed | settings))


def tune_challenger(
    x: pd.DataFrame, y, seed: int = 0
) -> tuple[HistGradientBoostingClassifier, dict]:
    """Tune by 5-fold cross-validation on the training sample, then refit on all of it."""
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    search = GridSearchCV(new_challenger(), GRID, scoring="roc_auc", cv=folds, n_jobs=-1)
    search.fit(x, y)
    return search.best_estimator_, search.best_params_
