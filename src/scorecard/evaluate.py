"""Run the whole study once and return every number the report uses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics
from .benchmark import challenger_inputs, tune_challenger
from .data import TARGET, Split
from .fairness import audit, point_gaps, rebuild_without
from .features import build_features
from .ladder import climb
from .model import Scorecard, fit_scorecard
from .policy import Economics, best_cutoff, cutoff_table
from .portfolio import Book, stress_table
from .robustness import Robustness, study_robustness
from .timecheck import check_over_time, status_codes


@dataclass(frozen=True)
class Study:
    scorecard: Scorecard
    economics: Economics
    cutoff: int
    results: dict
    cutoffs: pd.DataFrame
    fairness: pd.DataFrame
    point_gaps: pd.DataFrame
    alternatives: pd.DataFrame
    over_time: pd.DataFrame
    one_month_late: pd.Series  # share of clients with status code 1, by month
    calibration: pd.DataFrame
    robustness: Robustness
    ladder: pd.DataFrame
    by_status: pd.DataFrame
    stress_kept: pd.DataFrame
    stress_all: pd.DataFrame
    simulated_losses: np.ndarray
    test: pd.DataFrame  # y, score and PDs of the test clients, for the figures


def run_study(
    split: Split,
    economics: Economics | None = None,
    draws: int = 1000,
    refits: int = 100,
    repeats: int = 2,
) -> Study:
    """Fit on train, choose on train and valid, report on test.

    ``draws``, ``refits`` and ``repeats`` trade precision for speed.
    """
    economics = economics or Economics()
    train, valid, test = split.train, split.valid, split.test
    y_train, y_valid, y = (part[TARGET].to_numpy() for part in (train, valid, test))

    card = fit_scorecard(build_features(train), y_train)
    x_valid, x_test = build_features(valid), build_features(test)
    score, pd_ = card.score(x_test), card.predict_pd(x_test)

    challenger, settings = tune_challenger(challenger_inputs(train), y_train)
    p_gbm = challenger.predict_proba(challenger_inputs(test))[:, 1]
    with_demographics, _ = tune_challenger(challenger_inputs(train, demographics=True), y_train)
    p_demo = with_demographics.predict_proba(challenger_inputs(test, demographics=True))[:, 1]

    # The cutoff follows from the economics and the calibrated PD. Validation data checks it.
    cutoff = card.cutoff(economics.break_even_pd)
    approved = score >= cutoff

    def gap(y, a, b):
        return metrics.auc(y, a) - metrics.auc(y, b)

    development = pd.concat([train, valid], ignore_index=True)
    robustness = study_robustness(
        build_features(development), development[TARGET], x_test, refits=refits
    )

    ladder = climb(development, settings, repeats=repeats)
    alternatives = rebuild_without(development, economics, repeats=repeats)
    over_time = check_over_time(train, valid)
    fairness = audit(test, y, pd_, approved)
    calibration = metrics.calibration_table(y, pd_)
    by_status = (
        pd.DataFrame({"status": test["status_1"].clip(upper=3), "actual": y, "predicted": pd_})
        .groupby("status")
        .agg(clients=("actual", "size"), actual=("actual", "mean"), predicted=("predicted", "mean"))
        .reset_index()
    )

    # What clients owe now stands in for what would be lost if they defaulted.
    owed = test["bill_1"].clip(lower=0).to_numpy(float)
    everyone = Book(pd_, owed, economics.loss_given_default)
    kept = Book(pd_[approved], owed[approved], economics.loss_given_default)
    losses = kept.simulate(draws * 20)

    grid = range(int(score.min()) // 20 * 20, int(score.max()) + 20, 20)
    results = {
        "sample": {
            name: {"clients": len(part), "default_rate": float(part[TARGET].mean())}
            for name, part in (("train", train), ("valid", valid), ("test", test))
        },
        "scorecard": {
            "valid": metrics.summary(y_valid, card.predict_pd(x_valid)),
            "test": metrics.summary(y, pd_),
            "test_auc_interval": metrics.bootstrap(y, metrics.auc, pd_, draws=draws),
            "calibration_error_by_chance": metrics.calibration_noise(pd_),
        },
        "challenger": {
            "test": metrics.summary(y, p_gbm),
            "test_auc_interval": metrics.bootstrap(y, metrics.auc, p_gbm, draws=draws),
            "auc_gain": gap(y, p_gbm, pd_),
            "auc_gain_interval": metrics.bootstrap(y, gap, p_gbm, pd_, draws=draws),
        },
        "riskiest_tenth": {
            name: metrics.calibration_table(y, p).iloc[-1][["predicted", "observed"]].to_dict()
            for name, p in (("scorecard", pd_), ("challenger", p_gbm))
        },
        "ladder": ladder.set_index("rung")[["auc", "brier", "overstated_top"]].to_dict("index"),
        "robustness": robustness.summary(),
        "over_time": over_time.set_index("outcome_month").to_dict("index"),
        "impact_ratios": dict(zip(fairness["group"], fairness["impact_ratio"], strict=True)),
        "portfolio": {
            "expected_loss_all": everyone.loss_rate(),
            "expected_loss_kept": kept.loss_rate(),
            "loss_1_in_1000_kept": kept.loss_rate(0.999),
            "simulated_mean_kept": float(losses.mean()),
            "simulated_1_in_1000_kept": float(np.quantile(losses, 0.999)),
        },
        "latest_delay_only_auc": metrics.auc(y, x_test["months_late_now"]),
        "demographics": {
            "auc_gain": gap(y, p_demo, p_gbm),
            "auc_gain_interval": metrics.bootstrap(y, gap, p_demo, p_gbm, draws=draws),
        },
        "policy": {
            "break_even_pd": economics.break_even_pd,
            "cutoff": cutoff,
            "best_cutoff_on_valid": best_cutoff(y_valid, card.score(x_valid), economics),
            "approval_rate": float(approved.mean()),
            "default_rate_approved": float(y[approved].mean()),
            "defaulters_declined": float((~approved & (y == 1)).sum() / y.sum()),
            "profit_per_client": economics.profit(y, approved),
            "profit_approve_all": economics.profit(y, np.ones_like(approved)),
        },
    }
    return Study(
        scorecard=card,
        economics=economics,
        cutoff=cutoff,
        results=results,
        cutoffs=cutoff_table(y, score, grid, economics),
        fairness=fairness,
        point_gaps=point_gaps(card, test, fairness),
        alternatives=alternatives,
        over_time=over_time,
        one_month_late=status_codes(development).loc[1],
        calibration=calibration,
        robustness=robustness,
        ladder=ladder,
        by_status=by_status,
        stress_kept=stress_table(kept, economics.margin),
        stress_all=stress_table(everyone, economics.margin),
        simulated_losses=losses,
        test=pd.DataFrame({"y": y, "score": score, "pd": pd_, "challenger": p_gbm}),
    )
