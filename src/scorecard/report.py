"""Write docs/results.md, its figures and results.json from a finished study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

from .calculator import render_calculator
from .evaluate import Study
from .features import DESCRIPTIONS
from .ladder import IDEAS, STEP_FROM

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "figure.dpi": 150,
}
REFERENCE = {"color": MUTED, "linewidth": 1.5, "linestyle": (0, (6, 4))}


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def _roc(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, group = np.unique(-p, return_inverse=True)
    bad = np.cumsum(np.bincount(group, weights=y)) / y.sum()
    good = np.cumsum(np.bincount(group, weights=1 - y)) / (1 - y).sum()
    return np.r_[0, good], np.r_[0, bad]


def draw_figures(study: Study, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    t, r = study.test, study.results
    y = t["y"].to_numpy()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.6, 5))
        for name, column, color, key in (
            ("Scorecard", "pd", BLUE, "scorecard"),
            ("Gradient boosting", "challenger", ORANGE, "challenger"),
        ):
            ax.plot(*_roc(y, t[column].to_numpy()), color=color,
                    label=f"{name}, AUC {r[key]['test']['auc']:.3f}")
        ax.plot([0, 1], [0, 1], label="Random, AUC 0.500", **REFERENCE)
        ax.set(title="Ranking on test clients", xlabel="Share of non-defaulters flagged",
               ylabel="Share of defaulters flagged", xlim=(0, 1), ylim=(0, 1.01))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="lower right")
        _save(fig, folder / "roc.png")

        fig, ax = plt.subplots(figsize=(5.6, 5))
        c = study.calibration
        top = float(c[["predicted", "observed"]].to_numpy().max()) * 1.1
        ax.plot([0, top], [0, top], label="Perfect calibration", **REFERENCE)
        ax.plot(c["predicted"], c["observed"], "o", color=BLUE, markersize=9,
                markeredgecolor="white", markeredgewidth=2, label="Tenth of test clients")
        ax.set(title="Predicted against actual default rate", xlabel="Predicted",
               ylabel="Actual", xlim=(0, top), ylim=(0, top))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(loc="upper left")
        _save(fig, folder / "calibration.png")

        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        edges = np.arange(t["score"].min() // 20 * 20, t["score"].max() + 21, 20)
        for label, value, color in (("Did not default", 0, BLUE), ("Defaulted", 1, ORANGE)):
            s = t.loc[y == value, "score"]
            h = np.histogram(s, edges)[0] / len(s)
            ax.stairs(h, edges, color=color, linewidth=2, label=label)
            ax.stairs(h, edges, color=color, alpha=0.1, fill=True)
        ax.axvline(study.cutoff, **REFERENCE)
        ax.annotate(f"Cutoff {study.cutoff}", (study.cutoff, 1), (-6, -4), ha="right", va="top",
                    xycoords=("data", "axes fraction"), textcoords="offset points", color=MUTED)
        ax.set(title="Scores of clients who did and did not default", xlabel="Score",
               ylabel="Share of each group")
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(loc="upper left")
        _save(fig, folder / "scores.png")

        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        k = study.cutoffs
        ax.plot(k["cutoff"], k["profit_per_client"] * 100, color=BLUE)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(study.cutoff, **REFERENCE)
        ax.annotate(f"Cutoff {study.cutoff}", (study.cutoff, 0), (-6, 6), ha="right",
                    xycoords=("data", "axes fraction"), textcoords="offset points", color=MUTED)
        ax.set(title="Profit by score cutoff, illustrative economics", xlabel="Lowest score kept",
               ylabel="Profit per 100 of exposure")
        _save(fig, folder / "profit.png")

        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        losses = study.simulated_losses
        ax.hist(losses, bins=60, color=BLUE, edgecolor="white", linewidth=0.8)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        lines = (("Average", losses.mean(), "right"),
                 ("1 in 1,000", np.quantile(losses, 0.999), "right"))
        for label, value, side in lines:
            ax.axvline(value, **REFERENCE)
            ax.annotate(f"{label}: {value:.1%}", (value, 1), (-6, -4), ha=side, va="top",
                        xycoords=("data", "axes fraction"), textcoords="offset points",
                        color=MUTED)
        ax.set(title="Simulated loss on the kept clients", xlabel="Loss, share of what they owe")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        _save(fig, folder / "losses.png")


def _markdown(frame: pd.DataFrame) -> str:
    rows = [list(frame.columns), ["---"] * frame.shape[1], *frame.astype(str).values.tolist()]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _pct(v: float) -> str:
    return f"{v:.1%}"


def _interval(pair) -> str:
    return f"{pair[0]:.3f} to {pair[1]:.3f}"


def render(study: Study) -> str:
    r, p = study.results, study.results["policy"]
    s, g = r["scorecard"], r["challenger"]
    names = {
        "auc": "AUC", "gini": "Gini", "ks": "KS", "brier": "Brier score (lower is better)",
        "calibration_error": "Calibration error (lower is better)",
        "capture_top_10pct": "Defaulters found in the riskiest 10%",
    }
    compare = pd.DataFrame([
        {"Measure": label, "Scorecard": f"{s['test'][k]:.3f}",
         "Gradient boosting": f"{g['test'][k]:.3f}"} for k, label in names.items()
    ])
    table = study.scorecard.table()
    card = pd.DataFrame({
        "Feature": table["description"], "Range": table["range"],
        "Training clients": table["clients"].map("{:,}".format),
        "Default rate": table["default_rate"].map(_pct), "Points": table["points"],
    })
    dropped = pd.DataFrame(
        [{"Feature": f"`{f}`", "Why": why} for f, why in study.scorecard.dropped.items()]
    )
    k = study.cutoffs
    cut = pd.DataFrame({
        "Cutoff": k["cutoff"], "Kept": k["approval_rate"].map(_pct),
        "Default rate of kept": [
            "none kept" if np.isnan(v) else _pct(v) for v in k["default_rate_approved"]
        ],
        "Defaulters declined": k["defaulters_declined"].map(_pct),
        "Profit per 100": (k["profit_per_client"] * 100).map("{:.2f}".format),
    })
    f = study.fairness
    fair = pd.DataFrame({
        "Attribute": f["attribute"], "Group": f["group"], "Clients": f["clients"],
        "Actual default": f["default_rate"].map(_pct), "Predicted": f["predicted_pd"].map(_pct),
        "Kept": f["approval_rate"].map(_pct),
        "Impact ratio": [
            "best treated" if r.impact_ratio == 1
            else f"{r.impact_ratio:.2f} ({r.impact_low:.2f} to {r.impact_high:.2f})"
            for r in f.itertuples()
        ],
        "Good clients kept": f["good_approval_rate"].map(_pct),
        "AUC": f["auc"].map("{:.3f}".format),
    })
    parts = study.point_gaps
    parts = pd.concat([parts, parts.sum().to_frame("**All**").T])
    gaps = parts.map("{:+.1f}".format).rename_axis("Feature").reset_index()
    v = study.alternatives
    alternatives = pd.DataFrame({
        "Scorecard": v["scorecard"],
        "AUC": v["auc"].map("{:.4f}".format),
        "Profit per 100": (v["profit_per_client"] * 100).map("{:.2f}".format),
        "Lowest impact ratio": [
            f"{r.lowest_ratio:.2f}, {r.lowest_group}" for r in v.itertuples()
        ],
    })
    o, code_1 = study.over_time, study.one_month_late.map(_pct)
    over_time = pd.DataFrame({
        "Month": o["outcome_month"], "Clients": o["clients"].map("{:,}".format),
        "AUC of the July scorecard": o["auc"].map("{:.3f}".format),
        "AUC if rebuilt for the month": o["auc_rebuilt"].map("{:.3f}".format),
        "AUC of the latest delay alone": o["auc_latest_delay"].map("{:.3f}".format),
        "Predicted": o["predicted"].map(_pct), "Actual": o["actual"].map(_pct),
    })
    sample = ", ".join(
        f"{v['clients']:,} {k} ({_pct(v['default_rate'])} default)" for k, v in r["sample"].items()
    )
    e = study.economics
    rob, book = r["robustness"], r["portfolio"]
    top = {k: {n: _pct(v) for n, v in t.items()} for k, t in r["riskiest_tenth"].items()}
    ours, boosted = top["scorecard"], top["challenger"]
    top_gap = {k: f"{v * 100:+.1f}" for k, v in rob["riskiest_tenth_gap"].items()}
    steps = study.ladder
    ladder = pd.DataFrame({
        "Model": steps["label"],
        "AUC": steps["auc"].map("{:.4f}".format),
        "Brier score": steps["brier"].map("{:.4f}".format),
        "Riskiest 2.5% overstated by": (steps["overstated_top"] * 100).map("{:+.1f} points".format),
        "Compared with": [
            "" if k not in STEP_FROM else "this scorecard" if k in IDEAS else "the row above"
            for k in steps["rung"]
        ],
        "AUC change": ["" if np.isnan(v) else f"{v:+.4f}" for v in steps["auc_step"]],
        "Better in": [
            "" if pd.isna(v) else f"{v} of {n}"
            for v, n in zip(steps["folds_better"], steps["folds"], strict=True)
        ],
    })
    u = study.by_status
    status = pd.DataFrame({
        "Latest status": [f"{v} or more" if v == 3 else str(v) for v in u["status"]],
        "Clients": u["clients"].map("{:,}".format),
        "Predicted": u["predicted"].map(_pct), "Actual": u["actual"].map(_pct),
    })
    picked = pd.DataFrame([
        {"Feature": DESCRIPTIONS[f], "Kept in": f"{share:.0%}",
         "In the final scorecard": "yes" if f in study.scorecard.features else "no"}
        for f, share in rob["selected"].items()
    ])
    a, k_ = study.stress_all, study.stress_kept
    stress = pd.DataFrame({
        "Period": k_["period"],
        "Defaults, everyone": a["default_rate"].map(_pct),
        "Profit, everyone": a["profit_rate"].map(_pct),
        "Defaults, kept": k_["default_rate"].map(_pct),
        "Loss, kept": k_["loss_rate"].map(_pct),
        "Profit, kept": k_["profit_rate"].map(_pct),
    })
    return f"""# Results

Written by `scorecard report`; do not edit by hand. Clients: {sample}.
Every figure below is on the test clients unless it says otherwise.

## Accuracy

{_markdown(compare)}

- Scorecard AUC, 95% interval: {_interval(s['test_auc_interval'])}. Gradient boosting:
  {_interval(g['test_auc_interval'])}.
- Gradient boosting gains {g['auc_gain']:.3f} AUC over the scorecard
  (95% interval {_interval(g['auc_gain_interval'])}).
- Ranking by the latest payment delay alone gives an AUC of {r['latest_delay_only_auc']:.3f}.
- Validation AUC of the scorecard was {s['valid']['auc']:.3f}.

A perfectly calibrated model would still show an error of about
{s['calibration_error_by_chance']:.3f} on this many clients, by chance.

In the riskiest tenth of test clients the scorecard predicts {ours['predicted']} defaults and
{ours['observed']} occurred. Gradient boosting overstates its riskiest tenth too,
{boosted['predicted']} against {boosted['observed']}. Much of that is this sample: over the
[rebuilds](#would-other-clients-give-another-scorecard) on other clients the scorecard's gap is
{top_gap['median']} points in the middle, with 90% between {top_gap['p5']} and {top_gap['p95']}.

![ROC curves](figures/roc.png)
![Calibration](figures/calibration.png)
![Score distribution](figures/scores.png)

## The scorecard

Start from {study.scorecard.base_points} points and add the points of each matching row.
A score of 600 means 20 good clients for each defaulter, and from there every 40 points roughly
halve the risk. At the low end the probability levels off at
{_pct(study.scorecard.scaling.ceiling)}, because even clients with the worst records do not all
default.

{_markdown(card)}

Candidate features that were left out:

{_markdown(dropped)}

## Where the accuracy goes

What each step towards a black box is worth, by {study.ladder['folds'].iloc[0]} rounds of
cross-validation on the train and validation clients:

{_markdown(ladder)}

The ceiling matters most for the riskiest clients, whose points otherwise keep adding up. The last
two rows are ideas that did not help.

## Calibration by latest status

{_markdown(status)}

The source defines -1 as "paid duly" and leaves -2 and 0 undefined.

## Would other clients give another scorecard?

The whole build, binning and selection included, was repeated on {rob['refits']} bootstrap samples
of the train and validation clients. Each rebuild was tested on the clients its sample left out.

- AUC: {rob['auc']['median']:.3f} in the middle, {rob['auc']['p5']:.3f} to {rob['auc']['p95']:.3f}
  in 90% of rebuilds.
- For a typical client, 90% of rebuilds put the probability of default within a band
  {rob['median_pd_range'] * 100:.1f} points wide.
- Average gap between predicted and actual default rate:
  {rob['calibration_error']['median'] * 100:.1f} points in the middle. A perfect model would show
  about {rob['calibration_error_by_chance'] * 100:.1f} on as many clients, by chance.
- The level where risk stops rising: {_pct(rob['ceiling']['p5'])} to {_pct(rob['ceiling']['p95'])}
  in 90% of rebuilds.

{_markdown(picked)}

## Does it last?

Default is only known for one month, so it cannot be tested through time. The repayment record can.
The same recipe was built on the training clients to predict who would be 2 or more months behind in
July, from the 3 months before. It was then applied, unchanged, to the validation clients.

{_markdown(over_time)}

The ranking does not age over these two months: a scorecard rebuilt for each month does no better.
The predicted level holds in August but is far too high in September. The likely reason is how
lateness was recorded: in September {code_1['September']} of clients carry the code for "one month
late", against {code_1['August']} the month before, and fewer show as 2 months behind. A change like
that calls for new probabilities, even when the ranking is fine.

## Cutoff

Assumed, not taken from the data: a default loses {e.loss_given_default:.0%} of exposure and a good
client earns {e.margin:.0%}. That breaks even at a {_pct(p['break_even_pd'])} probability of
default, which is a score of {p['cutoff']}. Searching the validation clients for the most
profitable cutoff gives {p['best_cutoff_on_valid']}.

At {p['cutoff']} the policy keeps {_pct(p['approval_rate'])} of clients, of whom
{_pct(p['default_rate_approved'])} default, and declines {_pct(p['defaulters_declined'])} of
defaulters. Profit per 100 of exposure is {p['profit_per_client'] * 100:.2f}, against
{p['profit_approve_all'] * 100:.2f} when everyone is kept.

{_markdown(cut)}

![Profit by cutoff](figures/profit.png)

## Bad years

Defaults come in waves. Here one shared factor, the economy, moves every client's probability, with
the 4% correlation the Basel framework sets for revolving retail credit. Each client counts by what
they owe, so these rates differ from the table above.

{_markdown(stress)}

Losses are shares of what clients owe, over the one-month horizon of the data. Simulating
{len(study.simulated_losses):,} periods client by client gives an average loss of
{_pct(book['simulated_mean_kept'])} and a 1-in-1,000 loss of
{_pct(book['simulated_1_in_1000_kept'])}, against {_pct(book['expected_loss_kept'])} and
{_pct(book['loss_1_in_1000_kept'])} from the formula. The simulation also counts the luck of which
large balances default, which the formula ignores.

![Simulated losses](figures/losses.png)

## Fairness audit

Sex, age, education and marital status are never inputs. The impact ratio divides a group's
share kept by that of the best-treated group, with its 95% interval in brackets; a common rule of
thumb looks closer below 0.80. Groups under 100 test clients are left out.

{_markdown(fair)}

**What makes the difference.** A score is a sum, so the gap between two groups' average scores
splits exactly into the points from each feature. For each attribute, the group kept least often is
compared with the one kept most often:

{_markdown(gaps)}

**What closing the gaps would cost.** The scorecard was rebuilt without one part at a time, and
cross-validated on the train and validation clients:

{_markdown(alternatives)}

The credit limit adds almost nothing and widens the gap, which is why it is left out. It also
passes on the bank's own earlier judgement of the client.

Giving the four attributes to the gradient boosting model changes its AUC by
{r['demographics']['auc_gain']:+.3f} (95% interval
{_interval(r['demographics']['auc_gain_interval'])}).
"""


def write_report(study: Study, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    draw_figures(study, folder / "figures")
    # The folder doubles as a website, and the calculator is its front page.
    (folder / "index.html").write_text(render_calculator(study.scorecard), encoding="utf-8")
    (folder / "results.md").write_text(render(study), encoding="utf-8")
    (folder / "results.json").write_text(
        json.dumps(study.results, indent=2) + "\n", encoding="utf-8"
    )
