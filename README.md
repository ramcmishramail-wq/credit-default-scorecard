# Credit default scorecard

[![CI](https://github.com/ramcmishramail-wq/credit-default-scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/ramcmishramail-wq/credit-default-scorecard/actions/workflows/ci.yml)

Predicts which credit card clients will default next month, and says why in plain words. It is
built on 30,000 real clients and uses six features, whose points add up to a score you can check
by hand.

| On 5,993 clients held back for testing | Scorecard | Gradient boosting |
| --- | --- | --- |
| AUC (0.5 = guessing, 1 = perfect) | 0.759 | 0.776 |
| Average gap between predicted and actual default rate | 1.4 points | 1.6 points |
| Can be explained line by line | yes | no |

A tuned gradient boosting model ranks clients slightly better. The scorecard gives up 0.017 of AUC
(95% interval 0.011 to 0.023) to stay fully readable.

![Predicted against actual default rate](docs/figures/calibration.png)

## Try it

```bash
git clone https://github.com/ramcmishramail-wq/credit-default-scorecard
cd credit-default-scorecard
pip install -e ".[dev]"
scorecard score examples/accounts.csv
```

One line of the output:

```text
id 1, score 382, pd 0.6861, review
  Months behind in the latest month = 2 (-90)
  Worst delay in the last 6 months = 2 (-18)
  Average monthly payment = 114.8 (-14)
```

The numbers in brackets are points lost against the average client.

| Command | What it does |
| --- | --- |
| `scorecard score FILE` | Scores a CSV of accounts, with a decision and reasons |
| `scorecard report` | Refits everything and rewrites `docs/results.md`, in about 30 seconds |
| `scorecard monitor FILE` | Checks whether 500 or more new accounts still look like the training clients |

## What is inside

- **Binning from scratch** (`binning.py`): weight of evidence bins that only move one way, so a
  worse payment record can never earn a better score.
- **Points** (`model.py`): logistic regression turned into whole numbers. The model is a small
  [JSON file](models/scorecard.json), not a pickle, so loading one cannot run code.
- **Reasons** (`model.py`): exact, because the score is a plain sum.
- **Metrics** (`metrics.py`): AUC, KS, calibration, bootstrap intervals and stability, checked in
  the tests against scikit-learn and SciPy where they offer the same measure.
- **Cutoff** (`policy.py`): follows from what a default costs and a good client earns.
- **Fairness audit** (`fairness.py`): the model never sees sex, age, education or marital status.
  The audit uses them to compare outcomes between groups.

Read the [full results](docs/results.md), including the complete scorecard, and the
[model card](docs/model_card.md) for how it was built and where it should not be trusted.

## Limits

The clients are from one bank in Taiwan in 2005, and all share one date, so there is no test on a
later period. The model needs six months of account history and cannot judge new applicants. It is a
learning project, not a tool for real lending decisions.

## Tests

```bash
ruff check .
pytest
```

The tests also refit the scorecard and compare it with the committed model and results.

## Licence

Code: [MIT](LICENSE). Data: Yeh, I. (2009), *Default of Credit Card Clients*, UCI Machine Learning
Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data/README.md](data/README.md).
