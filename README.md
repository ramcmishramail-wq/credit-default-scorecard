# Credit default scorecard

[![CI](https://github.com/ramcmishramail-wq/credit-default-scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/ramcmishramail-wq/credit-default-scorecard/actions/workflows/ci.yml)

Predicts which credit card clients will default next month, and says why in plain words. It is
built on 30,000 real clients and uses eight features, whose points add up to a score you can check
by hand.

**[Try it in your browser](https://ramcmishramail-wq.github.io/credit-default-scorecard/)**: describe
a client and see the score, the risk and the reasons.

| On 5,993 clients held back for testing | Scorecard | Gradient boosting |
| --- | --- | --- |
| AUC (0.5 = guessing, 1 = perfect) | 0.768 | 0.777 |
| Average gap between predicted and actual default rate | 2.2 points | 1.6 points |
| Can be explained line by line | yes | no |

A tuned gradient boosting model ranks clients slightly better. The scorecard gives up 0.008 of AUC
(95% interval 0.003 to 0.014) to stay fully readable, and the [results](docs/results.md) trace where
that difference comes from.

![Predicted against actual default rate](docs/figures/calibration.png)

## Try it

```bash
git clone https://github.com/ramcmishramail-wq/credit-default-scorecard
cd credit-default-scorecard
pip install -e ".[dev]"
scorecard score examples/accounts.csv
```

One line of the output, laid out for reading:

```text
id 1, score 294, pd 0.7088, review
  Months behind in the latest month: 2 (-150)
  Number of months paid late, last 6 months: 2 (-20)
  Average payment, last 2 months (NT$): 344 (-19)
```

The numbers in brackets are points lost against the average client.

The [web calculator](https://ramcmishramail-wq.github.io/credit-default-scorecard/) needs no
installation and scores exactly like the Python code. It is one file, [docs/index.html](docs/index.html),
which also works offline.

![The calculator: answers about a client on the left, the score and its reasons on the right](docs/calculator.png)

| Command | What it does |
| --- | --- |
| `scorecard score FILE` | Scores a CSV of accounts, with a decision and reasons |
| `scorecard whatif FILE` | Shows how scores respond if clients pay in full, pay a little or miss |
| `scorecard recalibrate FILE --default-rate R --out NEW` | Adapts the scores to a book with another default rate |
| `scorecard monitor FILE` | Checks whether 500 or more new accounts still look like the training clients, and whether predictions came true if the file says who defaulted |
| `scorecard report` | Refits everything and rewrites the results, in about a minute |

## What is inside

| Question | Answered in |
| --- | --- |
| How risky is this client, and why? | `binning.py` and `model.py`: ranges that only move one way, turned into whole-number points. The reasons add up exactly, because the score is a plain sum. |
| Would other clients have given another scorecard? | `robustness.py`: rebuilds everything on 100 bootstrap samples. |
| What does a simple model cost? | `ladder.py`: climbs from a classic scorecard to gradient boosting one step at a time. |
| Does it still work months later? | `timecheck.py`: applies one month's scorecard to other clients in later months. |
| Who should be kept? | `policy.py`: a cutoff that follows from what a default costs and a good client earns. |
| What happens in a bad year? | `portfolio.py`: Basel's one-factor model, checked against a client-by-client simulation. |
| What would raise this score? | `whatif.py`: rolls a client's history forward month by month. |
| Are groups treated differently, and why? | `fairness.py`: compares sex, age, education and marital status, none of which the model sees, and prices fairer versions. |

Four findings worth reading about:

- **The first version was fragile.** Rebuilt on other samples, it kept each of its two strongest
  features only about half of the time. Now all eight features survive every one of 100 rebuilds.
- **The textbook recipe was too harsh on clients one month late.** It overstated their default rate
  by about 7 points. Giving each range its own weight removed the error.
- **Adding up points overstates the worst cases.** Even the worst records default only about three
  times in four. A ceiling on the risk cut the overstatement for the riskiest 2.5% from 8 points to
  about 1.
- **Fairer for free.** Leaving out the credit limit narrowed the gaps between groups and cost almost
  no accuracy.

The model is a small [JSON file](models/scorecard.json), not a pickle, so loading one cannot run
code. Read the [method](docs/method.md) for the maths, the [full results](docs/results.md) for every
number, and the [model card](docs/model_card.md) for where it should not be trusted.

## Limits

The clients are from one bank in Taiwan in 2005, and defaults are known for one month only, so
accuracy in a later period is not proven. The model needs six months of account history and cannot judge
new applicants. It is a learning project, not a tool for real lending decisions.

## Tests

```bash
ruff check .
pytest
```

The tests check the metrics against scikit-learn and SciPy, the stress formula against simulation,
and the web page against the Python code. They also refit the scorecard and compare it with the
committed model, the results and the numbers quoted on this page.

## Licence

Code: [MIT](LICENSE). Data: Yeh, I. (2009), *Default of Credit Card Clients*, UCI Machine Learning
Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data/README.md](data/README.md).
