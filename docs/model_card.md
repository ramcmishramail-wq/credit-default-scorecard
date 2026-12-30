# Model card

**What it does.** Estimates the chance that an existing credit card client defaults next month,
from six months of limits, statements and payments. The output is a whole-number score, a
probability and the main reasons.

**What it is for.** Learning and demonstration. It should not decide anything about a real person.

**What it is not.** It is not an application score: it needs six months of history with the
lender, so it cannot judge a new applicant.

## How it was built

1. 35 repeated clients are dropped, then clients are split 60/20/20 into train, validation and
   test, with equal default rates.
2. Thirteen candidate features are computed from account history.
3. Each feature is cut into at most six bins on the training clients. Bins are merged until the
   default rate moves one way only and each holds at least 3% of clients.
4. A feature is dropped if it is weak, moves against its expected direction, repeats a stronger
   feature, or adds almost nothing next to the others.
5. A logistic regression on the bins' weights of evidence is converted to whole-number points.

The probability is read off the rounded score, so the points table is the entire model. It can be
checked with pencil and paper.

Validation clients guided design choices. An earlier draft with two more features was also compared
on validation only. The test figures were not used to choose between versions.

## Known limits

- **Old and local.** One bank, one country, 2005, during a card debt crisis. The default rate of
  22% is far above a normal portfolio.
- **No test through time.** All clients share one snapshot date, so the split is random. Accuracy
  in a later month would probably be lower.
- **Undocumented codes.** Repayment status -2 and 0 are not defined by the source.
- **Assumed economics.** The cutoff depends on a 75% loss and a 15% margin that are not in the data.
  Change them with `--lgd` and `--margin`.
- **A left-out signal.** Clients whose balance *fell* default more often here. The likely reasons
  cannot be checked, and "you used less of your limit" is not an explanation anyone could defend,
  so the feature is excluded.

## Fairness

Sex, age, education and marital status are never inputs, but leaving them out does not make a model
fair: account history can still differ between groups. The [results](results.md#fairness-audit)
compare groups. The largest gaps are by education and age, and no group in the audit falls below an
impact ratio of 0.80. That rule of thumb is a prompt to look closer, not a legal test.
