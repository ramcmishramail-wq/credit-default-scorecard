# Model card

**What it does.** Estimates the chance that an existing credit card client defaults next month,
from six months of limits, statements and payments. The output is a whole-number score, a
probability and the main reasons.

**What it is for.** Learning and demonstration. It should not decide anything about a real person.

**What it is not.** It is not an application score: it needs six months of history with the
lender, so it cannot judge a new applicant.

## How it was built

Clients are split 60/20/20 into train, validation and test after dropping 35 repeats. The scorecard
is fitted on the training clients only: ranges, then selection, then points. [method.md](method.md)
explains each step.

**How the test clients were used.** This is the third version of the scorecard, and each version was
measured on the same test clients, with an AUC of 0.759, 0.758 and 0.762. The changes between
versions were chosen on train and validation clients, but the test clients are no longer entirely
untouched. The cross-validated figures in the [results](results.md#where-the-accuracy-goes) do not
depend on them.

## Known limits

- **Old and local.** One bank, one country, 2005, during a card debt crisis. The default rate of
  22% is far above a normal portfolio.
- **No test through time.** All clients share one snapshot date, so the split is random. Accuracy
  in a later month would probably be lower.
- **Too harsh at the very top.** In the riskiest tenth of test clients it predicted 72% defaults
  and 66% occurred. Overall calibration error is 0.023, about twice what chance alone would give.
  Points simply add up, so several bad signs together can overstate the risk.
- **Too kind to clients who pay in full.** Those with the latest status "paid duly" defaulted more
  often than predicted, 17.0% against 13.7%. The scorecard only sees that they are not late.
- **Undocumented codes.** Repayment status -2 and 0 are not defined by the source.
- **Assumed economics.** The cutoff depends on a 75% loss and a 15% margin that are not in the data.
  Change them with `--lgd` and `--margin`.
- **A left-out signal.** Clients whose balance *fell* default more often here. The likely reasons
  cannot be checked, and "you used less of your limit" is not an explanation anyone could defend,
  so the feature is excluded.

## Fairness

Sex, age, education and marital status are never inputs, but leaving them out does not make a model
fair: account history can still differ between groups. The [results](results.md#fairness-audit)
compare groups. The largest gaps are by education and age. The lowest impact ratio is 0.83, for
clients whose education ended at high school, against a common warning level of 0.80. That rule of thumb is a prompt to look closer, not a legal test.
