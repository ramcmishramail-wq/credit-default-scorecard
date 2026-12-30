# Model card

**What it does.** Estimates the chance that an existing credit card client defaults next month,
from six months of statements, payments and repayment status. The output is a whole-number score, a
probability and the main reasons.

**What it is for.** Learning and demonstration. It should not decide anything about a real person.

**What it is not.** It is not an application score: it needs six months of history with the
lender, so it cannot judge a new applicant.

## How it was built

Clients are split 60/20/20 into train, validation and test after dropping 35 repeats. The scorecard
is fitted on the training clients only: ranges, then selection, then points. [method.md](method.md)
explains each step.

**How the test clients were used.** This is the fourth version of the scorecard, and each version was
measured on the same test clients, with an AUC of 0.759, 0.758, 0.762 and 0.768. The changes between
versions were chosen on train and validation clients, but the test clients are no longer entirely
untouched. The cross-validated figures in the [results](results.md#where-the-accuracy-goes) do not
depend on them.

## Known limits

- **Old and local.** One bank, one country, 2005, during a card debt crisis. The default rate of
  22% is far above a normal portfolio.
- **One month of outcomes.** Defaults are only known for October 2005, so the split is random and
  nothing here proves accuracy in a later period. A [stand-in check](results.md#does-it-last) on
  the repayment record suggests that the ranking lasts longer than the probabilities.
- **Still a little harsh at the top of the test sample.** In the riskiest tenth of test clients it
  predicted 71% defaults and 65% occurred. Gradient boosting overstates its riskiest tenth as well, and
  in rebuilds on other clients the scorecard's gap is about 1 point, so much of this is the sample.
  Overall the calibration error is 0.022 on the test clients, where chance alone gives 0.012. In the
  rebuilds it is 0.012, where chance gives 0.010.
- **Too kind to clients who pay in full.** Those with the latest status "paid duly" defaulted more
  often than predicted, 17.0% against 13.8%. The scorecard only sees that they are not late. Fixing it
  would mean telling clients that paying in full counts against them.
- **Uneven status codes.** Codes -2 and 0 are not defined by the source, and the code for "one month
  late" is hardly used before September. The count of late months therefore mostly counts delays of
  two months or more.
- **Assumed economics.** The cutoff depends on a 75% loss and a 15% margin that are not in the data.
  Change them with `--lgd` and `--margin`.
- **A left-out signal.** Clients whose balance *fell* default more often here. The likely reasons
  cannot be checked, and "you used less of your limit" is not an explanation anyone could defend,
  so the feature is excluded.

## Fairness

Sex, age, education and marital status are never inputs, but leaving them out does not make a model
fair: account history can still differ between groups. The [results](results.md#fairness-audit)
compare groups, split each gap into the points behind it, and show what closing it would cost.

- The lowest impact ratio is 0.85 (95% interval 0.80 to 0.91), for clients whose education ended at
  high school. A common warning level is 0.80. It is a prompt to look closer, not a legal test.
- That gap comes mainly from late payments and from how much of the limit is in use.
- The credit limit was removed because it widened the gaps by education, age and sex and added almost
  no accuracy.
- Removing limit use as well would lift the lowest ratio to about 0.88 and cost 0.006 of AUC. Whether
  that is worth it is a decision for people, so it is shown here and not made.
