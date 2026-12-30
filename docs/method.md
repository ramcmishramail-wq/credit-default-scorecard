# Method

How the scorecard is built, and why each choice was made. Numbers quoted here come from
[results.md](results.md), which `scorecard report` regenerates.

## 1. Features

Six months of statements, payments and repayment status become 13 candidate features, all
computed from one client's own history. The payment made in a month is set against the statement of
the month before, because that is the bill it settles.

## 2. Ranges

Each feature is cut into ranges on the training clients. The weight of evidence of range $i$ is

$$\text{WOE}_i = \ln \frac{\text{share of good clients in } i}{\text{share of defaulters in } i}$$

Cutting starts from up to 40 quantiles. Neighbours are merged until the default rate moves in one
direction only, every range holds at least 3% of clients, and at most six ranges remain.

## 3. Selection

The information value sums $(\text{good share} - \text{bad share}) \times \text{WOE}$ over the
ranges. Going from the most to the least informative feature, one is dropped when

- its information value is below 0.02,
- its default rate moves against the direction a credit officer would expect,
- its WOE has a correlation above 0.8 with a feature already kept, or
- it has almost no weight, or the wrong sign, next to the others in a logistic regression.

**What the stability study changed.** The first version used a correlation limit of 0.75. The two
strongest late payment features correlate at about 0.76, so tiny changes in the sample decided which
of them survived: over rebuilds each was kept only about half of the time. At 0.8 both are kept
every time, and accuracy on left-out clients rose from about 0.767 to 0.772.

## 4. Points

A classic scorecard gives each feature one weight and multiplies it by the WOE. That stretches all
ranges of a feature alike. On this data it rated clients who were one month late much too harshly:
in cross-validation it predicted about 7 points more defaults than occurred.

This scorecard gives every range its own weight. For client $x$,

$$\ln \frac{p}{1 - p} = a + \sum_{f} \sum_{j \le r_f(x)} s_{f,j}, \qquad s_{f,j} \ge 0$$

where $r_f(x)$ counts how many steps the client's range lies from the safest one. No step may be
negative, so a worse record can never raise the score. The fit is a convex problem with one best
answer, solved by L-BFGS-B. In cross-validation it beat the classic form in all 10 rounds.

The log odds are then scaled so that 600 points means 20 good clients for each defaulter and 40
points doubles that:

$$\text{score} = 600 + \frac{40}{\ln 2} \left( \ln \frac{1 - p}{p} - \ln 20 \right)$$

Points are rounded to whole numbers, and the probability is read back from the rounded score. The
table and the probability therefore always agree.

## 5. Cutoff

If a default loses a share $L$ of the exposure and a good client earns $m$, keeping a client pays
when $(1 - p)\,m > p\,L$, so the break-even probability is $m / (m + L)$. This needs a
calibrated probability, not only a good ranking.

## 6. Bad years

Clients do not default independently: a recession hits all of them. In the one-factor Vasicek model,
which the Basel capital rules use, the probability in a period at severity $q$ is

$$p(q) = \Phi\left( \frac{\Phi^{-1}(p) + \sqrt{R}\,\Phi^{-1}(q)}{\sqrt{1 - R}} \right)$$

$R = 0.04$ is the correlation that
[chapter CRE31 of the Basel framework](https://www.bis.org/committees/bcbs/basel-framework/81352/chapter.pdf) sets
for qualifying revolving retail exposures. The formula assumes a book of countless tiny loans. The
simulation drops that assumption and draws each client's default, which adds the risk of a few large
balances.

This is a stress test, not a capital calculation. Basel uses a one-year probability, averaged
through good and bad years, and this data only supports a one-month one.

## 7. What if

`scorecard whatif` does not nudge single features, because they are linked: a missed payment moves
nearly all of them at once. It adds a new month of history, drops the oldest, recomputes every feature
and scores the result.

One quirk shows up there. A client who pays everything off and stops spending ends with small
payments, simply because little is owed, and the scorecard reads small payments as a sign of risk.
Use `--spending` for a client who keeps using the card.

## 8. Moving to another book

22% of these clients defaulted, far more than in a normal portfolio. `scorecard recalibrate` shifts
every score by the same number of points until the average probability matches a rate you give. The
ranking stays the same.
