# Method

How the scorecard is built, and why each choice was made. Numbers quoted here come from
[results.md](results.md), which `scorecard report` regenerates.

## 1. Features

Six months of statements, payments and repayment status become 15 candidate features, all
computed from one client's own history. The payment made in a month is set against the statement of
the month before, because that is the bill it settles.

**Clients without bills.** About 3% of clients had no bill in any of the six months. They have never
paid late, so a model that only counts late payments calls them safe. In fact 37% of them defaulted,
against 22% of everyone. The number of months with a bill tells them apart.

**The credit limit is left out on purpose.** Including it changes the cross-validated AUC by 0.0001
and pulls the least favoured group's impact ratio down from 0.85 to 0.83. A limit is also the bank's
own earlier judgement, so using it would partly score a client on what someone already thought.

## 2. Ranges

Each feature is cut into ranges on the training clients. The weight of evidence of range $i$ is

$$\text{WOE}_i = \ln \frac{\text{share of good clients in } i}{\text{share of defaulters in } i}$$

Cutting starts from up to 40 quantiles. Neighbours are merged until the default rate moves in one
direction only, every range holds at least 2% of clients, and at most six ranges remain.

## 3. Selection

The information value sums $(\text{good share} - \text{bad share}) \times \text{WOE}$ over the
ranges. Going from the most to the least informative feature, one is dropped when

- its information value is below 0.01,
- its default rate moves against the direction a credit officer would expect,
- its WOE has a correlation above 0.8 with a feature already kept, or
- its weight has the wrong sign next to the others in a logistic regression.

**What the stability study changed.** The first version used a correlation limit of 0.75. The two
strongest late payment features correlate at about 0.76, so tiny changes in the sample decided which
of them survived: over rebuilds each was kept only about half of the time. A later version dropped
features with a small weight, and one sat right on that line. With the rules above, all eight
features were kept in every one of 100 rebuilds.

## 4. Points

A classic scorecard gives each feature one weight and multiplies it by the WOE. That stretches all
ranges of a feature alike. On this data it rated clients who were one month late much too harshly:
in cross-validation it predicted about 7 points more defaults than occurred.

This scorecard gives every range its own weight, and lets risk level off. For client $x$,

$$p = \frac{c}{1 + e^{-z}}, \qquad z = a + \sum_{f} \sum_{j \le r_f(x)} s_{f,j}, \qquad s_{f,j} \ge 0$$

where $r_f(x)$ counts how many steps the client's range lies from the safest one. No step may be
negative, so a worse record can never raise the score.

**Why a ceiling.** With $c = 1$ this is a logistic regression, where every bad sign multiplies the odds
again and risk climbs towards 100%. Real clients do not behave like that: even the worst records
default about three times in four. In cross-validation the version without a ceiling overstated the
riskiest 2.5% of clients by 8 points. With one the gap is about 1 point, and the other predictions
improve too. The fitted ceiling is 76%, and between 74% and 79% in 90% of rebuilds.

The price is that the fit, solved by L-BFGS-B, is no longer a convex problem with one guaranteed
answer. A test starts it from three different places and checks that the answers agree.

The result is scaled so that 600 points means 20 good clients for each defaulter, and each further
40 points roughly halves the risk:

$$\text{score} = 600 + \frac{40}{\ln 2} \left( \ln\left(\frac{c}{p} - 1\right) - \ln(21c - 1) \right)$$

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

Clients go on spending what they spent before, worked out from how their balance moved and what they
paid. `--spending` sets another amount. With `--spending 0`, a client who pays everything off ends up
with no bills at all, which this data treats as a sign of risk (see section 1).

## 8. Does it last?

Whether a client defaulted is known for one month only, so the usual test on a later period is
impossible. The repayment record offers a stand-in. The same recipe is built on the training clients to
predict who will be two or more months behind in July, then applied unchanged to other clients in
July, August and September. Each month is predicted from the three months before it.

The [results](results.md#does-it-last) show two different things. The ranking holds: a scorecard
rebuilt for each month does no better. The probabilities hold in August and then fail in September,
when the source starts using a status code it had hardly used before. Ranking and probabilities have
to be watched separately, which is why `scorecard monitor` compares predicted with actual defaults
when a file has a `default` column.

## 9. Fairness

Three steps, each in the [results](results.md#fairness-audit):

1. **Measure.** Each group's share kept, divided by that of the best-treated group, with an interval
   from redrawing the clients of each group.
2. **Explain.** A score is a sum, so the gap between two groups' average scores splits exactly into the
   points from each feature.
3. **Look for something fairer.** The scorecard is rebuilt without one part at a time, which shows what
   each part does to accuracy, profit and the largest gap.

## 10. Moving to another book

22% of these clients defaulted, far more than in a normal portfolio. `scorecard recalibrate` shifts
every score by the same number of points until the average probability matches a rate you give. The
ranking stays the same.

## 11. Tried and left out

All of these were compared by cross-validation on the train and validation clients.

- **Smooth curves instead of ranges, and a separate scorecard for clients who are late now.** Both did
  worse. They are in the [results](results.md#where-the-accuracy-goes).
- **Letting other signs count less once a client is two months behind.** It cured most of the
  overstatement as well, but needs a second table of points. The ceiling did better with one.
- **More features.** About twenty others were tried, such as growth of the balance and going over the
  limit. None gave a consistent gain once the eight were in.
