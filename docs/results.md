# Results

Written by `scorecard report`; do not edit by hand. Clients: 17,979 train (22.1% default), 5,993 valid (22.1% default), 5,993 test (22.1% default).
Every figure below is on the test clients unless it says otherwise.

## Accuracy

| Measure | Scorecard | Gradient boosting |
| --- | --- | --- |
| AUC | 0.768 | 0.777 |
| Gini | 0.537 | 0.554 |
| KS | 0.411 | 0.416 |
| Brier score (lower is better) | 0.140 | 0.138 |
| Calibration error (lower is better) | 0.022 | 0.016 |
| Defaulters found in the riskiest 10% | 0.296 | 0.299 |

- Scorecard AUC, 95% interval: 0.754 to 0.783. Gradient boosting:
  0.762 to 0.791.
- Gradient boosting gains 0.008 AUC over the scorecard
  (95% interval 0.003 to 0.014).
- Ranking by the latest payment delay alone gives an AUC of 0.687.
- Validation AUC of the scorecard was 0.779.

A perfectly calibrated model would still show an error of about
0.012 on this many clients, by chance.

In the riskiest tenth of test clients the scorecard predicts 70.9% defaults and
65.4% occurred. Gradient boosting overstates its riskiest tenth too,
70.0% against 66.0%. Much of that is this sample: over the
[rebuilds](#would-other-clients-give-another-scorecard) on other clients the scorecard's gap is
+0.8 points in the middle, with 90% between -2.8 and +3.7.

![ROC curves](figures/roc.png)
![Calibration](figures/calibration.png)
![Score distribution](figures/scores.png)

## The scorecard

Start from 109 points and add the points of each matching row.
A score of 600 means 20 good clients for each defaulter, and from there every 40 points roughly
halve the risk. At the low end the probability levels off at
76.2%, because even clients with the worst records do not all
default.

| Feature | Range | Training clients | Default rate | Points |
| --- | --- | --- | --- | --- |
| Months behind in the latest month | 0 to 1 | 16,099 | 16.4% | 168 |
| Months behind in the latest month | 2 or more | 1,880 | 70.7% | 0 |
| Number of months paid late, last 6 months | 0 | 12,007 | 11.6% | 106 |
| Number of months paid late, last 6 months | 1 | 2,639 | 30.1% | 86 |
| Number of months paid late, last 6 months | 2 | 1,093 | 39.7% | 72 |
| Number of months paid late, last 6 months | 3 | 685 | 49.9% | 57 |
| Number of months paid late, last 6 months | 4 to 5 | 763 | 57.5% | 36 |
| Number of months paid late, last 6 months | 6 | 792 | 72.2% | 0 |
| Months with a bill due but nothing paid | 0 | 13,497 | 15.6% | 40 |
| Months with a bill due but nothing paid | 1 | 3,001 | 36.8% | 14 |
| Months with a bill due but nothing paid | 2 or more | 1,481 | 52.3% | 0 |
| Smallest monthly payment (NT$) | 0 | 8,682 | 31.1% | 0 |
| Smallest monthly payment (NT$) | over 0, up to 745 | 2,555 | 16.8% | 3 |
| Smallest monthly payment (NT$) | over 745, up to 1,541 | 2,247 | 15.0% | 9 |
| Smallest monthly payment (NT$) | over 1,541, up to 3,991 | 2,697 | 12.3% | 17 |
| Smallest monthly payment (NT$) | over 3,991, up to 4,810 | 449 | 11.4% | 19 |
| Smallest monthly payment (NT$) | over 4,810 | 1,349 | 9.3% | 26 |
| Average monthly payment (NT$) | 0 | 842 | 37.9% | 0 |
| Average monthly payment (NT$) | over 0, up to 2,050 | 7,250 | 28.3% | 2 |
| Average monthly payment (NT$) | over 2,050, up to 2,404 | 898 | 22.6% | 15 |
| Average monthly payment (NT$) | over 2,404, up to 12,231 | 7,191 | 17.2% | 17 |
| Average monthly payment (NT$) | over 12,231 | 1,798 | 9.5% | 27 |
| Average payment, last 2 months (NT$) | up to 1,000 | 3,717 | 31.5% | 0 |
| Average payment, last 2 months (NT$) | over 1,000, up to 1,750 | 3,026 | 27.1% | 13 |
| Average payment, last 2 months (NT$) | over 1,750, up to 4,500 | 5,894 | 21.7% | 24 |
| Average payment, last 2 months (NT$) | over 4,500, up to 19,830 | 4,443 | 14.4% | 27 |
| Average payment, last 2 months (NT$) | over 19,830 | 899 | 7.7% | 40 |
| Average share of the limit in use | up to 41% | 10,338 | 17.9% | 37 |
| Average share of the limit in use | over 41%, up to 49% | 899 | 21.1% | 30 |
| Average share of the limit in use | over 49%, up to 62% | 1,348 | 24.6% | 19 |
| Average share of the limit in use | over 62%, up to 79% | 2,247 | 26.2% | 5 |
| Average share of the limit in use | over 79%, up to 86% | 899 | 30.5% | 1 |
| Average share of the limit in use | over 86% | 2,248 | 33.1% | 0 |
| Months with a bill, last 6 months | 0 | 569 | 36.9% | 0 |
| Months with a bill, last 6 months | 1 | 491 | 22.0% | 47 |
| Months with a bill, last 6 months | 2 or more | 16,919 | 21.6% | 60 |

Candidate features that were left out:

| Feature | Why |
| --- | --- |
| `credit_limit` | left out by choice: it widens gaps between groups and adds little |
| `worst_late_6m` | correlation 0.94 with times_late_6m |
| `worst_late_prior` | correlation 0.88 with times_late_6m |
| `utilisation_change` | default rate moves against the expected direction |
| `utilisation_now` | correlation 0.83 with utilisation_avg |
| `payment_ratio_avg` | its effect turns around next to the other features |
| `payment_ratio_now` | its effect turns around next to the other features |

## Where the accuracy goes

What each step towards a black box is worth, by 10 rounds of
cross-validation on the train and validation clients:

| Model | AUC | Brier score | Riskiest 2.5% overstated by | Compared with | AUC change | Better in |
| --- | --- | --- | --- | --- | --- | --- |
| Classic scorecard: one weight per feature | 0.7747 | 0.1357 | +5.5 points |  |  |  |
| One weight per range | 0.7779 | 0.1344 | +8.1 points | the row above | +0.0032 | 10 of 10 |
| This scorecard: one weight per range and a ceiling | 0.7790 | 0.1338 | -1.2 points | the row above | +0.0011 | 8 of 10 |
| Gradient boosting on the same features | 0.7817 | 0.1332 | +0.6 points | the row above | +0.0027 | 9 of 10 |
| Gradient boosting on all inputs | 0.7886 | 0.1321 | +0.5 points | the row above | +0.0069 | 9 of 10 |
| Smooth curves instead of ranges, no ceiling | 0.7764 | 0.1348 | +1.9 points | this scorecard | -0.0026 | 1 of 10 |
| Two scorecards, for clients late now and not late | 0.7703 | 0.1348 | -0.5 points | this scorecard | -0.0087 | 0 of 10 |

The ceiling matters most for the riskiest clients, whose points otherwise keep adding up. The last
two rows are ideas that did not help.

## Calibration by latest status

| Latest status | Clients | Predicted | Actual |
| --- | --- | --- | --- |
| -2 | 565 | 13.7% | 13.6% |
| -1 | 1,124 | 13.8% | 17.0% |
| 0 | 2,939 | 13.6% | 13.4% |
| 1 | 759 | 33.3% | 34.4% |
| 2 | 509 | 69.9% | 65.4% |
| 3 or more | 97 | 73.9% | 71.1% |

The source defines -1 as "paid duly" and leaves -2 and 0 undefined.

## Would other clients give another scorecard?

The whole build, binning and selection included, was repeated on 100 bootstrap samples
of the train and validation clients. Each rebuild was tested on the clients its sample left out.

- AUC: 0.779 in the middle, 0.770 to 0.785
  in 90% of rebuilds.
- For a typical client, 90% of rebuilds put the probability of default within a band
  4.2 points wide.
- Average gap between predicted and actual default rate:
  1.2 points in the middle. A perfect model would show
  about 1.0 on as many clients, by chance.
- The level where risk stops rising: 74.0% to 79.0%
  in 90% of rebuilds.

| Feature | Kept in | In the final scorecard |
| --- | --- | --- |
| Months with a bill due but nothing paid | 100% | yes |
| Months with a bill, last 6 months | 100% | yes |
| Months behind in the latest month | 100% | yes |
| Average monthly payment (NT$) | 100% | yes |
| Average payment, last 2 months (NT$) | 100% | yes |
| Smallest monthly payment (NT$) | 100% | yes |
| Number of months paid late, last 6 months | 100% | yes |
| Average share of the limit in use | 100% | yes |
| Share of the limit in use now | 8% | no |
| Average share of each bill that was paid | 1% | no |
| Credit limit (NT$) | 0% | no |
| Share of the last bill that was paid | 0% | no |
| Change in limit use over 6 months | 0% | no |
| Worst delay in the last 6 months | 0% | no |
| Worst delay in the 5 months before the latest | 0% | no |

## Does it last?

Default is only known for one month, so it cannot be tested through time. The repayment record can.
The same recipe was built on the training clients to predict who would be 2 or more months behind in
July, from the 3 months before. It was then applied, unchanged, to the validation clients.

| Month | Clients | AUC of the July scorecard | AUC if rebuilt for the month | AUC of the latest delay alone | Predicted | Actual |
| --- | --- | --- | --- | --- | --- | --- |
| July | 5,993 | 0.853 | 0.853 | 0.802 | 14.4% | 14.4% |
| August | 5,993 | 0.865 | 0.863 | 0.812 | 15.4% | 15.3% |
| September | 5,993 | 0.870 | 0.872 | 0.801 | 16.7% | 10.7% |

The ranking does not age over these two months: a scorecard rebuilt for each month does no better.
The predicted level holds in August but is far too high in September. The likely reason is how
lateness was recorded: in September 12.1% of clients carry the code for "one month
late", against 0.1% the month before, and fewer show as 2 months behind. A change like
that calls for new probabilities, even when the ranking is fine.

## Cutoff

Assumed, not taken from the data: a default loses 75% of exposure and a good
client earns 15%. That breaks even at a 16.7% probability of
default, which is a score of 518. Searching the validation clients for the most
profitable cutoff gives 528.

At 518 the policy keeps 61.7% of clients, of whom
11.4% default, and declines 68.2% of
defaulters. Profit per 100 of exposure is 2.92, against
-4.91 when everyone is kept.

| Cutoff | Kept | Default rate of kept | Defaulters declined | Profit per 100 |
| --- | --- | --- | --- | --- |
| 160 | 100.0% | 22.1% | 0.0% | -4.91 |
| 180 | 99.7% | 22.0% | 0.6% | -4.83 |
| 200 | 99.4% | 21.9% | 1.5% | -4.70 |
| 220 | 98.4% | 21.4% | 4.9% | -4.18 |
| 240 | 97.3% | 20.9% | 8.1% | -3.71 |
| 260 | 96.2% | 20.3% | 11.6% | -3.16 |
| 280 | 94.7% | 19.7% | 15.8% | -2.55 |
| 300 | 93.5% | 19.1% | 19.5% | -2.01 |
| 320 | 92.4% | 18.4% | 23.0% | -1.48 |
| 340 | 91.4% | 18.0% | 25.5% | -1.12 |
| 360 | 90.3% | 17.5% | 28.7% | -0.65 |
| 380 | 89.4% | 17.1% | 31.1% | -0.32 |
| 400 | 88.5% | 16.6% | 33.4% | 0.02 |
| 420 | 87.3% | 16.2% | 36.0% | 0.34 |
| 440 | 85.0% | 15.5% | 40.6% | 0.92 |
| 460 | 80.5% | 14.1% | 48.6% | 1.84 |
| 480 | 75.3% | 13.0% | 55.9% | 2.51 |
| 500 | 70.4% | 12.1% | 61.5% | 2.91 |
| 520 | 60.7% | 11.3% | 69.0% | 2.93 |
| 540 | 43.1% | 8.6% | 83.3% | 3.13 |
| 560 | 24.8% | 6.3% | 92.9% | 2.31 |
| 580 | 8.1% | 3.5% | 98.7% | 0.96 |
| 600 | 2.1% | 3.9% | 99.6% | 0.24 |
| 620 | 0.0% | none kept | 100.0% | 0.00 |

![Profit by cutoff](figures/profit.png)

## Bad years

Defaults come in waves. Here one shared factor, the economy, moves every client's probability, with
the 4% correlation the Basel framework sets for revolving retail credit. Each client counts by what
they owe, so these rates differ from the table above.

| Period | Defaults, everyone | Profit, everyone | Defaults, kept | Loss, kept | Profit, kept |
| --- | --- | --- | --- | --- | --- |
| Average | 20.9% | -3.8% | 9.5% | 7.1% | 6.5% |
| 1 in 10 | 26.7% | -9.0% | 14.0% | 10.5% | 2.4% |
| 1 in 100 | 32.4% | -14.2% | 19.2% | 14.4% | -2.3% |
| 1 in 1,000 | 37.0% | -18.3% | 23.7% | 17.8% | -6.3% |

Losses are shares of what clients owe, over the one-month horizon of the data. Simulating
20,000 periods client by client gives an average loss of
7.1% and a 1-in-1,000 loss of
18.6%, against 7.1% and
17.8% from the formula. The simulation also counts the luck of which
large balances default, which the formula ignores.

![Simulated losses](figures/losses.png)

## Fairness audit

Sex, age, education and marital status are never inputs. The impact ratio divides a group's
share kept by that of the best-treated group, with its 95% interval in brackets; a common rule of
thumb looks closer below 0.80. Groups under 100 test clients are left out.

| Attribute | Group | Clients | Actual default | Predicted | Kept | Impact ratio | Good clients kept | AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sex | female | 3613 | 20.5% | 21.2% | 63.3% | best treated | 71.1% | 0.768 |
| sex | male | 2380 | 24.6% | 22.8% | 59.2% | 0.94 (0.90 to 0.97) | 68.7% | 0.768 |
| age | 30 to 39 | 2256 | 20.4% | 20.8% | 64.4% | 1.00 (0.95 to 1.05) | 72.9% | 0.779 |
| age | 40 to 49 | 1275 | 24.1% | 21.0% | 64.5% | best treated | 74.3% | 0.782 |
| age | 50 and over | 525 | 24.0% | 23.2% | 58.3% | 0.90 (0.83 to 0.98) | 65.4% | 0.730 |
| age | under 30 | 1937 | 22.3% | 23.4% | 57.6% | 0.89 (0.84 to 0.95) | 65.6% | 0.758 |
| education | graduate school | 2149 | 19.4% | 19.3% | 66.4% | best treated | 74.1% | 0.778 |
| education | high school | 1005 | 25.5% | 24.9% | 56.4% | 0.85 (0.80 to 0.91) | 65.0% | 0.758 |
| education | university | 2749 | 23.5% | 23.0% | 59.7% | 0.90 (0.86 to 0.94) | 68.8% | 0.763 |
| marriage | married | 2678 | 24.1% | 22.1% | 61.7% | 1.00 (0.96 to 1.04) | 71.0% | 0.780 |
| marriage | single | 3237 | 20.5% | 21.7% | 61.7% | best treated | 69.5% | 0.760 |

**What makes the difference.** A score is a sum, so the gap between two groups' average scores
splits exactly into the points from each feature. For each attribute, the group kept least often is
compared with the one kept most often:

| Feature | male vs female | under 30 vs 40 to 49 | high school vs graduate school | married vs single |
| --- | --- | --- | --- | --- |
| Months behind in the latest month | -0.7 | -2.7 | -10.0 | -1.7 |
| Number of months paid late, last 6 months | -1.8 | -2.7 | -4.5 | -0.9 |
| Months with a bill due but nothing paid | -0.7 | -1.8 | -2.1 | +0.4 |
| Smallest monthly payment (NT$) | -0.6 | -1.1 | -1.1 | +0.1 |
| Average monthly payment (NT$) | -1.0 | -1.5 | -2.3 | +0.3 |
| Average payment, last 2 months (NT$) | -0.9 | -0.9 | -1.0 | -0.1 |
| Average share of the limit in use | -1.4 | -2.3 | -7.1 | +1.1 |
| Months with a bill, last 6 months | -0.2 | +0.6 | +1.5 | -0.1 |
| **All** | -7.4 | -12.4 | -26.6 | -1.0 |

**What closing the gaps would cost.** The scorecard was rebuilt without one part at a time, and
cross-validated on the train and validation clients:

| Scorecard | AUC | Profit per 100 | Lowest impact ratio |
| --- | --- | --- | --- |
| as built | 0.7786 | 3.33 | 0.85, high school |
| with the credit limit | 0.7787 | 3.35 | 0.83, high school |
| without late record | 0.7260 | 2.36 | 0.73, high school |
| without missed and part payments | 0.7774 | 3.21 | 0.84, high school |
| without payment amounts | 0.7616 | 3.27 | 0.88, high school |
| without limit use | 0.7722 | 3.27 | 0.88, high school |
| without months with a bill | 0.7779 | 3.29 | 0.85, high school |

The credit limit adds almost nothing and widens the gap, which is why it is left out. It also
passes on the bank's own earlier judgement of the client.

Giving the four attributes to the gradient boosting model changes its AUC by
+0.000 (95% interval
-0.003 to 0.003).
