# Results

Written by `scorecard report`; do not edit by hand. Clients: 17,979 train (22.1% default), 5,993 valid (22.1% default), 5,993 test (22.1% default).
Every figure below is on the test clients unless it says otherwise.

## Accuracy

| Measure | Scorecard | Gradient boosting |
| --- | --- | --- |
| AUC | 0.762 | 0.776 |
| Gini | 0.525 | 0.551 |
| KS | 0.402 | 0.414 |
| Brier score (lower is better) | 0.141 | 0.138 |
| Calibration error (lower is better) | 0.023 | 0.016 |
| Defaulters found in the riskiest 10% | 0.296 | 0.296 |

- Scorecard AUC, 95% interval: 0.748 to 0.777. Gradient boosting:
  0.761 to 0.790.
- Gradient boosting gains 0.013 AUC over the scorecard
  (95% interval 0.008 to 0.019).
- Ranking by the latest payment delay alone gives an AUC of 0.687.
- Validation AUC of the scorecard was 0.774.

A perfectly calibrated model would still show an error of about
0.012 on this many clients, by chance.

![ROC curves](figures/roc.png)
![Calibration](figures/calibration.png)
![Score distribution](figures/scores.png)

## The scorecard

Start from 281 points and add the points of each matching row.
A score of 600 means 20 good clients for each defaulter, and 40 more points doubles that.

| Feature | Range | Training clients | Default rate | Points |
| --- | --- | --- | --- | --- |
| Months behind in the latest month | 0 | 13,956 | 13.7% | 93 |
| Months behind in the latest month | 1 | 2,143 | 34.1% | 84 |
| Months behind in the latest month | 2 or more | 1,880 | 70.7% | 0 |
| Number of months paid late, last 6 months | 0 | 12,007 | 11.6% | 78 |
| Number of months paid late, last 6 months | 1 | 2,639 | 30.1% | 47 |
| Number of months paid late, last 6 months | 2 | 1,093 | 39.7% | 38 |
| Number of months paid late, last 6 months | 3 | 685 | 49.9% | 28 |
| Number of months paid late, last 6 months | 4 to 5 | 763 | 57.5% | 20 |
| Number of months paid late, last 6 months | 6 | 792 | 72.2% | 0 |
| Months with a bill due but nothing paid | 0 | 13,497 | 15.6% | 17 |
| Months with a bill due but nothing paid | 1 | 3,001 | 36.8% | 6 |
| Months with a bill due but nothing paid | 2 or more | 1,481 | 52.3% | 0 |
| Smallest monthly payment (NT$) | 0 | 8,682 | 31.1% | 0 |
| Smallest monthly payment (NT$) | over 0, up to 745 | 2,555 | 16.8% | 7 |
| Smallest monthly payment (NT$) | over 745, up to 1,541 | 2,247 | 15.0% | 11 |
| Smallest monthly payment (NT$) | over 1,541, up to 4,810 | 3,146 | 12.1% | 18 |
| Smallest monthly payment (NT$) | over 4,810 | 1,349 | 9.3% | 25 |
| Average monthly payment (NT$) | 0 | 842 | 37.9% | 0 |
| Average monthly payment (NT$) | over 0, up to 2,050 | 7,250 | 28.3% | 39 |
| Average monthly payment (NT$) | over 2,050, up to 2,404 | 898 | 22.6% | 53 |
| Average monthly payment (NT$) | over 2,404, up to 6,844 | 5,393 | 18.1% | 59 |
| Average monthly payment (NT$) | over 6,844, up to 12,231 | 1,798 | 14.5% | 61 |
| Average monthly payment (NT$) | over 12,231 | 1,798 | 9.5% | 76 |
| Average share of the limit in use | up to 41% | 10,338 | 17.9% | 24 |
| Average share of the limit in use | over 41%, up to 49% | 899 | 21.1% | 19 |
| Average share of the limit in use | over 49%, up to 62% | 1,348 | 24.6% | 9 |
| Average share of the limit in use | over 62%, up to 79% | 2,247 | 26.2% | 2 |
| Average share of the limit in use | over 79% | 3,147 | 32.4% | 0 |

Candidate features that were left out:

| Feature | Why |
| --- | --- |
| `worst_late_6m` | correlation 0.94 with times_late_6m |
| `worst_late_prior` | correlation 0.88 with times_late_6m |
| `utilisation_change` | default rate moves against the expected direction |
| `utilisation_now` | correlation 0.83 with utilisation_avg |
| `payment_ratio_avg` | weight -0.178 is below 0.1 next to the others |
| `payment_ratio_now` | weight -0.088 is below 0.1 next to the others |
| `credit_limit` | weight 0.083 is below 0.1 next to the others |

## Where the accuracy goes

What each step towards a black box is worth, by 10 rounds of
cross-validation on the train and validation clients:

| Model | AUC | Compared with | Change | Better in |
| --- | --- | --- | --- | --- |
| Classic scorecard, one weight per feature | 0.7729 |  |  |  |
| This scorecard, one weight per range | 0.7758 | Classic scorecard, one weight per feature | +0.0029 | 10 of 10 |
| Same features, smooth curves instead of ranges | 0.7766 | This scorecard, one weight per range | +0.0007 | 6 of 10 |
| Same features, which may also interact | 0.7817 | Same features, smooth curves instead of ranges | +0.0052 | 10 of 10 |
| All inputs: gradient boosting | 0.7885 | Same features, which may also interact | +0.0067 | 10 of 10 |
| Two scorecards, for clients late now and not late | 0.7719 | This scorecard, one weight per range | -0.0040 | 0 of 10 |

The last row is an idea that did not help: ranking clients who are late now with a scorecard of
their own.

## Calibration by latest status

| Latest status | Clients | Predicted | Actual |
| --- | --- | --- | --- |
| -2 | 565 | 12.8% | 13.6% |
| -1 | 1,124 | 13.7% | 17.0% |
| 0 | 2,939 | 14.1% | 13.4% |
| 1 | 759 | 33.6% | 34.4% |
| 2 | 509 | 68.9% | 65.4% |
| 3 or more | 97 | 79.7% | 71.1% |

The source defines -1 as "paid duly" and leaves -2 and 0 undefined.

## Would other clients give another scorecard?

The whole build, binning and selection included, was repeated on 100 bootstrap samples
of the train and validation clients. Each rebuild was tested on the clients its sample left out.

- AUC: 0.776 in the middle, 0.767 to 0.784
  in 90% of rebuilds.
- For a typical client, 90% of rebuilds put the probability of default within a band
  3.6 points wide.

| Feature | Kept in | In the final scorecard |
| --- | --- | --- |
| Months behind in the latest month | 100% | yes |
| Average monthly payment (NT$) | 100% | yes |
| Smallest monthly payment (NT$) | 100% | yes |
| Number of months paid late, last 6 months | 100% | yes |
| Average share of the limit in use | 100% | yes |
| Months with a bill due but nothing paid | 98% | yes |
| Credit limit (NT$) | 28% | no |
| Average share of each bill that was paid | 0% | no |
| Share of the last bill that was paid | 0% | no |
| Change in limit use over 6 months | 0% | no |
| Share of the limit in use now | 0% | no |
| Worst delay in the last 6 months | 0% | no |
| Worst delay in the 5 months before the latest | 0% | no |

## Cutoff

Assumed, not taken from the data: a default loses 75% of exposure and a good
client earns 15%. That breaks even at a 16.7% probability of
default, which is a score of 520. Searching the validation clients for the most
profitable cutoff gives 516.

At 520 the policy keeps 61.5% of clients, of whom
11.2% default, and declines 68.9% of
defaulters. Profit per 100 of exposure is 3.03, against
-4.91 when everyone is kept.

| Cutoff | Kept | Default rate of kept | Defaulters declined | Profit per 100 |
| --- | --- | --- | --- | --- |
| 280 | 100.0% | 22.1% | 0.0% | -4.91 |
| 300 | 100.0% | 22.1% | 0.1% | -4.90 |
| 320 | 99.5% | 21.8% | 1.9% | -4.62 |
| 340 | 98.7% | 21.5% | 4.1% | -4.29 |
| 360 | 96.8% | 20.6% | 9.9% | -3.43 |
| 380 | 94.0% | 19.2% | 18.5% | -2.14 |
| 400 | 92.0% | 18.4% | 23.6% | -1.41 |
| 420 | 90.4% | 17.5% | 28.4% | -0.69 |
| 440 | 88.0% | 16.5% | 34.3% | 0.13 |
| 460 | 82.7% | 14.7% | 45.1% | 1.47 |
| 480 | 78.5% | 13.6% | 51.7% | 2.16 |
| 500 | 68.9% | 12.2% | 62.0% | 2.76 |
| 520 | 61.5% | 11.2% | 68.9% | 3.03 |
| 540 | 40.5% | 8.9% | 83.7% | 2.83 |
| 560 | 18.4% | 6.3% | 94.7% | 1.71 |
| 580 | 3.7% | 3.7% | 99.4% | 0.43 |
| 600 | 0.0% | none kept | 100.0% | 0.00 |

![Profit by cutoff](figures/profit.png)

## Bad years

Defaults come in waves. Here one shared factor, the economy, moves every client's probability, with
the 4% correlation the Basel framework sets for revolving retail credit. Each client counts by what
they owe, so these rates differ from the table above.

| Period | Defaults, everyone | Profit, everyone | Defaults, kept | Loss, kept | Profit, kept |
| --- | --- | --- | --- | --- | --- |
| Average | 21.0% | -3.9% | 10.0% | 7.5% | 6.0% |
| 1 in 10 | 26.9% | -9.2% | 14.7% | 11.0% | 1.8% |
| 1 in 100 | 32.9% | -14.6% | 20.1% | 15.1% | -3.1% |
| 1 in 1,000 | 37.6% | -18.8% | 24.7% | 18.5% | -7.2% |

Losses are shares of what clients owe, over the one-month horizon of the data. Simulating
20,000 periods client by client gives an average loss of
7.5% and a 1-in-1,000 loss of
18.9%, against 7.5% and
18.5% from the formula. The simulation also counts the luck of which
large balances default, which the formula ignores.

![Simulated losses](figures/losses.png)

## Fairness audit

Sex, age, education and marital status are never inputs. The impact ratio divides a group's
share kept by that of the best-treated group; a common rule of thumb looks closer below 0.80.
Groups under 100 test clients are left out.

| Attribute | Group | Clients | Actual default | Predicted | Kept | Impact ratio | Good clients kept | AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sex | female | 3613 | 20.5% | 21.5% | 62.9% | 1.00 | 70.9% | 0.764 |
| sex | male | 2380 | 24.6% | 23.0% | 59.5% | 0.95 | 69.0% | 0.759 |
| age | 30 to 39 | 2256 | 20.4% | 21.1% | 63.8% | 0.98 | 72.1% | 0.771 |
| age | 40 to 49 | 1275 | 24.1% | 21.1% | 64.9% | 1.00 | 75.0% | 0.776 |
| age | 50 and over | 525 | 24.0% | 23.0% | 59.8% | 0.92 | 67.4% | 0.723 |
| age | under 30 | 1937 | 22.3% | 23.7% | 57.2% | 0.88 | 65.4% | 0.755 |
| education | graduate school | 2149 | 19.4% | 19.6% | 66.2% | 1.00 | 74.4% | 0.771 |
| education | high school | 1005 | 25.5% | 25.1% | 55.2% | 0.83 | 64.0% | 0.753 |
| education | university | 2749 | 23.5% | 23.1% | 59.8% | 0.90 | 68.8% | 0.758 |
| marriage | married | 2678 | 24.1% | 22.3% | 61.8% | 1.00 | 71.5% | 0.773 |
| marriage | single | 3237 | 20.5% | 22.0% | 61.3% | 0.99 | 69.1% | 0.754 |

Giving the four attributes to the gradient boosting model changes its AUC by
+0.001 (95% interval
-0.001 to 0.003).
