# Results

Written by `scorecard report`; do not edit by hand. Clients: 17,979 train (22.1% default), 5,993 valid (22.1% default), 5,993 test (22.1% default).
Every figure below is on the test clients unless it says otherwise.

## Accuracy

| Measure | Scorecard | Gradient boosting |
| --- | --- | --- |
| AUC | 0.759 | 0.776 |
| Gini | 0.518 | 0.551 |
| KS | 0.395 | 0.414 |
| Brier score (lower is better) | 0.141 | 0.138 |
| Calibration error (lower is better) | 0.014 | 0.016 |
| Defaulters found in the riskiest 10% | 0.295 | 0.296 |

- Scorecard AUC, 95% interval: 0.744 to 0.775. Gradient boosting:
  0.761 to 0.790.
- Gradient boosting gains 0.017 AUC over the scorecard
  (95% interval 0.011 to 0.023).
- Ranking by the latest payment delay alone gives an AUC of 0.687.
- Validation AUC of the scorecard was 0.771.

![ROC curves](figures/roc.png)
![Calibration](figures/calibration.png)
![Score distribution](figures/scores.png)

## The scorecard

Start from 320 points and add the points of each matching row.
A score of 600 means 20 good clients for each defaulter, and 40 more points doubles that.

| Feature | Range | Training clients | Default rate | Points |
| --- | --- | --- | --- | --- |
| Months behind in the latest month | up to 0 | 13,956 | 13.7% | 107 |
| Months behind in the latest month | over 0, up to 1 | 2,143 | 34.1% | 61 |
| Months behind in the latest month | over 1 | 1,880 | 70.7% | 0 |
| Worst delay in the last 6 months | up to 0 | 12,007 | 11.6% | 37 |
| Worst delay in the last 6 months | over 0, up to 1 | 977 | 25.6% | 23 |
| Worst delay in the last 6 months | over 1, up to 2 | 4,299 | 44.0% | 11 |
| Worst delay in the last 6 months | over 2 | 696 | 63.4% | 0 |
| Months with a bill due but nothing paid | up to 0 | 13,497 | 15.6% | 23 |
| Months with a bill due but nothing paid | over 0, up to 1 | 3,001 | 36.8% | 8 |
| Months with a bill due but nothing paid | over 1 | 1,481 | 52.3% | 0 |
| Smallest monthly payment | up to 0 | 8,682 | 31.1% | 0 |
| Smallest monthly payment | over 0, up to 745 | 2,555 | 16.8% | 10 |
| Smallest monthly payment | over 745, up to 1,541 | 2,247 | 15.0% | 11 |
| Smallest monthly payment | over 1,541, up to 4,810 | 3,146 | 12.1% | 14 |
| Smallest monthly payment | over 4,810 | 1,349 | 9.3% | 18 |
| Average monthly payment | up to 0 | 842 | 37.9% | 0 |
| Average monthly payment | over 0, up to 2,050 | 7,250 | 28.3% | 15 |
| Average monthly payment | over 2,050, up to 2,404 | 898 | 22.6% | 26 |
| Average monthly payment | over 2,404, up to 6,844 | 5,393 | 18.1% | 36 |
| Average monthly payment | over 6,844, up to 12,231 | 1,798 | 14.5% | 45 |
| Average monthly payment | over 12,231 | 1,798 | 9.5% | 62 |
| Average share of the limit in use | up to 0.414 | 10,338 | 17.9% | 28 |
| Average share of the limit in use | over 0.414, up to 0.494 | 899 | 21.1% | 21 |
| Average share of the limit in use | over 0.494, up to 0.618 | 1,348 | 24.6% | 14 |
| Average share of the limit in use | over 0.618, up to 0.793 | 2,247 | 26.2% | 11 |
| Average share of the limit in use | over 0.793, up to 0.857 | 899 | 30.5% | 4 |
| Average share of the limit in use | over 0.857 | 2,248 | 33.1% | 0 |

Candidate features that were left out:

| Feature | Why |
| --- | --- |
| `times_late_6m` | correlation 0.76 with months_late_now |
| `worst_late_prior` | correlation 0.92 with worst_late_6m |
| `utilisation_change` | default rate moves against the expected direction |
| `utilisation_now` | correlation 0.83 with utilisation_avg |
| `payment_ratio_avg` | weight -0.136 is below 0.1 next to the others |
| `payment_ratio_now` | weight -0.090 is below 0.1 next to the others |
| `credit_limit` | weight 0.064 is below 0.1 next to the others |

## Cutoff

Assumed, not taken from the data: a default loses 75% of exposure and a good
client earns 15%. That breaks even at a 16.7% probability of
default, which is a score of 520. Searching the validation clients for the most
profitable cutoff gives 516.

At 520 the policy keeps 60.7% of clients, of whom
11.4% default, and declines 68.8% of
defaulters. Profit per 100 of exposure is 2.89, against
-4.91 when everyone is kept.

| Cutoff | Kept | Default rate of kept | Defaulters declined | Profit per 100 |
| --- | --- | --- | --- | --- |
| 320 | 100.0% | 22.1% | 0.0% | -4.91 |
| 340 | 99.5% | 22.0% | 1.1% | -4.77 |
| 360 | 97.9% | 21.2% | 6.4% | -3.95 |
| 380 | 95.1% | 19.7% | 15.5% | -2.58 |
| 400 | 92.2% | 18.3% | 23.6% | -1.39 |
| 420 | 89.0% | 17.0% | 31.4% | -0.30 |
| 440 | 85.9% | 15.7% | 38.9% | 0.72 |
| 460 | 81.7% | 14.5% | 46.5% | 1.61 |
| 480 | 76.5% | 13.7% | 52.6% | 2.05 |
| 500 | 70.5% | 12.6% | 59.7% | 2.56 |
| 520 | 60.7% | 11.4% | 68.8% | 2.89 |
| 540 | 42.3% | 9.6% | 81.7% | 2.69 |
| 560 | 21.6% | 6.9% | 93.3% | 1.91 |
| 580 | 4.9% | 3.8% | 99.2% | 0.56 |
| 600 | 0.0% | none kept | 100.0% | 0.00 |

![Profit by cutoff](figures/profit.png)

## Fairness audit

Sex, age, education and marital status are never inputs. The impact ratio divides a group's
share kept by that of the best-treated group; a common rule of thumb looks closer below 0.80.
Groups under 100 test clients are left out.

| Attribute | Group | Clients | Actual default | Predicted | Kept | Impact ratio | Good clients kept | AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sex | female | 3613 | 20.5% | 21.8% | 61.6% | 1.00 | 69.4% | 0.761 |
| sex | male | 2380 | 24.6% | 23.2% | 59.5% | 0.97 | 68.7% | 0.756 |
| age | 30 to 39 | 2256 | 20.4% | 21.3% | 63.1% | 0.99 | 71.1% | 0.764 |
| age | 40 to 49 | 1275 | 24.1% | 21.2% | 63.9% | 1.00 | 73.6% | 0.777 |
| age | 50 and over | 525 | 24.0% | 23.5% | 59.4% | 0.93 | 66.7% | 0.723 |
| age | under 30 | 1937 | 22.3% | 24.1% | 56.2% | 0.88 | 64.5% | 0.753 |
| education | graduate school | 2149 | 19.4% | 19.8% | 64.2% | 1.00 | 72.2% | 0.767 |
| education | high school | 1005 | 25.5% | 25.4% | 55.6% | 0.87 | 64.1% | 0.750 |
| education | university | 2749 | 23.5% | 23.4% | 59.7% | 0.93 | 68.5% | 0.755 |
| marriage | married | 2678 | 24.1% | 22.5% | 60.8% | 1.00 | 70.2% | 0.770 |
| marriage | single | 3237 | 20.5% | 22.3% | 60.5% | 1.00 | 68.2% | 0.751 |

Giving the four attributes to the gradient boosting model changes its AUC by
+0.001 (95% interval
-0.001 to 0.003).
