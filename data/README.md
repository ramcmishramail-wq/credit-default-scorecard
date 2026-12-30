# Data

`uci_credit_default.csv.gz` is the "Default of Credit Card Clients" dataset: 30,000 credit card
clients of a bank in Taiwan, April to September 2005, and whether each defaulted the next month.

> Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C55S3H

- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The MIT licence of this
  repository covers the code, not this file.
- **Changes:** saved as gzipped CSV. The values are untouched; cleaning happens in
  `src/scorecard/data.py`.
- **How it got here:** the UCI site was not reachable when this was built, so the CSV came from a
  public GitHub copy. It was compared value by value with a copy of the original `.xls`, and the
  client and default counts (30,000 and 6,636) were checked. Loading verifies its SHA-256.

| Columns | Meaning |
| --- | --- |
| `LIMIT_BAL` | Credit limit, in New Taiwan dollars |
| `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Demographics, used only in the fairness audit |
| `PAY_0`, `PAY_2` to `PAY_6` | Repayment status, September back to April. 1 to 9 = months late |
| `BILL_AMT1` to `BILL_AMT6` | Statement balance, September back to April |
| `PAY_AMT1` to `PAY_AMT6` | Amount paid, September back to April |
| `default.payment.next.month` | 1 = defaulted in October 2005 |

## Things to know before using it

- **Undefined codes.** The data dictionary defines -1 (paid duly) and 1 to 9 for repayment status. The
  file also holds -2 and 0, which it does not define. This project treats every value of 0 or less as
  "not late".
- **"One month late" appears almost only in September.** 12% of clients carry code 1 in that month and
  0.1% in August. Nearly a third of those clients had no bill to pay. Counts of late months are
  therefore not comparable between September and earlier months.
- **Clients without bills are not safe.** About 3% had no bill in six months, and 37% of them
  defaulted, against 22% overall.
- **Repeats.** 35 rows are copies of another client in everything but the id, and are dropped.
