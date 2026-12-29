# Preregistration of the second study

Written on 29 December 2026, after the first study was finished and before any of the strategies
below was run on real prices or any 2026 price was downloaded. The first study is described in
[PREREGISTRATION.md](PREREGISTRATION.md). Its verdicts are final and nothing here changes them.

## Why a second study

The first study found three weaknesses in its own strategy (M2, rolling OLS):

1. Choosing the 20 "most cointegrated" pairs mostly selects luck.
2. The hedge ratio and the mean keep moving during a trade. The signal can recover while the
   money is lost, and the hedge can almost disappear.
3. A single partner exposes the trade to one company's news.

Each new strategy removes one more of them.

| | Trades | Hedge ratio and mean during a trade | Removes |
|---|---|---|---|
| R1 | The 20 pairs with the lowest cointegration p-value, as in M2 | Frozen at entry | 2 |
| R2 | Every same-industry pair | Frozen at entry | 1 and 2 |
| R3 | Every stock against the average of the other stocks in its industry | Frozen at entry | 1, 2 and 3 |

## Rules

- **Entry.** The rolling 60-day regression of M2, with a threshold of 2.0. A trade opens only if the
  hedge ratio is between 1/3 and 3.
- **During the trade.** The intercept, hedge ratio and standard deviation of the entry day stay in
  force, and the shares stay fixed. The trade closes when the gap crosses the frozen mean or the
  six-month window ends. A new entry is possible from the next day.
- **R3.** An industry needs at least four stocks. The other stocks have equal weights, restored
  every day. The dollars traded for that are estimated from each day's returns and charged.
- **Everything else** is as in the first study: universe, 12-month formation, six-month trading,
  one-day delay, $1 of capital and $2 of stock for each pair, cost scenarios, and capital counted for idle pairs.
- **No grid.** One threshold, so three new configurations and no others.

## Selection

Among M2 at a threshold of 2.0, R1, R2 and R3, the one with the highest net Sharpe ratio on 2013–2019 at
base costs is selected. The deflated Sharpe ratio counts all 18 configurations of both studies.

## What each period can show

| Period | Status |
|---|---|
| 2005–2012 | Development |
| 2013–2019 | Selection. Already used once by the first study |
| 2020–2025 | **Not a test.** The three strategies were designed after seeing this period. Results are shown and labelled as such |
| 2026, 2 January to 28 December | The test. One run, from tagged code |

## Hypothesis

**F1.** The selected strategy earns a positive net return in 2026. It is supported if the 95%
bootstrap interval of the mean *daily* net return at base costs lies above zero and the mean stays
positive at double costs. Daily returns are used because one year has only twelve months.

**Power.** With one year of data, the standard error of a yearly Sharpe ratio is about 1.0. Only a
Sharpe ratio near 2 could be told apart from zero. "Not supported" is therefore the likely outcome
even if the strategy has some merit, and the test can mainly catch a strategy that clearly fails.
The run can be repeated with the same frozen code when more years exist.

## Data for 2026

A new snapshot is downloaded after the code is tagged, with the same checks. Prices start in June 2024,
because portfolios formed from July 2025 still trade in 2026. Companies that left the market during
2026 are missing, as before. Large moves next to splits are reviewed by hand before the strategy is
run, and every correction is written into `configs/data-2026.yaml`.
