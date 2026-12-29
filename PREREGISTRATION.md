# Preregistration

Written on 29 December 2026, before any backtest was run. The commit that adds this file is the
evidence for that date. Later changes are listed under [Amendments](#amendments), never made
silently.

## Question

Do mean-reverting spreads between same-industry US stocks earn a positive net excess return in
2020–2025, using rules fixed before that period is examined?

A well-supported "no" is a full result.

## Hypotheses

| | Hypothesis | Test on the holdout | Supported if |
|---|---|---|---|
| H1 | The selected strategy earns a positive net return | Mean monthly net excess return | The 95% bootstrap interval lies above zero at base costs, **and** the mean stays positive at double costs |
| H2 | A Kalman hedge ratio beats rolling OLS | Mean monthly difference in net return, M3 minus M2, same pairs and dates, entry threshold 2.0, base costs | The 95% bootstrap interval lies above zero |
| H3 | Returns are not repackaged factor exposure | Daily net returns of the selected strategy at base costs, regressed on five Fama-French factors plus momentum | Alpha is positive with a Newey-West t-statistic above 2 (21 lags) |

A result that misses its rule is reported as "not supported". It is never reworded as "promising".

**Power.** With six years of data, the standard error of an annualised Sharpe ratio is about
1/√6 ≈ 0.41, so an observed Sharpe below roughly 0.8 cannot be told apart from zero. Failing to
support H1 is not proof that the return is zero.

## Sample

| Period | Dates | Permitted use |
|---|---|---|
| Development | 2005–2012 | Build, debug and explore |
| Validation | 2013–2019 | Compare the logged configurations and select one |
| Holdout | 2020–2025 | One run, after the code is frozen and tagged |

The holdout prices are downloaded and checked for errors together with the rest. No spread, signal
or return of any strategy is computed on them before the final run. Published work already covers
part of the period, so it is not perfectly unseen.

## Data

- **Prices:** daily data from Yahoo Finance through yfinance, January 2004 to December 2025.
- **Candidates:** common stocks now listed on NYSE, NASDAQ or NYSE American. ETFs, funds, partnerships, depositary receipts,
  foreign ordinary shares and blank-cheque companies are removed by security name.
- **Universe:** at the first session of each month, the 300 stocks with the highest median daily
  dollar volume over the previous 12 months. A stock needs a price on every session of that window
  and a nominal closing price above $5 on its last day. REITs and companies whose country is not
  the United States in Yahoo's profile are left out. For companies with
  several share classes, only the most liquid class is used.
- **Pairs:** only within the same Yahoo industry.
- **Quality:** a duplicate date, a date that is not an NYSE session, or an invalid close or volume
  removes the ticker. Daily moves above 40%, and spin-offs that Yahoo may have counted twice, are
  listed and reviewed by hand. Source errors found that way are corrected in `configs/data.yaml`
  with a reason. No price is ever forward-filled.
- **Disappearing stocks:** if prices stop while a position is open, a long leg is closed at 30%
  below the last price and a short leg at the last price.

### Known biases

- **Survivorship.** Many delisted companies are missing, so results are an optimistic estimate.
  `statarb data coverage` counts how many former S&P 500 members lack prices.
- **Industry and country labels** are today's labels, not those of the time.
- **Adjusted prices** reflect Yahoo's current view of past dividends and splits.

## Strategy

Formation window 12 months, trading window 6 months, 20 pairs, a new portfolio every month, so six
portfolios overlap.

| Model | Pair selection | Hedge ratio | Extra rule |
|---|---|---|---|
| M0 | Smallest distance between normalised prices | Equal dollars | None |
| M1 | Cointegration | OLS, fixed at formation | None |
| M2 | Cointegration | Rolling 60-day OLS | None |
| M3 | Cointegration | Kalman filter | None |
| M4 | Cointegration | Kalman filter | Mean-reversion speed κ > 8.4 per year |

- **Cointegration:** Engle-Granger on log prices in both orders, keeping the larger p-value. Pairs
  are ranked by p-value. The number surviving Benjamini-Hochberg control at 10% is reported.
- **Kalman filter:** noise variances estimated by maximum likelihood on the formation window only.
  Signals use one-step-ahead forecast errors, never smoothed states.
- **Entry** when the standardised spread exceeds the threshold in absolute value. **Exit** when it
  crosses its mean, the trading window ends, or a stock is delisted.
- **Execution** at the close of the day after the signal.
- **Grid:** five models × entry thresholds 1.5, 2.0 and 2.5. That is 15 configurations, a hard limit.

## Costs

| Scenario | Per one-way trade, each leg | Annual borrow fee on shorts |
|---|---|---|
| Low | 2 bps | 0.25% |
| **Base** | **5 bps** | **0.50%** |
| Double | 10 bps | 1.00% |
| Severe | 20 bps | 3.00% |

Rebalancing trades are charged like any other trade. Returns are net and on committed capital,
which counts idle pairs. The positions finance themselves, so the net return is already an excess
return, and no interest is credited on collateral.

## Selection and inference

- **Selection:** the configuration with the highest net Sharpe ratio on 2013–2019 at base costs.
- **Selection strength:** its deflated Sharpe ratio, using the number of configurations tried. The
  target is 0.95. If none reaches it, the best configuration still goes to the holdout once, and the
  report says that selection was weak.
- **Intervals:** stationary bootstrap, 10,000 resamples, automatic block length (Politis and White),
  percentile interval, seed 20261229.

## Tests designed to break the result

Placebo pairs, simulated random walks, simulated cointegrated pairs with known parameters, one extra
day of delay, removal of the best five pairs and the best month, separate results for 2008, 2020 and
calm years, and August 2007. These are reported whatever they show, and they do not change a verdict.

## Amendments

- **29 December 2026, before any backtest.** Foreign companies are now also excluded by Yahoo's
  country field. The first look at the stock list showed that Canadian and other foreign companies
  with "common shares" passed the name filter.
- **29 December 2026, before any backtest.** Former S&P 500 members that are no longer listed are
  not candidates any more. For those tickers Yahoo returned only prices of other securities that
  took over the ticker, so the universe contains surviving companies only.
- **29 December 2026, before any backtest.** Two source errors are corrected by hand in
  `configs/data.yaml`: Berkshire's class A volume and Fiserv's missing profile. The review list now
  also covers spin-offs entered as both a split and a dividend.
- **29 December 2026, before any backtest.** Details the plan had left open:
  - *Committed capital.* Each pair has $1. A trade opens with $1 long and $1 short, and the shares
    stay fixed until the exit unless the model rebalances. Gains are not reinvested, so a month's
    return is the sum of its days. The strategy return is the average over the overlapping
    portfolios, with idle pairs counted at zero.
  - *Sharpe ratio.* Mean over standard deviation of daily net returns, times √252.
  - *M0 signal.* The spread is the difference between the two normalised total return indices, both
    set to 1 at the start of the formation window. Its mean and standard deviation come from the
    formation window.
  - *Period edges.* A period includes the portfolios that were formed before it and still trade in
    it. A position still open on the last day of the period is marked to market.
- **29 December 2026, before any backtest.** All 182 suspicious days were reviewed. Six returns
  distorted by spin-offs or cash payments are corrected in `configs/data.yaml`, four from the
  arithmetic of the event and two, which could not be verified, with the market return. The other
  days had no split and almost all had unusually high volume, so they are kept. Match Group is
  excluded, because Yahoo shows the history of its former parent under its ticker.
- **29 December 2026, before any cointegration or Kalman model was run on real data.** Details the
  plan had left open for M1 to M4:
  - *Prices.* The models use the logarithm of the total return index, so dividends are included.
  - *Cointegration test.* Engle-Granger with a constant and one lagged difference in the residual
    test. The order of the two stocks with the lower p-value sets which one is the dependent
    variable. The higher p-value is used for the ranking, as planned.
  - *Hedge ratio limits.* A pair needs a formation hedge ratio between 1/3 and 3. Outside that range
    the trade is mostly a bet on one stock. If a later hedge ratio reaches zero, the position is
    closed.
  - *Position size.* The two legs are in the proportion 1 : hedge ratio and add up to $2 per $1 of
    committed capital, the same as in M0.
  - *M1* keeps the formation mean, standard deviation and hedge ratio. Its shares stay fixed until
    the exit.
  - *M2* re-estimates all three every day on the latest 60 sessions. *M3* standardises the
    one-step-ahead forecast error by the standard deviation the filter predicts for it. In both, an
    open position is rebalanced to the current hedge ratio every day, and the trades are charged.
  - *M4* applies the speed filter to the formation residual before the 20 best pairs are taken.
  - *Deflated Sharpe ratio.* Computed on daily net returns at base costs, with all 15
    configurations as trials.
  - *Bootstrap.* Applied to monthly returns.
  - *Holdout run.* One command runs the selected configuration, plus M2 and M3 at a threshold of
    2.0, which H2 needs. It refuses to run a second time.
