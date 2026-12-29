# Does pairs trading still work in US stocks?

A preregistered study of 2020–2025, with a fresh test on 2026. **Short answer: not reliably, once costs are paid.**

![Cumulative return of the selected strategy before and after costs, 2005 to 2025](report/figures/cumulative.svg)

*The strategy selected on 2013–2019. Only the shaded years are a fair test.*

**[Read the report](report/report.pdf)**

## Result

| Hypothesis, fixed in advance | Result on 2020–2025 | Verdict |
|---|---|---|
| H1: the selected strategy earns a positive net return | 11 bps per month, 95% interval −16 to 38; negative at double costs | Not supported |
| H2: a Kalman hedge ratio beats a rolling regression | 39 bps per month *worse*, interval −71 to −11 | Not supported |
| H3: the return is not repackaged factor exposure | Alpha 0.8% a year, t = 0.49 | Not supported |

The net Sharpe ratio is 0.28 with a 95% interval from −0.49 to 1.05. The strategy breaks even at 9.6
bps per trade.

**Why it fails.** Of the pairs chosen for looking cointegrated, 83–90% passed a 5% test in the year
they were chosen, and 5% passed it in the year after. In the holdout, the strategy's return lies
well inside the range of 20 runs with pairs drawn at random from the same industries.

![Share of pairs that pass a cointegration test in the formation year and the year after](report/figures/persistence.svg)

## Can it be repaired?

A [second preregistered study](PREREGISTRATION-2.md) tried three repairs: freezing the hedge during a
trade, trading every same-industry pair, and trading each stock against its industry. All three lost
money after costs in 2013–2019 ([results](experiments/selection-2.md)). The weaknesses were real, but
they were not the reason for the missing profit.

## Fresh test on 2026

The selected strategy then ran once on 2026, a year that no part of this work had used. Its code was
tagged (`forward-freeze`) and pushed before the 2026 prices were downloaded. It lost 28 bps per month
after costs: net Sharpe ratio −0.66, 95% interval −2.61 to 1.32. One year is too short to prove a loss,
but there is no sign of a hidden profit.

## How the answer was reached

1. **Rules first.** Hypotheses, costs and tests are in [PREREGISTRATION.md](PREREGISTRATION.md),
   committed before any backtest. Later changes are dated amendments.
2. **Five models, 15 configurations.** Distance, fixed and rolling cointegration, and two Kalman
   filters, each at three entry thresholds. All runs are in [experiments](experiments/README.md).
3. **One selection on 2013–2019.** The winner had a deflated Sharpe ratio of 0.003 against a target of
   0.95, so it was already a weak choice.
4. **One run on 2020–2025**, from the tagged commit `holdout-freeze`. The program refuses a second.
5. **Attempts to break the result:** random pairs, slower execution, and removal of the best pairs
   and the best month.

## Run it

Install [uv](https://docs.astral.sh/uv/), then:

```
uv sync
uv run pytest             # needs no download: the tests use artificial prices
uv run statarb data all   # downloads and prepares the data
uv run statarb backtest configs/strategies/m2_t20.yaml --period validation
uv run statarb report     # needs all saved backtests
```

The download covers several thousand stocks. If Yahoo stops answering, run the same command later
and it continues where it stopped. Settings are in [configs/data.yaml](configs/data.yaml).

| Step of `statarb data` | Result |
|---|---|
| `candidates` | Common stocks listed today, plus former S&P 500 members for the `coverage` count |
| `download` | One read-only price file per stock, with checksum and download time |
| `factors` | Daily Fama-French factors and momentum |
| `check` | Every data problem found, by stock and date |
| `coverage` | How many former S&P 500 members have no prices |
| `universe` | The 300 most liquid stocks at the start of each month, and the suspicious days to review by hand |

## Design choices

- **No look-ahead.** Decisions for a date use only earlier sessions. A test scrambles all later
  prices and checks that nothing changes. A signal is traded at the next day's close.
- **Every trial is logged.** `experiments/trials.jsonl` records each run with its commit and the
  checksum of its data. Ordinary commands cannot reach the holdout.
- **Checked against known answers.** The Kalman filter and the cointegration test match statsmodels,
  and the models recover the parameters of simulated pairs.
- **Prices as traded.** Yahoo restates old prices after every split. The $5 price rule uses prices
  with those splits undone, because otherwise a future split could remove a stock from the past.
- **Reproducible data.** Yahoo's history changes without notice, so raw files are never overwritten
  and each result can be tied to a checksum of the whole snapshot.

## Limitations

The data is free and incomplete: the universe contains only companies that are still listed today.
Of 352 removals from the S&P 500 between 2004 and 2025, Yahoo has the right company's prices for
100. Every one of the other 252 is missing, or its ticker now belongs to another security. The
results are therefore optimistic. Daily data cannot show intraday execution, market impact or real
borrow availability, and six years are too few to rule out a small profit.

Raw data is not included, because its terms do not allow redistribution.
