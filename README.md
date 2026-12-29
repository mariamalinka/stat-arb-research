# Does pairs trading still work in US stocks?

A preregistered study of whether mean-reverting spreads between same-industry US stocks still earn
a positive return after realistic costs, and whether an adaptive hedge ratio helps.

**Status:** the distance baseline has run on the development period, 2005–2012, and does not make
money there ([details](experiments/m0-development.md)). Nothing has been run on later data. The
hypotheses, rules and limits were fixed first, in [PREREGISTRATION.md](PREREGISTRATION.md).

## Approach

| Stage | Content | State |
|---|---|---|
| 1 | Data, quality checks, point-in-time universe | Done |
| 2 | Cost-aware backtester and distance baseline | Done |
| 3 | Cointegration and Kalman filter models, selection on 2013–2019 | Planned |
| 4 | One run on the 2020–2025 holdout, report | Planned |

## Run it

Install [uv](https://docs.astral.sh/uv/), then:

```
uv sync
uv run pytest             # needs no download: the tests use artificial prices
uv run statarb data all   # downloads and prepares the data
uv run statarb backtest configs/strategies/m0_t20.yaml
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
  checksum of its data. The holdout is locked in code until the final run.
- **Prices as traded.** Yahoo restates old prices after every split. The $5 price rule uses prices
  with those splits undone, because otherwise a future split could remove a stock from the past.
- **Reproducible data.** Yahoo's history changes without notice, so raw files are never overwritten
  and each result can be tied to a checksum of the whole snapshot.

## Limitations

The data is free and incomplete: the universe contains only companies that are still listed today.
Of 352 removals from the S&P 500 between 2004 and 2025, Yahoo has the right company's prices for
100. Every one of the other 252 is missing, or its ticker now belongs to another security. Results
will therefore be an optimistic estimate. Daily data
cannot show intraday execution, market impact or real borrow availability.

Raw data is not included, because its terms do not allow redistribution.
