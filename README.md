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

## Follow-up

A [second preregistered study](PREREGISTRATION-2.md) tried three repairs: a hedge frozen at entry, every
same-industry pair instead of the best 20, and each stock against its industry. All three lost money
after costs in 2013–2019.

The selected strategy then ran once on 2026, with code pushed before those prices were downloaded. It
lost 28 bps per month after costs (net Sharpe ratio −0.66, 95% interval −2.61 to 1.32).

## Method

Rules were fixed in [PREREGISTRATION.md](PREREGISTRATION.md) before any backtest. Five models with three
entry thresholds each were compared on 2013–2019. The best one ran once on 2020–2025, from the tag
`holdout-freeze`.

- Signals use only past prices and trade at the next day's close. A test scrambles all later prices
  and checks that no earlier decision changes.
- The Kalman filter and the cointegration test are checked against statsmodels.
- Every run is in `experiments/trials.jsonl`, with its commit and the checksum of its data. The period
  `seen` is 2020–2025 again, for the second study's strategies, and is not a test. The first three of
  those runs were made before the code was committed (`-dirty`) and then repeated.

## Run it

Install [uv](https://docs.astral.sh/uv/), then:

```
uv sync
uv run pytest             # uses artificial prices, no download
uv run statarb data all   # several thousand stocks; continues where it stopped
uv run statarb backtest configs/strategies/m2_t20.yaml --period validation
```

Settings are in [configs/data.yaml](configs/data.yaml).

## Limitations

The prices are free Yahoo data, and only companies still listed today are included. Of 352 removals
from the S&P 500 between 2004 and 2025, Yahoo has the right company's prices for 100, so the results
are optimistic. Daily data cannot show market impact or real borrow availability. Raw prices are not
included, because their terms do not allow redistribution.
