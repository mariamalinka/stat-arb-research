# M0 on the development period, 2005–2012

The distance rule loses a little money in every version of the grid, even before costs.

| Entry threshold | Gross, bps per month | Net at base costs | Net at double costs | Net Sharpe | Trades that converge |
|---|---|---|---|---|---|
| 1.5 | −1.2 | −9.4 | −17.7 | −0.33 | 47% |
| 2.0 | −4.0 | −10.6 | −17.2 | −0.38 | 37% |
| 2.5 | −3.6 | −9.0 | −14.5 | −0.35 | 29% |

None of these means is statistically different from zero (Newey-West t between −1.1 and −1.3).
Returns are on $1 of committed capital per pair. The full records are in `trials.jsonl`.

## Is the backtester wrong?

The same code earns a high Sharpe ratio on simulated spreads that do revert, and nothing before
costs on simulated random walks. Tests cover look-ahead, daily accounting and a trade worked out by
hand. The low return is therefore more likely a property of the period and the stocks.

## Why is it below published results?

Gatev, Goetzmann and Rouwenhorst report up to 11% a year for 1962–2002. Do and Faff extend the
sample to 2009 and find the strategy largely unprofitable after 2002, which is nearly the whole of
this period. The rest of the design also matters. These diagnostics change one thing at a time at a
threshold of 2.0. They are not part of the grid and were not used to change it.

| Variant | Gross, bps per month | t |
|---|---|---|
| M0 as preregistered | −4.0 | −0.5 |
| Trade at the signal's own closing price (not possible in practice) | +2.2 | 0.3 |
| Restart the spread at zero when trading begins | +4.1 | 0.5 |
| Pairs across industries | +12.9 | 1.0 |
| Pairs across industries, spread restarted | +10.4 | 0.9 |

- **Few pairs to choose from.** The universe has about 640 same-industry pairs a month. Choosing 20
  of them puts half of all pairs in electric utilities.
- **The financial crisis.** The worst trades are bank and insurance pairs such as BAC/WFC and C/JPM
  in 2007–2008. Their prices separated and never came back.
- **Trades that fail outweigh those that work.** A trade that converges earns 7.3% on average. One
  closed at the end of the window loses 4.6%, and there are more of them.
- **Waiting a day** costs about 6 bps a month.

No variant is significantly different from zero, so the ranking between them is weak evidence. The
missing delisted companies should make these results too good, not too bad.
