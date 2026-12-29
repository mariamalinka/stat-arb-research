# Second study: selection on 2013–2019

Rules: [PREREGISTRATION-2.md](../PREREGISTRATION-2.md). Mean net return in basis points of committed
capital per month at base costs, with the return before costs in brackets.

| | 2005–2012 | 2013–2019 | Net Sharpe, 2013–2019 | 2020–2025, not a test |
|---|---:|---:|---:|---:|
| M2, the first study's choice | 20.7 (34.5) | 1.4 (15.0) | 0.07 | 11.1 (24.7) |
| R1, frozen hedge | 34.2 (43.0) | −3.3 (5.8) | −0.13 | −7.1 (1.7) |
| R2, frozen hedge, every pair | −1.2 (6.5) | −5.7 (2.2) | −0.34 | −1.4 (6.0) |
| R3, stock against its industry | 2.8 (11.8) | −5.5 (3.5) | −0.36 | −7.4 (1.8) |

**Selected: M2 again.** None of the repairs helps. Freezing the hedge halves the trading but loses more
of the return before costs than it saves. Trading every pair, or a whole industry, lowers the volatility
but leaves almost nothing before costs.

So the weaknesses found in the first study were real, but they were not the reason for the missing
profit. The gap between two similar stocks simply does not close reliably enough. No further variants
were tried: with 18 configurations behind it, the next good-looking one would most likely be luck.

The last column was computed after the selection. Its first three runs were made before the code was
committed and are marked `-dirty` in `trials.jsonl`; they were repeated from the commit.
