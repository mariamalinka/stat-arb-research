# Selection on 2013–2019

Written before the holdout run. All 15 configurations were run on the development and validation
periods and are in `trials.jsonl`. A first pass of M1 to M4 on 2005–2012, at a threshold of 2.0
and with the same code, was made to check the software; it gave the same numbers and led to no change.

Mean net return in basis points of committed capital per month, at base costs, and annualised Sharpe
ratio.

| Configuration | 2005–2012 | Sharpe | 2013–2019 | Sharpe | 2013–2019 before costs |
|---|---:|---:|---:|---:|---:|
| M0, 1.5 | −9.4 | −0.33 | −19.0 | −0.87 | −10.7 |
| M0, 2.0 | −10.6 | −0.38 | −16.3 | −0.79 | −9.3 |
| M0, 2.5 | −9.0 | −0.35 | −15.1 | −0.78 | −9.2 |
| M1, 1.5 | 26.9 | 0.57 | −15.8 | −0.57 | −6.5 |
| M1, 2.0 | 30.9 | 0.67 | −12.2 | −0.47 | −4.6 |
| M1, 2.5 | 34.3 | 0.77 | −8.8 | −0.36 | −2.4 |
| M2, 1.5 | 19.3 | 0.45 | −1.0 | −0.04 | 17.7 |
| M2, 2.0 | 20.7 | 0.57 | 1.4 | 0.07 | 15.0 |
| M2, 2.5 | 18.0 | 0.62 | −0.2 | −0.01 | 8.5 |
| M3, 1.5 | −2.7 | −0.10 | −27.1 | −1.69 | 5.0 |
| M3, 2.0 | 3.7 | 0.18 | −19.9 | −1.62 | −4.3 |
| M3, 2.5 | 7.3 | 0.43 | −11.6 | −1.16 | −3.4 |
| M4, 1.5 | −2.5 | −0.09 | −27.1 | −1.69 | 5.0 |
| M4, 2.0 | 3.7 | 0.18 | −19.9 | −1.62 | −4.3 |
| M4, 2.5 | 7.2 | 0.43 | −11.6 | −1.16 | −3.4 |

**Selected: M2 (rolling OLS) with an entry threshold of 2.0**, because it has the highest net Sharpe
ratio on 2013–2019, as the preregistration requires.

The selection is weak. A net Sharpe ratio of 0.07 is far below the 1.1 that the best of 15 unskilled
configurations would be expected to reach given how much their results differ, and the deflated
Sharpe ratio is 0.003 against a target of 0.95.

Three things stand out:

- M1 earned the most in 2005–2012 and lost money in 2013–2019. Choosing on the earlier period would
  have been a mistake.
- M2 still earns about 15 bps per month before costs in 2013–2019. Costs take almost all of it.
- The Kalman filter (M3) learns the new hedge ratio so quickly that a divergence is gone within about
  two sessions. It trades often and earns little per trade. M4 is the same strategy as M3 in
  2013–2019: every pair that ranks in the best 20 already passes the speed filter.

**Expectation for 2020–2025, recorded in advance:** H1 and H2 will probably not be supported.
