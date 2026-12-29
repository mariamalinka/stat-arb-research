#let holdout = json("../experiments/holdout.json")
#let selection = json("../experiments/selection.json")
#let robust = json("../experiments/robustness.json")
#let numbers = json("numbers.json")
#let forward = json("../experiments/forward-2026.json")

#let fixed(x, digits) = {
  let text = str(calc.round(calc.abs(x), digits: digits))
  if digits > 0 {
    if not text.contains(".") { text += "." }
    let missing = digits - text.split(".").at(1).len()
    text += "0" * missing
  }
  if calc.round(x, digits: digits) < 0 { "−" + text } else { text }
}
#let bps(x) = fixed(x * 10000, 1)
#let pct(x, digits: 0) = fixed(x * 100, digits) + "%"
#let num(x) = fixed(x, 2)

#let m2 = holdout.metrics.m2_t20
#let m3 = holdout.metrics.m3_t20

#set document(title: "Does pairs trading still work in US stocks?")
#set page(paper: "a4", margin: (x: 2.4cm, y: 2.3cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 0.95em)
#set heading(numbering: "1.")
#show heading: set block(above: 1.5em, below: 0.8em)
#show heading.where(level: 1): set text(size: 13pt)
#show heading.where(level: 2): set text(size: 11pt)
#show figure.caption: it => align(left, text(size: 9pt)[*#it.supplement #context it.counter.display(it.numbering).* #it.body])
#show figure: set block(above: 1.4em, below: 1.4em)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: none, inset: (x: 5pt, y: 3.5pt))
#show table: set text(size: 9pt)
#show link: set text(fill: rgb("#1a5fb4"))
#let rule = table.hline(stroke: 0.6pt)
#let thin = table.hline(stroke: 0.3pt + gray)

#align(left)[
  #text(size: 19pt, weight: "bold")[Does pairs trading still work in US stocks?]
  #v(-0.4em)
  #text(size: 12pt)[A preregistered test on 2020–2025]
  #v(-0.2em)
  #text(size: 9.5pt, fill: luma(90))[29 December 2026 #h(0.6em) · #h(0.6em) Code, trial log and preregistration are in the same repository]
]
#v(0.6em)

#block(fill: rgb("#f3f3f1"), inset: 11pt, radius: 3pt, width: 100%)[
  *Verdict.* This study finds no reliable profit after costs. The strategy chosen on 2013–2019 earned
  #bps(holdout.h1.mean) basis points of capital per month in 2020–2025, with a 95% interval from
  #bps(holdout.h1.low) to #bps(holdout.h1.high). At double costs it lost money. None of the three
  hypotheses is supported.

  *Why.* Pairs that looked cointegrated in one year were hardly more likely than other pairs to look
  so in the next. In the formation year about #pct(numbers.persistence.development.selected_before)
  of the selected pairs passed a 5% test. In the following year only
  #pct(numbers.persistence.development.selected_after) did. The choice of pairs was mostly luck. A
  second study with three repaired strategies did not find a profit either, and the original strategy lost money in a separate test on 2026.
]

= Question and rules

Pairs trading buys one stock and sells a similar one when their prices drift apart, and expects the
gap to close. Gatev, Goetzmann and Rouwenhorst (2006) reported returns of up to 11% a year for
1962–2002. Do and Faff (2012) found the strategy largely unprofitable after 2002 once costs are
counted. This study asks whether any profit remains in 2020–2025, and whether a hedge ratio that
adapts over time helps.

The hypotheses, sample split, costs and tests were written down before any backtest was run. The
years were split into development (2005–2012), validation (2013–2019) and a holdout (2020–2025) that
was run once, from tagged code. At most 15 configurations were allowed, and every configuration run is in a log.

#figure(
  table(
    columns: (auto, 1fr, 1fr, auto),
    align: (left, left, left, left),
    rule,
    table.header([], [*Supported if*], [*Result, 2020–2025*], [*Verdict*]),
    thin,
    [H1], [Net monthly return: 95% interval above zero, and mean above zero at double costs],
    [#bps(holdout.h1.mean) bps \[#bps(holdout.h1.low), #bps(holdout.h1.high)\]; #bps(holdout.h1.mean_at_double_costs) bps at double costs],
    [Not supported],
    [H2], [Kalman filter minus rolling OLS: 95% interval above zero],
    [#bps(holdout.h2.mean) bps \[#bps(holdout.h2.low), #bps(holdout.h2.high)\]],
    [Not supported],
    [H3], [Six-factor alpha positive with t above 2],
    [Alpha #pct(holdout.h3.alpha, digits: 1) a year, t = #num(holdout.h3.alpha_t)],
    [Not supported],
    rule,
  ),
  caption: [The three hypotheses. Returns are per month in basis points of committed capital.],
)

= Data

Daily prices for January 2004 to December 2025 come from Yahoo Finance. On the first session of each
month, the universe is the 300 US operating companies with the highest median dollar volume over the
past year, a price above \$5 and no missing day. Pairs are formed within the same industry only, which
gives about #fixed(numbers.periods.development.tested, 0) candidate pairs a month in 2005–2012 and
#fixed(numbers.periods.holdout.tested, 0) in 2020–2025. Over the full sample, 643 stocks enter the
universe at least once.

The main weakness is *survivorship*. Yahoo keeps few prices of companies that were delisted. Of 352
removals from the S&P 500 between 2004 and 2025, it has the right company's prices for 100. The
universe therefore holds only companies that are still listed, and all results here are optimistic
estimates. A bias in favour of the strategy makes the absence of a reliable profit more
convincing, not less.

All 182 suspicious price days were reviewed by hand. Six returns that Yahoo distorts around spin-offs
or cash payments were corrected, each with a written reason. No price was ever filled forward.

= Method

Each month, the 20 best pairs are chosen from the past 12 months and traded for six months, so six
portfolios overlap. A trade opens when the standardised gap exceeds a threshold and closes when the
gap crosses its mean or the six months end. Each trade holds \$2 of stock, long and short together,
for every \$1 of capital. Orders are filled at the close of the day *after* the signal.

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: left,
    rule,
    table.header([*Model*], [*Pairs chosen by*], [*Hedge ratio*]),
    thin,
    [M0], [Distance between prices], [Equal dollars, the classic rule],
    [M1], [Cointegration test], [Fixed at formation],
    [M2], [Cointegration test], [Rolling regression on 60 days],
    [M3], [Cointegration test], [Kalman filter],
    [M4], [Cointegration test], [Kalman filter, with a minimum speed of mean reversion],
    rule,
  ),
  caption: [The five models. Each runs with entry thresholds of 1.5, 2.0 and 2.5.],
)

*Cointegration* is tested with the Engle-Granger method in both orders, and the weaker result ranks
the pair. The *Kalman filter* lets the hedge ratio drift, with its noise estimated on the
formation year only, and trades on the forecast error made one day ahead.

*Costs* are 5 basis points for each one-way trade in each leg plus 0.5% a year for borrowed shares. The
low, double and severe scenarios use 2, 10 and 20 basis points, with borrow fees of 0.25%, 1% and 3%.
Returns are measured on committed capital, which counts pairs that sit idle.

*Checks on the code.* Automated tests confirm that later prices never change an earlier decision,
that cash and positions reconcile every day, and that the Kalman filter and the cointegration test
agree with the statsmodels library. On simulated pairs with known parameters the models find the
profit that is there. On random walks they find none before costs.

= Selection on 2013–2019

M1 looked best in 2005–2012 and lost money in 2013–2019. Only M2 still earned a clear return before
costs in the second period, and costs took nearly all of it (@models).

#figure(image("figures/models.svg", width: 100%), caption: [
  Mean monthly return before and after base costs, entry threshold 2.0. The grey line is the cost of trading.
]) <models>

The rule was to take the configuration with the best net Sharpe ratio, which was M2 with a threshold
of 2.0. The choice is weak. Its Sharpe ratio was #num(selection.net_sharpe.m2_t20), while the best of 15 trials
without any skill would be expected to reach about #num(selection.expected_best_by_luck), given how
much the 15 results differ (@trials). The deflated Sharpe ratio, the probability that the true
Sharpe ratio beats what luck alone would give the best trial, is #fixed(selection.deflated_sharpe, 3) against a target of 0.95.
As the preregistration required, the best configuration still went to the holdout.

#figure(image("figures/trials.svg", width: 100%), caption: [
  Net Sharpe ratio of all 15 configurations on 2013–2019. Labels give the model and entry threshold.
]) <trials>

= Holdout, 2020–2025

The selected strategy made a small gain that cannot be told apart from zero. Its net Sharpe ratio was
#num(numbers.holdout_sharpe.mean), with a 95% interval from #num(numbers.holdout_sharpe.low) to
#num(numbers.holdout_sharpe.high).

#figure(image("figures/cumulative.svg", width: 100%), caption: [
  Cumulative return of the selected strategy (M2, threshold 2.0). Gains are not reinvested. It was
  selected on 2013–2019, so only the shaded part is a fair test.
]) <cumulative>

#let row(label, f) = ([#label], f(m2), f(m3))
#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    rule,
    table.header([], [*Rolling OLS (M2, selected)*], [*Kalman filter (M3)*]),
    thin,
    ..row("Monthly return before costs, bps", m => bps(m.monthly_mean.gross)),
    ..row("Monthly return at low costs, bps", m => bps(m.monthly_mean.low)),
    ..row("Monthly return at base costs, bps", m => bps(m.monthly_mean.base)),
    ..row("Monthly return at double costs, bps", m => bps(m.monthly_mean.double)),
    ..row("Monthly return at severe costs, bps", m => bps(m.monthly_mean.severe)),
    thin,
    ..row("Net Sharpe ratio", m => num(m.sharpe.base)),
    ..row("Volatility, per year", m => pct(m.annual_volatility, digits: 1)),
    ..row("Maximum drawdown", m => pct(m.max_drawdown, digits: 1)),
    ..row("Worst month", m => pct(m.worst_month, digits: 1)),
    ..row("Market beta", m => num(m.market_beta)),
    thin,
    ..row("Turnover, times capital per year", m => fixed(m.annual_turnover, 0)),
    ..row("Trades", m => str(m.trades)),
    ..row("Mean holding period, sessions", m => fixed(m.mean_holding_sessions, 0)),
    ..row("Trades closed by the exit signal", m => pct(m.converged)),
    ..row("Pairs with an open trade", m => pct(m.share_of_pairs_open)),
    rule,
  ),
  caption: [The holdout run. Lines below the first block are at base costs where costs matter.],
)

M2 breaks even at #fixed(m2.break_even_cost * 10000, 1) basis points per trade, about twice the assumed cost (@costs).
The Kalman filter did worse than the simpler rolling regression, and the 95% interval of the
difference lies entirely below zero. It lost money even before costs. The filter
learns a new hedge ratio within days, so it absorbs the gap it is meant to trade. Its trades last two
sessions on average, while orders are filled a day late.

#figure(image("figures/costs.svg", width: 100%), caption: [
  Net Sharpe ratio on the holdout for different trading costs, with borrowing at 0.5% a year.
]) <costs>

Factor exposure is small. The market beta is #num(holdout.h3.mkt_rf_beta) (t = #num(holdout.h3.mkt_rf_t)), and six
factors explain #pct(holdout.h3.r_squared) of the daily variation.

= Trying to break the result

These tests were planned in advance. They change no verdict.

#let cell(period, key) = bps(robust.at(period).at(key))
#let line(label, key) = ([#label], cell("development", key), cell("validation", key), cell("holdout", key))
#figure(
  table(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    rule,
    table.header([*Net monthly return, bps*], [*2005–2012*], [*2013–2019*], [*2020–2025*]),
    thin,
    ..line("Selected strategy", "monthly_mean"),
    ..line("Traded one more day late", "one_day_later"),
    ..line("Without its best five pairs", "without_best_five_pairs"),
    ..line("Without its best month", "without_best_month"),
    thin,
    ..line("Random pairs, mean of 20 runs", "placebo_net"),
    [Random pairs, lowest and highest run],
    ..("development", "validation", "holdout").map(p => robust.at(p).placebo_net_range.map(bps).join(" to ")),
    ..line("Random pairs before costs, mean", "placebo_gross"),
    rule,
  ),
  caption: [Stress tests of the selected strategy at base costs. Removing the best pairs or the best
  month uses hindsight, so these rows show concentration and are not fair estimates.],
) <robust>

*Random pairs are hard to beat.* The study also traded pairs drawn at random from the same
industries, with the same rules. In the holdout, the selected pairs earned #cell("holdout", "monthly_mean")
bps a month, well inside the range of the 20 random runs. Random pairs were expected to lose
roughly their costs, but they earned about #cell("holdout", "placebo_gross") bps before costs. Some short-term reversal between stocks of the same industry
seems to exist, and the cointegration ranking adds little to it. Only in 2005–2012 did the
selected pairs beat all 20 random runs.

*The gain is concentrated.* Without five of its pairs, the holdout return falls to
#cell("holdout", "without_best_five_pairs") bps. The best month was March 2020.

*Crises paid, most calm years did not.* The strategy earned #bps(robust.development.years.at("2008")) bps a month in 2008,
#bps(robust.development.years.at("2009")) in 2009 and #bps(robust.holdout.years.at("2020")) in 2020. From 2013 to 2018 it
lost money in five of six years. In August 2007, when Avellaneda and Lee (2010) describe losses from funds closing positions
at the same time, it lost #pct(calc.abs(robust.august_2007.at("6_to_9_august")), digits: 1) from 6 to 9 August and ended the month up
#pct(robust.august_2007.month, digits: 1).

= Why it does not work

This section was written after the holdout run. It is exploratory.

*Cointegration did not last.* Every pair was tested again on the year after its selection
(@persistence). About #pct(numbers.persistence.holdout.selected_after) of the selected pairs passed, against
#pct(numbers.persistence.holdout.all_after) of all same-industry pairs in the holdout and
#pct(numbers.speed_bias.at(0).rejected) of simulated stocks with no link at all. The multiple-testing control gives the same warning in advance.
In #pct(numbers.periods.holdout.months_without_survivors) of the holdout months, not one of about
#fixed(numbers.periods.holdout.tested, 0) pairs survived it.

#figure(image("figures/persistence.svg", width: 100%), caption: [
  Share of pairs that reject "no cointegration" at the 5% level.
]) <persistence>

#let bias = numbers.speed_bias
*One year of data cannot measure the speed of mean reversion.* The selected pairs seemed to close
half a gap in about #fixed(252 * calc.ln(2) / numbers.periods.holdout.median_speed, 0) sessions, a median speed of
#fixed(numbers.periods.holdout.median_speed, 0) per year. The same test was applied to 4,000 simulated pairs with no
link at all. The best of them, chosen just as strictly, showed a median speed of
#fixed(bias.at(0).median_when_selected, 0). The minimum speed of 8.4 in M4 rejects none of these
false pairs, which is why M4 and M3 traded almost the same portfolio.

*The hedge ratio itself moves.* @trades shows the largest gain and the largest loss of the holdout.
Etsy and Wayfair fell apart in the crash of March 2020 and came back within three weeks. Unity
against Cadence shows the opposite. Unity lost about 60% in five months, and the
standardised gap still drifted back towards zero, because its 60-day mean followed the price down.
The signal improved while the money was lost. In the holdout,
#pct(numbers.outcomes.holdout.worst_ten_converged) of the ten worst trades were closed by the model's
own exit rules, not by the time limit. In one of them, Bristol Myers against Pfizer, the rolling hedge ratio
fell close to zero, so for weeks the "pair" was almost entirely a position in one stock.

#figure(image("figures/trades.svg", width: 100%), caption: [
  Standardised gap for the largest gain and the largest loss on the holdout, as a share of the \$1
  committed to the pair. The holding period is shaded and dashed lines mark the entry threshold.
  The gap is set to zero on days when the hedge ratio is not positive.
]) <trades>

Overall, #pct(numbers.outcomes.holdout.winners) of the holdout trades made money before costs. Trades closed by the signal
earned #pct(numbers.outcomes.holdout.gain_converged, digits: 1) on average. The others lost
#pct(calc.abs(numbers.outcomes.holdout.gain_other), digits: 1).

= A second study: can it be repaired?

The weaknesses above suggest repairs, so a second study was preregistered with three new strategies
and the same rules otherwise. R1 freezes the hedge ratio and the mean on the day a trade opens. R2 does the same
and trades every same-industry pair instead of the best 20. R3 trades each stock against
the average of the other stocks in its industry.

#let t = numbers.trials
#let repaired(label, name, last) = (
  [#label],
  bps(t.at(name).development.monthly_mean.base),
  bps(t.at(name).validation.monthly_mean.gross),
  bps(t.at(name).validation.monthly_mean.base),
  num(t.at(name).validation.sharpe.base),
  bps(t.at(name).at(last).monthly_mean.base),
)
#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    rule,
    table.header(
      [], [*2005–2012*\ net], [*2013–2019*\ before costs], [*2013–2019*\ net], [*2013–2019*\ net Sharpe], [*2020–2025*\ net, not a test],
    ),
    thin,
    ..repaired("M2, rolling OLS", "m2_t20", "holdout"),
    ..repaired("R1, frozen hedge", "r1", "seen"),
    ..repaired("R2, frozen hedge, every pair", "r2", "seen"),
    ..repaired("R3, stock against its industry", "r3", "seen"),
    rule,
  ),
  caption: [The second study, in basis points per month. R1 to R3 were designed after 2020–2025 had been
  seen, so the last column cannot test them.],
)

None of the repairs works, and by the selection rule M2 stays the best choice. Freezing the hedge halves the trading but gives up more
return than it saves. Using every pair or a whole industry leaves almost nothing before costs. The weaknesses were real,
but they were not the reason for the missing profit. No further variants were tried, because after 18
configurations the next good-looking one would most likely be luck.

= A fresh year: 2026

The strategy chosen by the second study, again M2, had one test on data that no part of this work had
used. The code was tagged and published before any 2026 price was downloaded, and run once on
2 January to 28 December 2026.

It lost #bps(calc.abs(forward.metrics.monthly_mean.base)) bps a month after costs and
#bps(calc.abs(forward.metrics.monthly_mean.gross)) before costs. The net Sharpe ratio was
#num(forward.sharpe.mean), with a 95% interval from #num(forward.sharpe.low) to
#num(forward.sharpe.high). The hypothesis of a positive return is *not supported*. One year is too short to
prove that the strategy loses money, but it gives no sign of a hidden profit either.

All 40 daily moves above 40% and the spin-offs were checked by hand before the run. They were
real, and no price was corrected.

= Limitations

- *Power.* With six years of data, the standard error of a yearly Sharpe ratio is about 0.41. A true
  Sharpe ratio of 0.5 could easily have been missed. "Not supported" does not mean "proven to be zero".
- *Survivorship.* Failed and acquired companies are missing, and these are where pairs trades can go
  most wrong. Industry labels are today's labels.
- *Execution.* Closing prices are not guaranteed fills. Daily data cannot show market impact or
  whether shares could be borrowed. Nothing here is ready to trade.
- *Scope.* The result covers the 300 most liquid US stocks, pairs within one industry and these
  rules. It says little about smaller stocks, faster trading or more refined baskets of stocks.
- *Known data.* Published studies cover part of 2020–2025, so the holdout was not perfectly unseen.
- *Same-day record.* Everything up to the 2026 test was committed within one day. For the 2020–2025
  run, only the commit order documents the sequence. The 2026 code was published on GitHub first.

= Conclusion

Simple pairs trading in liquid US stocks did not earn a reliable return after costs in 2020–2025, and lost money in 2026.
The adaptive Kalman hedge made it worse, and three planned repairs did not help. The more useful finding is the reason. Choosing the best 20
of several hundred pairs on one year of prices mostly selects luck, and the apparent speed of mean
reversion is largely an artefact of that choice. A better version would need a reason for a
pair to stay together that does not come from the same prices.

#heading(numbering: none)[References]
#set text(size: 9pt)
#set par(justify: false, spacing: 0.7em)

Avellaneda, M. and Lee, J.-H. (2010). Statistical arbitrage in the US equities market. _Quantitative Finance_ 10(7).

Bailey, D. and López de Prado, M. (2014). The deflated Sharpe ratio. _Journal of Portfolio Management_ 40(5).

Do, B. and Faff, R. (2012). Are pairs trading profits robust to trading costs? _Journal of Financial Research_ 35(2).

Gatev, E., Goetzmann, W. and Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage rule. _Review of Financial Studies_ 19(3).

Politis, D. and White, H. (2004). Automatic block-length selection for the dependent bootstrap. _Econometric Reviews_ 23(1).

Rad, H., Low, R. K. Y. and Faff, R. (2016). The profitability of pairs trading strategies. _Quantitative Finance_ 16(10).

Factor returns: Kenneth R. French data library. Prices: Yahoo Finance, through yfinance.
