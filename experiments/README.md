# Experiments

| File | Content |
|---|---|
| `trials.jsonl` | One line for every configuration run: settings, period, commit, data checksum and metrics. Lines are only added, never edited |
| `m0-development.md` | The distance baseline on 2005–2012, and why it falls short of published results |
| `selection.json`, `selection.md` | The choice made on 2013–2019, written before the holdout run |
| `holdout.json` | The single run on 2020–2025 from the tag `holdout-freeze`, as the program wrote it |
| `robustness.json` | The planned stress tests |

The code after the tag adds the report, its figures and one exploratory analysis. The backtester,
models and settings are unchanged since then: `git diff holdout-freeze -- src/statarb/backtest.py`
prints nothing.
