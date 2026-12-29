# Experiments

| File | Content |
|---|---|
| `trials.jsonl` | One line for every configuration run: settings, period, commit, data checksum and metrics. Lines are only added, never edited |
| `m0-development.md` | The distance baseline on 2005–2012, and why it falls short of published results |
| `selection.json`, `selection.md` | The choice made on 2013–2019, written before the holdout run |
| `holdout.json` | The single run on 2020–2025 from the tag `holdout-freeze`, as the program wrote it |
| `selection-2.json`, `selection-2.md` | The second study: three repaired strategies |
| `forward-2026.json` | The single run on 2026 from the tag `forward-freeze` |
| `robustness.json` | The planned stress tests |

In the log, the period `seen` is 2020–2025 again, for strategies designed after the holdout run. It is
not a test. The backtester was extended for the second study; rerunning M1 and M2 on 2013–2019 gives
exactly the same daily results as before.
