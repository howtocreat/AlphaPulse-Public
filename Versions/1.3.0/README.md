# AlphaPulse 1.3.0

Released December 2, 2026.

## Changes

- Each role's local probability vector feeds a log-linear pool. Role weights are uniform until 50 scored forecasts per role and then use the latest 200 eligible settlements for each model and horizon.
- Setting `temperature_scaling` to `true` enables fitting after 200 settled raw pools per model and horizon. Both training paths use outcomes settled strictly before the frozen evidence cutoff. Forecast records store the raw pool, role weights, and any fitted temperature and cutoff.
- The English dashboard shows RPS, climatology-relative Brier skill with a 95% CI, 80% coverage, reliability-bin counts, and separate model comparisons. The API also provides log loss, RPS skill, per-class Murphy terms, interval pinball loss, and symbol and session-time breakdowns.
- Paper reporting adds annualized Sharpe, drawdown, two-sided turnover, and hit rate. `PAPER_TRIM` maps to a zero target weight.

## Verification

- Passed `.venv\Scripts\python.exe -m unittest discover -s tests -v` with 59 tests and `.venv\Scripts\python.exe run.py --demo-tick`. The dependency and JavaScript syntax checks passed.
- The root Windows launcher served `/health` and `/api/scoreboard` on an isolated sample database. The offline rules sample had 150 graded 1h forecasts. Stubbed Gemini forecasts were scored and matched with climatology and persistence at 1h, 1d, and 5d.
- Headless Edge verified the scorecards, reliability-bin interaction, cloud comparison row, and model and horizon filters at 1440, 390, and 320 px. The comparison table scrolls within its panel on narrow screens.
- A copy of the existing database migrated and passed the scoreboard and CLI report checks. It held 10 settled 1h rules forecasts and no cloud forecasts. The live database hash matched before and after verification.

## Follow-up

Accumulate live, prospectively matched forecasts and inspect calibration when each comparison reaches 30 settled pairs. Review live roll-forward behavior once the 50- and 200-sample training thresholds are reached. See the [project README](../../README.md) for launch, scoring definitions, and configuration.
