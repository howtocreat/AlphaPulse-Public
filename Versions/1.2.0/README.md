# AlphaPulse 1.2.0

Released December 2, 2026. Git tag `v1.1.0` contains the previous release.

## Changes

- Forecasts use intraday and overnight EWMA volatility, XNYS session exposure, and a Student-t distribution with four degrees of freedom. The dashboard shows the forecast's flat band and 80% interval. Fixed bands are available in the watchlist configuration.
- Bull, bear, and quant use distinct rule inputs. Optional cloud providers return bounded drift signals and citations, and AlphaPulse derives their probabilities locally.
- Climatology and persistence are independent models in the dashboard, ledger, and scoreboard. Existing grades remain readable. New settlements record a cutoff timestamp for point-in-time climatology.

## Verification

- Passed `.venv\Scripts\python.exe -m unittest discover -s tests -v` with 45 tests and `.venv\Scripts\python.exe run.py --demo-tick`. The Python dependency and JavaScript syntax checks passed.
- `Launch-AlphaPulse.cmd --sample` served the homepage, `/health`, and `/api/market-clock` on loopback using a temporary sample ledger. Headless Edge rendered the 80% prediction interval, the flat band, and both baseline traces. Each baseline provided scoreboard data for all three horizons.

## Ledger replay

Replayed 10 settled 1h rules forecasts for five symbols and two evidence cutoffs on December 1, 2026 ET. Each replay used the original cutoff, reference price, and maturity, with only bars and articles available by that cutoff. The SQLite backup was disposable and the live database hash matched before and after. There were no settled 1d or 5d contracts in the replay sample.

- **Original fixed labels** · v1.1.0 **0.718708**, v1.2.0 **0.720110**.
- **Adaptive labels** · original probabilities **0.721383**, v1.2.0 **0.704592**, climatology **0.666667**, persistence **0.575000**.

Lower Brier scores are better. One outcome moved from Down to Flat under adaptive bands, and climatology remained in its uniform warm-up. Ten contracts from two cutoffs are too few to establish a lasting calibration improvement. An unclamped adaptive band keeps directional probabilities below 50% with the specified drift shrinkage. Those forecasts consequently stay below the existing long-entry probability threshold.

## Follow-up

Track prospective Brier and interval coverage as more outcomes settle. Authenticated Gemini and OpenAI verification is pending. See the [project README](../../README.md) for startup and configuration.
