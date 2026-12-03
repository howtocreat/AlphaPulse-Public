# AlphaPulse Technical Architecture

## Market clock and refresh scheduling

`market_time.py` wraps the XNYS exchange calendar. `MarketCalendar.status(at)` takes a timezone-aware timestamp and computes a snapshot without consulting the system clock or external services. The snapshot includes the New York session date, phase, regular open and close, next transition, next regular open, today's bar intervals, and the next three holidays or early closes. Instants that describe market events carry both Eastern and UTC ISO 8601 representations. The countdown uses elapsed UTC seconds across daylight saving transitions.

`scheduler.py` uses an APScheduler trigger in `America/New_York` with a five-minute offset from each regular bar close. Normal closes produce six hourly runs and a final 16:05 ET run. An early close at 13:00 ET produces a final 13:05 ET run. A 30-second monitor compares the latest expected completed bar with the SQLite benchmark watermark. Startup checks use the current close, and later checks allow the scheduled five-minute collection offset. The monitor compares Windows uptime with unbiased interrupt time to detect resume, including during closed markets. A delayed heartbeat is the fallback when the Windows counter is unavailable. Catch-up and regular scheduling coalesce requests through the same single refresh path, alongside the local dashboard's manual refresh worker.

`GET /api/market-clock` wraps the snapshot and includes the active scheduler's next run as UTC, or null in sample and manual-only modes. The frontend renders ET and browser-local time with US English formatters. It periodically resynchronizes with the server and uses the browser's monotonic clock to update the countdown between requests. Extended-hours phases describe the market clock. The analytics continue to use completed regular-session bars.

## Evidence and prediction

1. Full refreshes collect yfinance prices, Yahoo Finance and Google News headlines, and optional Finnhub company news. Yahoo price transport and RSS failures can use their respective keyless alternatives. The store records first receipt times in UTC and deduplicates articles by canonical URL or normalized headline per symbol. Price batches include the configured watchlist and benchmark, the active season's holdings and basket, and symbols with forecasts ready for grading.
2. `YahooMarket.history` reads the latest stored close for each symbol. Gaps beyond the normal month use UTC date windows of at most 60 days inside the 730-day retention period. Older missing maturity bars get exact recovery windows. The price batch and failed-window retry records commit together. Historical bars keep their actual ingestion timestamp and are distinguished from timely execution quotes.
3. The forecaster freezes an evidence cutoff before asking any role for a prediction. Market bars and headlines must have event and capture times at or before that cutoff. Missing current bars, late model replies, and expired forecast windows prevent publication. Catch-up grades the existing ledger and invokes the forecaster once at the current time.
4. The approved `DebateReply` contract defines `z`, `thesis`, and `citations` as the three fields for each horizon. `z` is a drift signal in [-1, 1]. Gemini and OpenAI use the same schema and are evaluated under their own model names. Built-in bull rules use positive headlines and relative return over up to five completed sessions preceding the reference session. Bear rules use negative headlines, drawdown, and hourly volatility. Quant rules use intraday momentum, VWAP distance, and Wilder RSI. `prompts.py` renders the cloud role mandate and forecast-time context in Eastern Time. Headlines and preceding theses travel as quoted JSON values. The prompt and climatology baseline use the same frozen per-horizon rates.
5. `volatility.py` estimates hourly and overnight variance separately from point-in-time bars. A 30-minute return is multiplied by `sqrt(2)` before the hourly EWMA update. Horizon variance sums each regular bar's elapsed hours times its variance multiplier and adds an overnight variance term at each intervening session opening. Each role's Student-t distribution supplies its probabilities locally. `engine.py` pools those probability vectors geometrically. The weighted drift centers the separate Student-t return interval.
6. Rolling role weights use the latest 200 eligible settlements for the same model and horizon across symbols, ordered by settlement time. Each role needs 50 local scores before weights move away from uniform. Temperature scaling fits one parameter per model and horizon on at least 200 previously settled raw pool vectors. Both training queries require an explicit settlement strictly earlier than the frozen evidence cutoff. Forecast details retain the weights, raw pool, optional temperature, and fit cutoff. The three horizons for each symbol, model, and reference bar commit atomically.
7. Climatology and persistence use the same forecast contracts with their own model names and probability vectors. A climatology sample is a settled rules contract for the same symbol and horizon. Its settlement timestamp controls availability. Legacy grades use the target bar's first receipt as the earliest availability timestamp. Cached refreshes grade and forecast using stored data, deterministic rules, and both baselines.

## Grading and paper equity

The grader in `reporting.py` matches exact maturity timestamps and applies each persisted flat band. It stores the observed price, direction class, multiclass Brier score, and settlement cutoff. Updates are idempotent. Missing maturity bars leave predictions pending.

`evaluation.py` supplies pure scoring, reliability, interval, and paper performance calculations. `reporting.py` groups ledger rows by model and horizon, with symbol and XNYS reference-time breakdowns. It pairs each separate model with climatology and persistence when symbol, reference, reference price, maturity, flat band, and outcome agree within a horizon. The scoreboard returns full-sample scores and skill scores with their paired counts. Ten equal-width reliability bins feed the one-vs-rest Murphy terms, with a residual reported for the effect of binning. Bootstrap intervals use 1,000 deterministic forecast resamples, drawing model and baseline together for paired Brier skill.

## Persisted paper ledger

`paper_epochs` holds shared starting cash, a benchmark, and a fixed basket. Each participating model has its own row in `paper_accounts` and its own `paper_fills`, keyed by epoch and forecast. `paper_ledger.py` supplies exact XNYS openings and eligible 1h signals to the pure accounting in `portfolio.py`. One SQLite transaction advances the latest processed bar and writes its fills. An epoch reset uses the current epoch ID to reject stale submissions and writes a new row.

Opening equity uses eligible opening prices and earlier known marks. A symbol keeps its prior holdings when no new target arrives. Sells fund new buys, fractional quantities are cash-capped, and cost basis moves with average cost. The ledger preserves the scheduled fill time and the source price receipt time. Completion bars classified as historical recovery are used for valuation and grading. The next price batch advances through intervening regular bars with carried marks wherever quotes are missing. Each comparison sleeve begins with the epoch's cash and enters at its first available opening.

SQLite uses independent live and sample dataset markers. Original command-line demo forecasts lack live forecast metadata and are excluded from the forward-testing queries. Historical forecasts and third-party headlines retain the language captured at the time.

## Local service

`run.py` and `Launch-AlphaPulse.cmd` are the Windows entry points. The launcher reserves a loopback socket and verifies the versioned `GET /health` response against the database and configuration identity before using a running instance. `--background` launches the same loopback service through the project's `pythonw.exe`. Status goes to the rotating `Logs/alphapulse-background.log`. `startup.py` reads and updates only the AlphaPulse value beneath the current user's `Run` key, using resolved executable and script paths. The default live app exposes the toggle, with sample and custom instances disabled.

`GET /api/scoreboard` returns calibration and the selected model's paper account. `GET /api/portfolio` exposes the account, holdings, attribution, arena, and recent blotter. A blotter trace resolves the stored forecast ID. `POST /api/portfolio/reset` and both `/api/startup` operations require the local request header and origin checks.

Watchlist edits use atomic JSON replacement. Browser mutations require approved loopback host and origin checks. An invalid watchlist returns a recoverable 503 for dependent requests while the health and market-clock endpoints remain available. The paper-only guard runs when loading user configuration and before prediction, grading, and paper equity workflows.

## Integration references

- [yfinance price history](https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html)
- [Finnhub Company News API](https://github.com/Finnhub-Stock-API/finnhub-go/blob/master/api/openapi.yaml)
- [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Gemini structured outputs](https://ai.google.dev/gemini-api/docs/structured-output)
- [APScheduler 3.x guide](https://apscheduler.readthedocs.io/en/3.x/userguide.html)
- [Windows Run registry keys](https://learn.microsoft.com/en-us/windows/win32/setupapi/run-and-runonce-registry-keys)
- [Windows interrupt-time counters](https://learn.microsoft.com/en-us/windows/win32/sysinfo/interrupt-time)
