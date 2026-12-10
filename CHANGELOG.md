# Changelog & Cross-Agent Handoff Log

Notable changes and verification results are recorded here.

## [1.9.1] - 2026-12-10

- Add a personal paper trading desk, candlestick charts, and order previews.
- Add point-in-time historical replay, risk cards, company filings, Event Watch, Event Briefs, and startup diagnostics.
- Keep the newest eligible intraday quote during transient Yahoo failures and clarify disabled order buttons.
- Refresh the offline Windows demo with synthetic prices and a temporary session ledger.

## [1.4.1] - 2026-12-03

- Prepared the public source with an example watchlist and credential placeholders.
- Added a portable Windows x64 offline dashboard. It generates a synthetic paper account in a temporary directory for each session.
- The source setup supports collection of public market data and optional user-configured AI providers for paper trading.

See the [version notes](Versions/1.4.1/README.md) for verification and build commands.

## [1.4.0] - 2026-12-02

### Added

- Hourly prices recover in bounded date windows after an outage. Failed windows can retry after the latest price advances. Exact missing maturity prices support settlement of existing 1h, 1d, and 5d contracts.
- Startup and Windows resume checks share the normal collection and forecast worker. The default live dashboard exposes the current user's sign-in toggle and background health. The `--background` launcher runs through the project virtual environment's `pythonw.exe`.
- The English Paper Trading Desk persists per-model cash, positions, average cost, equity checkpoints, and fills. Model Arena compares accounts funded from a common epoch alongside SPY and the fixed equal-weight basket. The blotter links fills to their original evidence.

### Changed

- Paper positions carry across bars. Eligible 1h signals rebalance target deltas in fractional shares with five basis points of slippage per side and a two-percentage-point minimum position adjustment. Exit and cash targets can fully close a position. Missing prices carry the last mark while recovery bars support valuation and grading.
- Paper signal thresholds now fit the adaptive volatility model's probability range. A directional long or exit requires the leading Up or Down class to reach 38% with an eight-point lead over the opposite direction.
- Starting a new account creates a new epoch with fresh capital for every model. Previous fills and forecast calibration remain in SQLite.

### Verified

- Passed 74 offline unit tests, the CLI demo, dependency and JavaScript checks. Tests include long-gap requests, exact maturity recovery, Windows resume and registration mocks, fractional accounting, reset isolation, and local API permissions.
- The Windows sample launcher served the health, scoreboard, and portfolio endpoints. Its 41 simulated fills included trace links. Reset changed the initial cash and preserved calibration. Headless Edge verified model selection, linked traces, and the reset form at 1440, 390, and 320 px.
- A copied legacy ledger served through `pythonw.exe` with the scheduler running. The matching launcher reused that service and the live database SHA-256 matched across verification.

### Follow-up

- Validate the user's next Windows sign-in and physical sleep/resume with the startup switch enabled. Observe a live catch-up once Yahoo can serve the requested history and review the first new paper fills.

## [1.3.0] - 2026-12-02

### Added

- Added ordinal RPS, clipped log loss, matched Brier and RPS skill, per-class Murphy terms, fixed-seed 95% bootstrap intervals, and 80% coverage with P10/P90 pinball loss. The scoreboard shows each recorded model against climatology and persistence. Horizon, symbol, and reference-time summaries flag samples below 30.
- Paper equity reports annualized Sharpe, maximum drawdown, cumulative turnover, and hit rate. `PAPER_TRIM` resolves to zero target weight for new and historical records.

### Changed

- Replaced confidence-weighted drift classification with a log-linear pool of the locally computed role probabilities. Role weights warm up for 50 scored forecasts and use reciprocal rolling RPS over up to 200 settlements per model and horizon. Only outcomes settled strictly before the frozen evidence cutoff qualify.
- Added opt-in temperature scaling after 200 settled raw pools per model and horizon. Forecast traces retain the role weights, unscaled probabilities, and fitted temperature and cutoff when applicable.

### Verified

- Passed all 59 unit tests, the CLI demo, the dependency check, and JavaScript syntax. Tests include hand-calculated scores, matching and sample flags, weighting and temperature warm-up, cutoff boundary cases, and paper replay.
- The Windows launcher served `/api/scoreboard` on a fresh offline sample. It reported 150 graded 1h rules forecasts. A stubbed Gemini model appeared separately and matched both baselines in all three horizons.
- Headless Edge verified the English scorecards, reliability bin counts and keyboard navigation, model and horizon controls, and comparison table at 1440, 390, and 320 px.
- On a copy of the existing ledger, the scoreboard and CLI report read 10 settled 1h rules forecasts and flagged the small sample. The original database SHA-256 matched before and after verification.

### Follow-up

- Collect prospectively matched rules, baseline, and cloud forecasts. Reassess skill and coverage after at least 30 matched grades per group. Verify live weights after 50 eligible settlements and any enabled temperature fit after 200 raw pool grades.

## [1.2.1] - 2026-12-02

### Changed

- Added a shared cloud prompt with three role mandates, Eastern Time forecast timestamps, horizon flat bands and volatilities, and cutoff-filtered climatology. The event field reads `none`.
- Serialized headlines and prior theses as quoted JSON. The approved `DebateReply` contract returns only `z`, `thesis`, and `citations` for each horizon. AlphaPulse computes the three class probabilities and the 10th and 90th return percentiles locally. The forecast validator enforces the 60-word thesis limit and one to eight evidence IDs per view.

### Verified

- Passed all 47 unit tests, the CLI demo, the dependency check, and the Windows sample launcher's HTTP health checks. Stubbed provider replies entered the ledger for all three horizons. Prompt tests covered time and horizon fields, baseline warm-up, late evidence, and an injected headline.
- A live `--tick-now` against an isolated ledger copy ran outside the forecast window and hit DNS timeouts during collection. The separate Gemini connection attempt timed out. Automatic review denied the network escalation for the historical replay because it would send archived evidence to Gemini.
- After explicit approval, replayed one AAPL sample frozen at 12:35:43 ET on December 1. AlphaPulse made three successful Gemini requests in a 6.332-second validation run. All nine views passed schema and citation validation and contained English theses with no CJK characters. The 1h, 1d, and 5d rows were confirmed in the temporary ledger before deletion. The live ledger hash matched before and after.

### Follow-up

- Confirm the full collection and authenticated issuance flow during an eligible live forecast window with working network access.

## [1.2.0] - 2026-12-02

### Added

- Replaced heuristic rules and provider-supplied probabilities with locally computed Student-t probabilities, shrinkage of role drift, confidence weighting, adaptive flat bands, and central 80% return intervals. `band_mode` can restore the previous fixed thresholds.
- Added `climatology` and `persistence` to the same forecast, settlement, and calibration workflow. Climatology looks up only outcomes known by the frozen cutoff and counts each rules contract once.

### Fixed

- Grouped VWAP by New York session date, excluded close-to-open jumps from intraday ATR and volatility, and exposed the opening gap separately. Normalized short bars to hourly variance and switched RSI14 to Wilder smoothing.
- Used XNYS bar durations and session openings for forecast variance. The post-close 1h forecast spans an overnight gap and the next opening bar. Bull, bear, and quant rules now use distinct inputs.

### Verified

- Passed 45 unit tests, the CLI demo, the dependency check, and the JavaScript syntax check. The root launcher served a fresh isolated sample database. Headless Edge verified model switching, 80% interval labels, flat bands, and both baseline traces.
- Replayed 10 settled 1h forecasts from two frozen cutoffs in a disposable SQLite copy. Mean Brier was 0.718708 for 1.1.0 and 0.720110 for 1.2.0 under the same fixed bands. With adaptive labels, the original probabilities scored 0.721383 and the new model scored 0.704592. Climatology scored 0.666667 and persistence scored 0.575000. One outcome changed class, and the live ledger's SHA-256 matched before and after replay.

### Follow-up

- Compare calibration and 80% interval coverage prospectively after more 1h outcomes and the first settled 1d and 5d outcomes. Verify the new drift schema with authenticated cloud providers when credentials are available.

## [1.1.0] - 2026-12-02

### Added
- Localized the dashboard, CLI, configuration errors, sample data, and new rule forecasts in US English. Cloud models now request concise US-English financial prose.
- Added the XNYS market clock with Eastern and browser-local times, a phase countdown, an early-close or holiday banner, today's bars, and the next three calendar exceptions.

### Changed
- Automatic refreshes now run five minutes after each regular-session bar closes, including the shorter final bar and early-close sessions. They skip holidays and weekends and follow New York daylight saving time. Existing interval settings are ignored.
- Dashboard timestamps use Eastern Time with local-time tooltips. Original stored forecasts and third-party headlines retain their captured text.

### Verified
- All 34 unit tests passed, including market phases, the final half-hour bar, Christmas Eve and Christmas Day, the 2027 spring DST change, and scheduled run times.
- The CLI demo, dependency check, JavaScript syntax check, and CJK source scan passed.
- The root sample launcher served the homepage, `/health`, and `/api/market-clock` with HTTP 200 on an available loopback port. Headless Edge rendered the market phase, dual clock, local-time tooltip, and English forecast trace.

### Follow-up
- Repeat a full scheduled refresh against live providers and verify authenticated optional providers with approved credentials.

## [1.0.1] - 2026-12-02

### Fixed
- The Windows launcher now waits for the loopback health response before opening the browser. Repeated default launches reuse the matching running instance. An occupied port and an invalid configuration produce readable errors.
- A fresh live database starts an initial refresh. Yahoo hourly quote transport failures and legacy RSS failures can use alternate Yahoo sources. The dashboard distinguishes partial and unavailable updates from successful refreshes.
- Added a real cache-only refresh for grading and rules. The default live dashboard uses only collected or computed values. A malformed or unsafe local watchlist returns a recoverable error.

### Verified
- All 23 unit tests, both launcher demos, the dependency check and JavaScript syntax passed.
- Windows started the root launcher from outside the workspace. The default browser requested the homepage and assets, and a second invocation reused the service.
- Actual HTTP and Edge checks verified watchlist changes, refresh, timeline and horizon controls, and configuration recovery at 320–1920 px. An isolated online refresh obtained six of seven requested price histories and 241 new articles across Google News RSS and Yahoo Finance News. A separate cache-only run with external networking blocked produced three forecasts from previously collected prices.
- A fresh database sent its first HTTP-backed collection automatically and showed explicit empty states before receiving data. In a narrow viewport, the table keeps the remove control visible and labels the horizontal scroll region.
- The scoreboard's three equity series matched independently calculated values using real OHLC bars and isolated hypothetical orders. A separate localhost listener also confirmed that the launcher rejects unrelated services occupying its port.
- The native service's 01:35 Beijing-time refresh collected all six requested price histories, stored 123 new articles and issued 15 forecasts. It settled the five previously published 1h forecasts using their exact 01:30 close. Independent recalculation matched every recorded Brier score, with a mean of 0.7007698. Edge displayed the rounded score and the observed close on the live dashboard.

### Follow-up
- Authenticated Finnhub, Gemini and OpenAI checks still require access to those providers. Their credentials are optional for the default keyless mode.
- The live 1d and 5d forecasts and the first complete portfolio execution bar were still pending at this handoff.

## [1.0.0] - 2026-12-02

### Added
- Shipped a Chinese dark-mode FastAPI dashboard with model and horizon filters, watchlist editing, manual refresh, timestamped forecast evidence, equity charts and Brier reliability plots.
- The Windows launcher opens the loopback dashboard by default. The scheduled worker and manual refresh share the same refresh pipeline.
- Added an isolated offline sample mode and separate default command-line demo database. Extended the simulated equity replay to stop at missing exchange-calendar-aligned bars.

### Verified
- All 19 unit tests passed. Both demo entry points, the dependency check and the bare-launcher health check passed.
- Headless Edge verified the desktop and 390 px layouts, three equity curves, calibration, timeline and horizon switching, watchlist add and remove, and manual refresh. The offline run contained 360 graded forecasts and 59 aligned equity points.
- The real keyless run captured bars for all six symbols, stored 272 Google RSS articles, and issued 15 rules forecasts. Yahoo RSS timed out on the test network.

### Follow-up
- The real forecast batch was pending at verification time. Exact maturity and automatic grading were verified with known inputs. Finnhub, OpenAI and Gemini credentials were unavailable for authenticated verification.

## [0.4.0] - 2026-12-02

### Added
- Full refreshes now fetch missing due prices and automatically settle exact maturity bars, including symbols removed from the watchlist.
- Added grouped Brier scores, reliability bins and direction accuracy, plus paper equity replay against the initial equal-weight basket and SPY.
- Added `--grade-now` and `--report` and bounded concurrent public data collection.

### Verified
- All 14 tests passed, including exact maturity, replay timing, slippage and automatic grading for a removed ticker. Both demo entry points passed.
- Launcher grading and reporting read the 15 actual rule forecasts. Their due bars had not yet been captured at the test time.

### Next
- Add the local Chinese dashboard and end-to-end service startup in 1.0.0.

## [0.3.0] - 2026-12-02

### Added
- Added bull, bear and quant roles, an offline rule model, a deterministic probability judge, and optional Gemini and OpenAI structured providers.
- Published atomic 1h, 1d and 5d contracts with realized-price targets, return bands and as-of evidence links. Added an hourly APScheduler service.

### Verified
- All 11 tests passed. Both demo entry points passed. The Windows launcher produced 15 rule forecasts from the actual cached market and RSS snapshot, with no model keys.
- Cloud request paths were tested with local validation and a simulated provider failure. Authenticated requests were unavailable without keys.

### Next
- Add exact-close outcome backfill, calibration, and paper equity curves in 0.4.0.

## [0.2.0] - 2026-12-02

### Added
- Collected completed hourly OHLCV bars from Yahoo Finance and calculated price change, volume ratio, session VWAP gap, RSI and ATR.
- Ingested keyless Yahoo Finance and Google News RSS and optional Finnhub company news. SQLite deduplicates articles and preserves first receipt times and canonical source links.
- Added `Launch-AlphaPulse.cmd --collect-now` and a regular-session calendar covering U.S. holidays and early closes.

### Verified
- Project `.venv` dependency check and all 7 unit tests passed. Both `run.py --demo-tick` and `Launch-AlphaPulse.cmd --demo-tick` ran successfully.
- A live keyless launcher run received bars for all 6 symbols and 247 Google RSS articles. Yahoo RSS timed out on the test network.

### Next
- Add structured role opinions, model providers and hourly scheduling in 0.3.0.

## [0.1.0] - 2026-12-02

### Added
- Initialized the project layout and a Python 3.13 virtual environment.
- Added hard paper-trading safety guard (`PAPER_TRADING_ONLY = True` and `assert_paper_only()`).
- Implemented core domain models (`WatchlistItem`, `EvidenceItem`, `AgentOpinion`, `HourlyForecast`) in `src/alphapulse/models.py`.
- Implemented standalone consensus math, virtual allocation mapping, and 3-class Brier calibration scoring in `src/alphapulse/engine.py`.
- Implemented SQLite persistence store (`src/alphapulse/storage.py`) and end-to-end demo hourly tick (`src/alphapulse/pipeline.py`).
- Created root entry points (`run.py`, `Launch-AlphaPulse.cmd`), default 5-stock watchlist (`config/watchlist.json`), unit tests (`tests/test_core.py`), `AGENTS.md`, `Docs/ARCHITECTURE.md`, and full-vision `README.md`.

### Verified
- Verified `.venv\Scripts\python.exe -m unittest discover -s tests -v` passes all core unit tests.
- Verified `.venv\Scripts\python.exe run.py --demo-tick` and `Launch-AlphaPulse.cmd` execute cleanly from project root.

### Next Steps (v0.2.0 Target)
1. Install `requirements.txt` packages inside `.venv`.
2. Build `src/alphapulse/collectors/` (`yfinance` hourly OHLCV + volume anomaly detector + RSS/Finnhub news fetcher with deduplication and UTC point-in-time timestamps).
3. Add CLI subcommand `--collect-now` and unit tests with mocked HTTP/market fixtures.
