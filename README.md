# AlphaPulse Market Observatory

**Version 1.9.1** · **Python 3.13** · **Paper trading only**

AlphaPulse tracks hourly U.S. stock prices, volume, and news for a watchlist and benchmark. Its volatility model converts bull, bear, and quant drift signals into per-role Up / Flat / Down probabilities and combines them in a log-linear pool. The dashboard grades the pooled forecasts at the next regular-session bar close, next trading-day close, and fifth trading-day close. The Paper Trading Desk keeps separate simulated accounts for rules and each recorded forecast provider, with returns alongside an equal-weight basket and SPY.

## Try the offline demo on Windows

1. Download the [v1.9.1 Windows x64 demo ZIP](https://github.com/howtocreat/AlphaPulse-Public/releases/download/v1.9.1/AlphaPulse-1.9.1-Windows-x64-Demo.zip).
2. Extract the entire ZIP and double-click `AlphaPulse-Demo.exe`.
3. In the browser, explore **My Trading Desk**, try a simulated order, or inspect forecasts and calibration. Close the demo console when you finish.

The demo includes the Python runtime and uses synthetic prices, headlines, and paper trades. It works offline without accounts or API keys. Each launch starts a fresh session.

## Offline demo screenshots

The offline demo uses synthetic market data and a simulated paper account.

![Candlestick chart and a five-share paper order preview](Docs/screenshots/alpha-paper-trading.webp)

![Paper returns and forecast probability calibration](Docs/screenshots/alpha-forecast-calibration.webp)

## Run from source

Install Python 3.13. Run these commands from the project root in PowerShell. The launcher opens the dashboard at [127.0.0.1:8765](http://127.0.0.1:8765) and reuses a matching running instance.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Launch-AlphaPulse.cmd
```

- **Market clock** shows the U.S. market phase, the countdown to the next phase, Eastern Time, and your browser's local time. Dates and times use US English formatting. Dashboard timestamps show Eastern Time first and offer local-time tooltips. The Trading Hours panel lists today's bars, the next three calendar exceptions, and the scheduler's Next run in Eastern Time.
- **Refresh Now** collects prices, news, SEC filings and earnings schedules, grades matured forecasts, and publishes eligible forecasts. **Cached Only** uses collected data to run the built-in rules and both baselines offline. Available results are retained during partial outages.
- **Run at Windows Startup (Background)** in the default live dashboard registers AlphaPulse for the current Windows user's sign-in. The setting uses the project's `.venv\Scripts\pythonw.exe`, opens no console or browser at sign-in, and needs no administrator access. The service indicator shows whether the current instance runs in the background and whether the scheduler is active. Double-click the regular launcher to open a matching running instance. Turning the switch off removes the sign-in entry. Sample mode disables the switch.
- **My Trading Desk** combines a candlestick chart, a personal paper account, and a Next-Day Risk Card. Choose a stock and enter shares or a dollar amount to see an order preview. The live source build requires a recent regular-session quote for Market orders.
- **Paper Trading Desk** shows account equity, cash, market value, P&L, alpha, Sharpe, drawdown, and win rate. Select a model in **Model Arena** or the main model menu. Open a blotter row's **View Forecast** button for the original role theses and source citations.
- **Watchlist** accepts U.S. stock symbols and saves edits to `data/alphapulse.watchlist.json`. The defaults come from `config/watchlist.json`. With `--config PATH`, edits are saved to that file.
- **Forecast Trace** shows class probabilities, role weights, any fitted temperature, the forecast-time flat band, the central 80% return interval, evidence citations, and maturity timestamps. Baselines show the neutral 80% volatility reference interval.
- **Returns & Calibration** shows Brier, RPS, climatology-relative Brier skill and interval coverage for the selected model and horizon. Hover over a reliability dot or use the arrow keys to read its sample count. **Model Comparison** shows the baselines and each recorded cloud model with matched sample counts. Expand the breakdowns for symbol and time of day.

For an offline example alongside the live dashboard, run `.\Launch-AlphaPulse.cmd --sample --port 18765 --open-browser`. Sample prices, news, forecasts, and demonstration paper targets are synthetic and use `data/alphapulse.sample.db` by default. Supply `--db PATH` with an unused path to generate the full demo, including its trade history. Set the port with `--port` or `ALPHAPULSE_PORT`. Loopback endpoints include `GET /health`, `GET /api/market-clock`, `GET /api/scoreboard?model=rules&horizon=1h`, and `GET /api/portfolio?model=rules`.

The source build also includes local diagnostics (`python run.py --doctor`) and an independent point-in-time replay ledger. Create your own replay data before running experiments. The download includes no observed market ledger or fitted results.

## Market hours and scheduling

The XNYS calendar supplies trading dates, holidays, and early closes. On a standard session, the clock shows pre-market from 04:00 to 09:30 ET, regular trading from 09:30 to 16:00 ET, and after-hours from 16:00 to 20:00 ET. On early-close days, after-hours starts at the calendar's regular close. The last bar can be shorter than one hour.

Automatic refreshes run five minutes after each regular-session bar closes. Normal runs are at **10:35 through 15:35 ET** and **16:05 ET**. A 13:00 ET early close ends the schedule at **13:05 ET**. On startup, a stale or empty benchmark price ledger triggers a full refresh. A 30-second monitor detects Windows sleep or hibernation and checks for overdue regular-session bars while the process runs. Catch-up shares the scheduled refresh worker and waits five minutes before retrying stale data. The schedule follows New York daylight saving time and skips non-session days for its regular runs. Use `--no-schedule` for manual refresh only.

## Data and optional providers

No API keys are required for built-in rules. Yahoo Finance prices come through yfinance, with an alternate Yahoo chart endpoint for connection failures. New symbols start with one month of hourly history. For a longer outage, AlphaPulse requests dated windows of up to 60 days within Yahoo's 730-day hourly retention. Failed windows can retry after newer bars arrive, and missing exact maturity bars get their own recovery windows when needed. The ledger keeps the actual first receipt time. Recovery supports chart continuity and exact grading of previously issued forecasts. New forecasts use the current eligible forecast window.

Company news comes from Yahoo Finance and Google News RSS, with a keyless Yahoo company news fallback. The ledger deduplicates news by normalized link or headline per symbol. Upstream delays and rate limits can affect availability.

To enable an optional provider, use `.env.example` to add the applicable settings to `.env`.

- `FINNHUB_API_KEY` enables Finnhub company news.
- `GEMINI_API_KEY` and `ALPHAPULSE_GEMINI_MODEL` enable Gemini forecasts.
- `OPENAI_API_KEY` and `ALPHAPULSE_OPENAI_MODEL` enable OpenAI forecasts.

Cloud forecasts are stored and scored separately from built-in rules. Enabling a cloud provider sends selected public headlines, indicators, and preceding role opinions to that provider and consumes API quota. The prompt adds Eastern Time reference, cutoff, and maturity timestamps, plus forecast-time flat bands, volatility, and climatology for each horizon. The provider returns drift, a thesis of up to 60 words, and evidence IDs. AlphaPulse computes the class probabilities, confidence, and the 10th and 90th percentiles locally. Existing forecast records and publisher headlines retain their original text.

## Volatility model and baselines

- VWAP resets by New York session date. ATR and hourly volatility exclude overnight price gaps. The first bar shows `gap_pct` when the preceding session close is available. RSI14 uses Wilder smoothing.
- The model estimates hourly variance with a 0.94 EWMA of up to 100 intraday log returns, with Garman–Klass as the fallback. Short bars are normalized to an hourly basis. A separate EWMA uses observed close-to-open gaps from the last 20 session openings. XNYS bar durations and intervening openings determine maturity variance. The first and final bars have default variance multipliers of 1.5 and 1.2 respectively, set by `"intraday_variance_multipliers": [1.5, 1.2]` in the watchlist JSON.
- Each role gives a drift signal between −1 and 1. Its Student-t distribution with four degrees of freedom shifts by `0.25 × signal × horizon sigma`. AlphaPulse pools the resulting role probabilities with `p(k) ∝ ∏ᵢ pᵢ(k)^wᵢ`. Weights are uniform until each role has 50 scored forecasts. After warm-up, the weights are normalized reciprocal mean RPS over the latest 200 eligible settlements for the same model and horizon. A floor of `1e-6` keeps perfect scores finite. The 10th and 90th return percentiles come from the Student-t distribution centered on the weighted drift.
- Set `"temperature_scaling": true` in the watchlist JSON to enable optional probability calibration. Each model and horizon needs 200 settled raw pools. The fit uses the stored unscaled vectors and outcomes available strictly before the forecast's evidence cutoff. AlphaPulse records role weights, raw probabilities, the fitted temperature, and its UTC cutoff timestamp. The baselines keep their defined probabilities.
- `"band_mode": "adaptive"` uses `0.43 × horizon sigma`, clamped to 0.10%–5.00%. `"band_mode": "fixed"` restores ±0.35%, ±0.80%, and ±1.80% for 1h, 1d, and 5d. Each forecast stores its own band for grading.
- **Climatology** uses up to 100 previously settled rules outcomes per symbol and horizon, with uniform probabilities until 30 outcomes are available. **Persistence** assigns 50% to the latest completed bar's class and 25% to each other class. It uses the forecast-time 1h band to classify the last observed return and includes the gap in an opening bar when both sessions' prices are available.

## Grading and paper returns

- The forecast uses evidence received by its frozen cutoff. Publishing requires a fresh completed bar and a valid forecast window. Each outcome uses the exact target close and the persisted forecast-time band. Missing target bars leave predictions pending.
- Brier ranges from 0 to 2. RPS averages the two squared cumulative errors in the order Down, Flat, Up and ranges from 0 to 1. Both scores and natural-log loss are lower when predictions improve. Log loss floors the observed-class probability at `1e-6`.
- Brier and RPS skill are `1 − model loss / baseline loss` on settled pairs with the same symbol, reference time, horizon, target, and flat band. Skill is undefined for a zero baseline loss or an empty match set. The API supplies model and horizon summaries, symbol and time-of-day breakdowns, and 10-bin Murphy reliability, resolution, and uncertainty per class. It also reports the within-bin residual between raw and binned Brier.
- Time buckets follow the XNYS session. Open Hour uses the first completed bar. Last Bar uses the reference at the final bar's opening. Midday covers the references between those two. Post-close / Overnight starts at the session close.
- The API flags groups with fewer than 30 graded observations as `insufficient_sample`. It reports empirical 80% coverage and P10/P90 pinball losses in percentage points for explicitly labeled intervals. Brier, RPS, and paired Brier skill use fixed-seed percentile bootstrap intervals with 1,000 resamples. Resampling treats forecasts as independent and preserves model–baseline pairs for skill. Skill replicates with zero baseline loss are omitted.

## Paper accounts and execution

- The default initial balance is `paper_initial_cash_usd` in the watchlist config. **New Paper Account** starts a fresh season with the chosen amount for every model. A live season begins when it is created. The season freezes its benchmark and equal-weight basket, and SQLite retains prior account snapshots, fills, forecasts, and grades.
- A 1h signal can trade only at the first regular-session opening strictly after issuance and at or before its maturity. Fill prices use that bar's open with five basis points of slippage per side. Orders support eight decimal places of fractional shares. The blotter updates once the completed bar and its opening price arrive.
- A new paper long requires Up to be the leading class, with at least 38% probability and an eight-percentage-point lead over Down. The inverse condition triggers a paper exit. The 25% per-symbol cap applies to new long targets.
- The desk trades the difference between current and target exposure when the difference reaches two percentage points of opening equity. A cash, trim-to-cash, or exit signal targets zero exposure. Unsignaled holdings carry forward, with sells preceding cash-capped buys. Average cost includes entry slippage, and sells recognize realized P&L.
- Historical recovery bars can mark existing holdings and settle issued forecasts. Missed execution slots and previously saved fills stay fixed. During price gaps, each account carries its last available marks and proceeds when later bars arrive. SPY and the fixed basket start with the same capital. Each benchmark sleeve holds cash until its first eligible opening quote. Returns exclude dividends and corporate-action adjustments.
- Annualized Sharpe uses sample volatility, a zero risk-free rate, and 1,638 bars per year. Max drawdown measures the largest peak-to-trough loss. Turnover sums buy and sell notional relative to opening equity. Win rate is the share of closing fills with positive realized P&L after costs.

## Commands and tests

```powershell
.\Launch-AlphaPulse.cmd --collect-now   # Collect prices and news only
.\Launch-AlphaPulse.cmd --tick-now      # Collect, grade, and forecast once
.\Launch-AlphaPulse.cmd --schedule      # Run automatic refresh without a dashboard
.\Launch-AlphaPulse.cmd --background    # Start the loopback dashboard and scheduler with pythonw.exe
.\Launch-AlphaPulse.cmd --forecast-now  # Grade and forecast with cached data, rules, and baselines
.\Launch-AlphaPulse.cmd --grade-now     # Grade from collected prices
.\Launch-AlphaPulse.cmd --report        # Print evaluation, model comparisons, and paper equity as JSON
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run.py --demo-tick
.\.venv\Scripts\python.exe -m pip check
```

Source code is in `src/alphapulse/`, the local ledger is in `data/`, and unit tests are in `tests/`. See the [technical architecture](Docs/ARCHITECTURE.md), [changelog](CHANGELOG.md), and [version archive](Versions/README.md).
