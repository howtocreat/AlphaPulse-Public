# AlphaPulse v1.9.1

The Windows offline demo adds an interactive candlestick chart, a personal paper account, and simulated Market, Market on Open, and Limit orders. Forecast Trace shows realized returns and the Next-Day Risk Card displays simulated next-session ranges. The demo uses a bundled example watchlist and a temporary ledger of synthetic prices, headlines, forecasts, and trades.

The source build adds an independent point-in-time replay database, SEC event evidence, Event Briefs, and local diagnostics. Market previews and orders keep the newest eligible intraday quote when a data request fails or returns an older response. Quotes still have a 20-minute freshness limit during the regular session.

## Verification

Windows x64 and Python 3.13.7 passed all 137 source tests, the CLI demo, and both JavaScript syntax checks. The extracted executable reached the sample dashboard, served 151 synthetic candles, previewed a paper limit order, and accepted it in a temporary ledger. The Release includes a SHA-256 checksum for the ZIP.

## Build the portable Windows demo

Set up Python 3.13 and the requirements as described in the [project README](../../README.md). Run these commands from the repository root in PowerShell on Windows x64.

```powershell
.\.venv\Scripts\python.exe -m pip install "pyinstaller==6.15.0"
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --onedir --name AlphaPulse-Demo --paths src --add-data "config/watchlist.json:config" --add-data "src/alphapulse/web:alphapulse/web" --collect-submodules uvicorn --collect-data tzdata --exclude-module scipy --exclude-module matplotlib --exclude-module sklearn --exclude-module tkinter --exclude-module PIL --exclude-module cv2 tools/launch_demo.py
```

Keep the executable and its `_internal` folder together. Include the third-party license notices when redistributing the build.
