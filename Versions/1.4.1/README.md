# AlphaPulse 1.4.1

The public snapshot includes the market dashboard, forecast and grading code, tests, and an example watchlist. The Windows demo starts the same dashboard with generated prices, news, forecasts, and paper trades. It reads the bundled example settings and writes its session ledger to a temporary directory.

## Verification

All 74 unit tests passed, along with the command-line demo, dependency check, and JavaScript syntax check. Both the source launcher and the extracted Windows executable reached the dashboard in sample mode, showed 41 paper fills, and opened a linked Forecast Trace in Microsoft Edge.

## Build the portable Windows demo

Set up the source environment as described in the [project README](../../README.md). Run the following commands from the repository root in PowerShell on Windows x64.

```powershell
.\.venv\Scripts\python.exe -m pip install "pyinstaller==6.15.0"
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --onedir --name AlphaPulse-Demo --paths src --add-data "config/watchlist.json:config" --add-data "src/alphapulse/web:alphapulse/web" --collect-submodules uvicorn --collect-data tzdata --exclude-module scipy --exclude-module matplotlib --exclude-module sklearn --exclude-module tkinter --exclude-module PIL --exclude-module cv2 tools/launch_demo.py
```

Keep the executable and its `_internal` folder together. Include third-party license notices when redistributing the build.
