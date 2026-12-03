# AlphaPulse 1.4.0

Released December 2, 2026.

## Changes

- The collector reads each symbol's last stored close, splits extended gaps into at most 60-day requests within the hourly retention window, and retains failed requests for later recovery. Exact missing target bars can settle older issued forecasts with their actual capture times.
- The scheduler checks stale prices at startup and monitors Windows resume. The current-user sign-in switch is available in the default live dashboard. The same launcher also accepts `--background`.
- Separate rules and cloud-model desks share initial cash, the epoch, and the comparison benchmarks. The ledger saves target-weight rebalances, fractional fills, equity marks, and realized P&L. The blotter provides direct links to stored Forecast Trace evidence.
- Directional paper signals use a 38% leading-class probability and an eight-point Up–Down margin, making eligible targets possible at the adaptive model's probability scale.
- New Paper Account creates a separate epoch. The previous ledger and forecast grades stay available in SQLite.

## Verification

- Passed `.venv\Scripts\python.exe -m unittest discover -s tests -v` with 74 tests and `.venv\Scripts\python.exe run.py --demo-tick`. The dependency and JavaScript syntax checks passed.
- The Windows launcher served `/health`, `/api/scoreboard`, and `/api/portfolio` on loopback. The offline sample produced 41 paper fills. The reset endpoint preserved its forecast grades and required the local mutation header.
- Headless Edge checked the paper account, model arena, blotter evidence, and account reset at 1440, 390 and 320 px. A stubbed Gemini account demonstrated independent model balances.
- A temporary copy of the legacy ledger passed the `pythonw.exe` background health check with the scheduler active, and the launcher reused the same instance. The original database SHA-256 matched. The Windows registration path was tested with a mock.

## Follow-up

Confirm Windows sign-in and hardware resume with the desired startup setting. Check the first live extended gap and the resulting settlements and paper fills. See the [project README](../../README.md) for startup and execution rules.
