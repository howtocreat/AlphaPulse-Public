# AlphaPulse 1.1.0

Released December 2, 2026.

## Changes

- The Market Observatory, CLI messages, configuration errors, offline sample data, and new forecast commentary use US English.
- The market clock shows the current XNYS phase, time to the next transition, Eastern and browser-local time, and today's regular-session bar schedule. The dashboard flags early closes and holidays and lists the next three calendar exceptions.
- Automatic refresh runs five minutes after each regular-session bar. A standard day runs from 10:35 through 15:35 ET plus 16:05 ET. A 13:00 ET early close ends at 13:05 ET. Manual and cached refreshes use the existing workflow.

## Verification and handoff

- Passed 34 unit tests, the CLI demo, dependency and JavaScript syntax checks, and the CJK source scan.
- The Windows sample launcher returned HTTP 200 for `/health`, `/api/market-clock`, and the sample homepage on an available loopback port. Headless Edge confirmed the rendered dual clock and local-time tooltip, and found no CJK text in the sample page.
- The paper-only guard and time-of-capture evidence filtering remain part of the workflow. Older stored records and publisher headlines preserve their original text. A live automatic refresh and authenticated optional providers remain to be verified for this version.

See the [project README](../../README.md) for startup and configuration and the [technical architecture](../../Docs/ARCHITECTURE.md) for the market-clock API and scheduler.
