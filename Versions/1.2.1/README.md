# AlphaPulse 1.2.1

Released December 2, 2026.

## Changes

- `prompts.py` renders the three cloud role mandates and the forecast-time context in Eastern Time. It supplies the same flat bands, volatilities, and cutoff-filtered climatology used by the forecasting pipeline. The header shows the 1h base rates and the JSON bundle has rates for all three horizons. The event field reads `none`.
- Headlines and preceding theses remain JSON data, including embedded line breaks, braces, and non-ASCII characters. The cloud reply schema still contains the drift signal `z`, the thesis, and evidence IDs. The local Student-t calculation provides the class probabilities and the 10th and 90th percentiles of the return.
- The forecast validator enforces the 60-word thesis limit and one to eight evidence IDs per view.

## Verification

- Passed `.venv\Scripts\python.exe -m unittest discover -s tests -v` with 47 tests and `.venv\Scripts\python.exe run.py --demo-tick`. The dependency check passed.
- The Windows sample launcher served the homepage, market clock, overview, and the v1.2.1 paper-only health response with an isolated sample ledger.
- Offline tests saved cloud forecasts for 1h, 1d, and 5d with stubbed Gemini and OpenAI replies. They checked that an injected headline stayed inside the JSON bundle, template fields resolved, and out-of-cutoff records stayed out of the prompt.
- A live `--tick-now` on an isolated ledger copy ran outside the regular forecast window. DNS failures during market collection reached the 200-second verification timeout. An initial Gemini replay timed out before a reply, and automatic review rejected a broader network retry before user approval.
- After approval, an authenticated Gemini replay used one AAPL sample frozen at 12:35:43 ET on December 1, 2026. It sent AAPL market indicators, ten public headlines with query parameters removed from their links, and earlier replies from the same replay. Bull, bear, and quant made one request each with retries disabled. Their requests took 1.891, 1.217, and 1.443 seconds, respectively, and the complete verification took 6.332 seconds.
- All nine views passed `z`, `thesis`, and citation validation. Their theses were in English and contained no CJK characters. The quant 1d and 5d theses included narrative inputs despite the numeric mandate. The replay confirmed one saved row each for 1h, 1d, and 5d, deleted the temporary ledger, and verified the live ledger hash.

## Follow-up

Verify the full collection and Gemini issuance flow during an eligible live forecast window with working network access. See the [project README](../../README.md) for startup and provider configuration.
