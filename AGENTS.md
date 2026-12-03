# AlphaPulse maintenance

- AlphaPulse only observes markets, evaluates forecasts, and simulates trades. Preserve `PAPER_TRADING_ONLY = True` and the `assert_paper_only()` tests. Keep real-money execution outside the project.
- Use Python 3.13 and a project-local `.venv`. The stable source entry points are `python run.py` and `Launch-AlphaPulse.cmd`. The offline Windows build instructions are in the version archive.
- Keep forecasting and scoring independent of network and UI code. Every source observation needs a receipt timestamp. Use only information available by the forecast cutoff and keep probabilities, return ranges, paper actions, and evidence references in the ledger.
- Read the README and changelog and check Git status before editing. Preserve existing changes. Update `src/alphapulse/__init__.py`, the README, the changelog, and the version archive together when changing versions.
- Before publishing, run `python -m unittest discover -s tests -v` and `python run.py --demo-tick` from the virtual environment. Smoke-test the normal launch path and any release package. Keep credentials, local settings, real ledgers, and logs outside Git and release archives.
