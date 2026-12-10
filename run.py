from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from alphapulse import __version__  # noqa: E402
from alphapulse.pipeline import ConfigError, load_watchlist, run_demo_hourly_tick  # noqa: E402
from alphapulse.storage import ForecastStore  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="AlphaPulse",
        description="AlphaPulse: Hourly Multi-Agent Stock Intelligence & Paper-Trading Calibration Lab",
    )
    parser.add_argument("--version", action="version", version=f"AlphaPulse {__version__}")
    parser.add_argument(
        "--config",
        type=Path,
        help="Use a custom watchlist JSON file.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        help="Path to local SQLite database.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--demo-tick",
        action="store_true",
        help="Run a synthetic hourly observation & multi-agent consensus tick (no external API keys required).",
    )
    modes.add_argument("--collect-now", action="store_true", help="Collect real hourly bars and company news once.")
    modes.add_argument("--forecast-now", action="store_true", help="Run offline rules and baselines against current cached evidence.")
    modes.add_argument("--tick-now", action="store_true", help="Collect and issue eligible forecasts once.")
    modes.add_argument("--schedule", action="store_true", help="Run observations five minutes after each regular-session bar closes.")
    modes.add_argument("--grade-now", action="store_true", help="Grade eligible outcomes from already collected bars.")
    modes.add_argument("--report", action="store_true", help="Show JSON calibration and paper account results.")
    modes.add_argument("--learning-readiness", action="store_true", help="Inspect forecast readiness as read-only JSON.")
    modes.add_argument("--doctor", action="store_true", help="Check local setup and ledgers as read-only JSON.")
    modes.add_argument("--replay-backfill", action="store_true", help="Fetch Yahoo price history into a separate replay database.")
    modes.add_argument("--replay-inventory", action="store_true", help="Read a frozen replay inventory as JSON without writes.")
    modes.add_argument("--run-stage3-experiments", action="store_true", help="Fit and record the offline phase 3 experiments.")
    modes.add_argument("--stage3-summary", action="store_true", help="Read the latest recorded phase 3 experiment as JSON.")
    modes.add_argument("--replay-backfill-events", action="store_true", help="Fetch historical SEC filings for a frozen replay run.")
    modes.add_argument("--run-stage4-experiments", action="store_true", help="Fit and record the offline phase 4 SEC ablations.")
    modes.add_argument("--stage4-summary", action="store_true", help="Read the latest recorded phase 4 experiment as JSON.")
    modes.add_argument("--run-stage5-experiments", action="store_true", help="Fit and record the offline phase 5 lexicon ablation.")
    modes.add_argument("--stage5-summary", action="store_true", help="Read the latest recorded phase 5 experiment as JSON.")
    parser.add_argument("--lexicon-csv", type=Path, help="Optional local Loughran-McDonald CSV for the phase 5 fit.")
    parser.add_argument("--replay-db", type=Path, help="Replay SQLite file (default: data/alphapulse.replay.db).")
    parser.add_argument("--replay-months", type=int, choices=range(12, 25), metavar="12..24",
                        help="Calendar months to request in replay backfill (default: 24).")
    parser.add_argument("--replay-sectors", nargs="*", metavar="ETF", help="Override replay sector ETFs (default: XLK SMH XLC XLY).")
    parser.add_argument("--replay-run", type=int, help="Frozen run ID (default: 3 for fitting, latest for reads).")
    modes.add_argument("--serve", action="store_true", help="Start the local Market Observatory dashboard.")
    modes.add_argument("--background", action="store_true", help="Start the local service without a console or browser.")
    modes.add_argument("--sample", action="store_true", help="Start the dashboard with a separate offline sample dataset.")
    parser.add_argument("--port", type=int, help="Override the local dashboard port.")
    parser.add_argument("--no-schedule", action="store_true", help="Start the dashboard with manual refresh only.")
    parser.add_argument("--open-browser", action="store_true", help="Open the dashboard in the default browser.")
    parser.add_argument("--model", default="rules", help="Select the paper equity model for --report.")
    return parser


def run_observation(args, store: ForecastStore, forecast_only: bool = False, collect_only: bool = False) -> int:
    from alphapulse.observation import run_cycle

    result = run_cycle(args.config, store, "cached" if forecast_only else "collect" if collect_only else "full")
    if not forecast_only:
        for symbol, metrics in result.market.items():
            print(f"[{symbol}] " + " | ".join(f"{key}={value:.3f}" for key, value in metrics.items() if value is not None))
        print(f"Market symbols: {len(result.market)} | New articles: {result.added_news} | New events: {result.added_events}")
    if not collect_only:
        print(f"New forecasts: {result.forecasts} | Graded: {result.graded} | Models: " + ", ".join(result.models))
    for warning in result.warnings:
        print(f"Source warning: {warning}", file=sys.stderr)
    if forecast_only:
        return int(bool(result.warnings) and not result.forecasts)
    return int(not result.market and not result.forecasts)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.replay_months is not None or args.replay_sectors is not None:
        if not args.replay_backfill:
            parser.error("--replay-months and --replay-sectors require --replay-backfill.")
    replay_with_run = any((args.replay_inventory, args.stage3_summary, args.run_stage3_experiments,
                           args.replay_backfill_events, args.stage4_summary, args.run_stage4_experiments,
                           args.stage5_summary, args.run_stage5_experiments))
    if args.replay_run is not None and not replay_with_run:
        parser.error("--replay-run requires a frozen-run replay command.")
    if args.replay_db is not None and not (replay_with_run or args.replay_backfill or args.doctor):
        parser.error("--replay-db requires a replay command or --doctor.")
    if args.lexicon_csv is not None and not args.run_stage5_experiments:
        parser.error("--lexicon-csv requires --run-stage5-experiments.")
    if args.doctor:
        import json

        from alphapulse.doctor import doctor

        data = ROOT_DIR / "data"
        print(json.dumps(doctor(ROOT_DIR, args.db or data / "alphapulse.db",
                                args.replay_db or data / "alphapulse.replay.db", args.config), indent=2))
        return 0
    if replay_with_run or args.replay_backfill:
        return run_replay(parser, args)
    if args.learning_readiness:
        import json
        import sqlite3

        from alphapulse.learning_readiness import learning_readiness

        try:
            report = learning_readiness(args.db or ROOT_DIR / "data" / "alphapulse.db")
        except (OSError, sqlite3.Error) as error:
            parser.exit(2, f"[AlphaPulse] Learning readiness could not read the database: {error}\n")
        print(json.dumps(report, indent=2))
        return 0
    if args.background:
        if sys.platform == "win32" and Path(sys.executable).stem.lower() != "pythonw":
            import subprocess

            from alphapulse.startup import background_args

            command = background_args(ROOT_DIR)[:2]
            if not Path(command[0]).is_file():
                parser.error("The project virtual environment has no pythonw.exe.")
            subprocess.Popen([*command, *sys.argv[1:]], cwd=ROOT_DIR, creationflags=subprocess.CREATE_NO_WINDOW,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return 0
        import logging
        from logging.handlers import RotatingFileHandler

        logs = ROOT_DIR / "Logs"
        logs.mkdir(exist_ok=True)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[RotatingFileHandler(logs / "alphapulse-background.log", maxBytes=1_000_000,
                                                          backupCount=2, encoding="utf-8")])
        sys.excepthook = lambda kind, error, traceback: logging.error(
            "Background service failed", exc_info=(kind, error, traceback))
    default_live_settings = args.db is None and args.config is None and not args.sample
    if args.db is None:
        db_name = "alphapulse.sample.db" if args.sample else "alphapulse.demo.db" if args.demo_tick else "alphapulse.db"
        args.db = ROOT_DIR / "data" / db_name
    base_config = args.config or ROOT_DIR / "config" / "watchlist.json"
    local_config = args.config or args.db.with_suffix(".watchlist.json")
    args.config = local_config if local_config.is_file() else base_config
    try:
        watchlist, meta = load_watchlist(args.config)
    except ConfigError as error:
        parser.exit(2, f"[AlphaPulse] {error}\n")
    try:
        store = ForecastStore(args.db)
        store.protect_dataset(args.sample)
    except ValueError as error:
        parser.error(str(error))

    if args.serve or args.sample or args.background:
        from dotenv import load_dotenv

        from alphapulse.dashboard import WatchlistConfig, create_app
        from alphapulse.local_server import serve_local
        from alphapulse.startup import WindowsStartup

        load_dotenv(ROOT_DIR / ".env")
        try:
            port = args.port if args.port is not None else int(os.getenv("ALPHAPULSE_PORT", "8765"))
            if not 1 <= port <= 65535:
                raise ValueError("The dashboard port must be between 1 and 65535")
            startup = WindowsStartup(ROOT_DIR) if default_live_settings and args.port is None and not args.no_schedule else None
            app = create_app(store, WatchlistConfig(base_config, local_config), sample=args.sample,
                             schedule=not args.no_schedule, background=args.background, startup=startup)
        except ValueError as error:
            parser.error(str(error))
        return serve_local(app, port, browser=args.open_browser, sample=args.sample,
                           reuse=not args.sample, background=args.background)

    if args.report or args.grade_now:
        from datetime import datetime
        import json

        from alphapulse.market_time import UTC, MarketCalendar, utc_text
        from alphapulse.paper_ledger import PaperDesk
        from alphapulse.reporting import forecast_evaluation, grade_due

        now = utc_text(datetime.now(UTC))
        if args.grade_now:
            print(f"Newly graded forecasts: {grade_due(store, now)}")
        else:
            desk = PaperDesk(store, MarketCalendar())
            equity = desk.view(desk.open(now, watchlist, meta), now, args.model, point_limit=None)
            print(json.dumps({**forecast_evaluation(store), "equity": equity}, ensure_ascii=False))
        return 0

    print(f"=== AlphaPulse v{__version__} | Paper-Trading Calibration Lab ===")
    print(
        f"Benchmark: {meta.get('benchmark_symbol', 'SPY')} | "
        f"Paper Cash: USD {meta.get('paper_initial_cash_usd', 100000):,.0f} | "
        "Mode: Paper Trading Only"
    )
    print(f"Watchlist ({len(watchlist)} symbols): " + ", ".join(w.symbol for w in watchlist))

    if args.collect_now or args.forecast_now or args.tick_now or args.schedule:
        from dotenv import load_dotenv

        load_dotenv(ROOT_DIR / ".env")
        if args.schedule:
            from threading import Event

            from alphapulse.market_time import MarketCalendar
            from alphapulse.observation import catch_up_needed
            from alphapulse.scheduler import hourly_scheduler

            calendar = MarketCalendar()
            scheduler = hourly_scheduler(lambda: run_observation(args, store), calendar,
                                         needs_prices=lambda at: catch_up_needed(args.config, store, calendar, at))
            scheduler.start()
            next_run = scheduler.get_job("hourly-refresh").next_run_time
            print(f"Next run: {next_run:%m/%d/%Y %H:%M} ET. Press Ctrl+C to stop.", flush=True)
            try:
                Event().wait()
            except KeyboardInterrupt:
                scheduler.shutdown()
            return 0
        return run_observation(args, store, forecast_only=args.forecast_now, collect_only=args.collect_now)
    if args.demo_tick:
        forecasts = run_demo_hourly_tick(store, watchlist, band_mode=meta["band_mode"])
        print("\n--- Hourly Multi-Agent Consensus Snapshot (Demo Tick) ---")
        for fc in forecasts:
            print(
                f"[{fc.symbol:<5}] Ref={fc.reference_price:>7.2f} | "
                f"Up={fc.prob_up:>5.1%} Flat={fc.prob_flat:>5.1%} Down={fc.prob_down:>5.1%} | "
                f"Action={fc.paper_action:<10} (Weight={fc.target_weight:>4.1%})"
            )
    else:
        recent = store.list_recent(limit=len(watchlist))
        if recent:
            print(f"\nLoaded {len(recent)} recent forecast record(s) from {args.db.name}.")
        else:
            print("\nDatabase initialized and ready. Run with `--demo-tick` to record a sample hourly snapshot.")

    return 0


def run_replay(parser, args):
    import json
    import sqlite3

    from alphapulse.pipeline import SYMBOL_PATTERN
    from alphapulse.replay_store import (
        DEFAULT_SECTORS, backfill, reject_ledger_path, replay_experiment_summary, replay_inventory, stage3_summary,
    )

    if args.db is not None:
        parser.error("Use --replay-db for replay commands.")
    ledger = ROOT_DIR / "data" / "alphapulse.db"
    path = args.replay_db or ledger.with_name("alphapulse.replay.db")
    report = None
    try:
        reject_ledger_path(path, ledger)
        if args.replay_inventory:
            report = replay_inventory(path, args.replay_run)
        elif args.stage3_summary:
            report = stage3_summary(path, args.replay_run)
            if report is None:
                raise ValueError("No recorded phase 3 experiment matches this replay database and run.")
        elif args.run_stage3_experiments:
            from alphapulse.experiments import DEFAULT_RUN, run_stage3

            report = run_stage3(path, DEFAULT_RUN if args.replay_run is None else args.replay_run)
        elif args.replay_backfill_events:
            from dotenv import load_dotenv
            from alphapulse.experiments import DEFAULT_RUN
            from alphapulse.replay_events import backfill_events

            load_dotenv(ROOT_DIR / ".env")
            report = backfill_events(path, DEFAULT_RUN if args.replay_run is None else args.replay_run)
        elif args.stage4_summary:
            report = replay_experiment_summary(path, "stage4", args.replay_run)
            if report is None:
                raise ValueError("No recorded phase 4 experiment matches this replay database and run.")
        elif args.run_stage4_experiments:
            from alphapulse.experiments import DEFAULT_RUN
            from alphapulse.stage4 import run_stage4

            report = run_stage4(path, DEFAULT_RUN if args.replay_run is None else args.replay_run)
        elif args.stage5_summary:
            report = replay_experiment_summary(path, "stage5", args.replay_run)
            if report is None:
                raise ValueError("No recorded phase 5 experiment matches this replay database and run.")
        elif args.run_stage5_experiments:
            from alphapulse.experiments import DEFAULT_RUN
            from alphapulse.stage5_experiments import run_stage5

            report = run_stage5(path, DEFAULT_RUN if args.replay_run is None else args.replay_run, args.lexicon_csv)
        else:
            # Refuse an existing foreign database before making any requests.
            if path.is_file() and path.stat().st_size:
                replay_inventory(path)
            local = ledger.with_suffix(".watchlist.json")
            config = args.config or (local if local.is_file() else ROOT_DIR / "config" / "watchlist.json")
            watchlist, meta = load_watchlist(config)
            sectors = DEFAULT_SECTORS if args.replay_sectors is None else [s.upper() for s in args.replay_sectors]
            if any(not SYMBOL_PATTERN.fullmatch(symbol) for symbol in sectors):
                raise ValueError("Sector ETFs must be valid ticker symbols.")
            report = backfill(path, [item.symbol for item in watchlist], meta["benchmark_symbol"], sectors,
                              args.replay_months or 24, meta["intraday_variance_multipliers"])
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(2, f"[AlphaPulse] Replay could not complete: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return int((args.replay_backfill or args.replay_backfill_events) and bool(report["fetch_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
