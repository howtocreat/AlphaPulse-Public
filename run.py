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
        print(f"Market symbols: {len(result.market)} | New articles: {result.added_news}")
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
    store = ForecastStore(args.db)
    try:
        store.protect_dataset(args.sample)
    except ValueError as error:
        parser.error(str(error))

    if args.serve or args.sample or args.background:
        from dotenv import load_dotenv

        from alphapulse.dashboard import WatchlistConfig, create_app
        from alphapulse.local_server import serve_local
        from alphapulse.startup import WindowsStartup

        if not args.sample:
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


if __name__ == "__main__":
    raise SystemExit(main())
