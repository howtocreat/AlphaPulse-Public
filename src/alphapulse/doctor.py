"""Read-only local diagnostics. Configuration keys are reported as booleans."""

from datetime import datetime
import os
from pathlib import Path
import sqlite3

from dotenv import dotenv_values

from . import PAPER_TRADING_ONLY, __version__
from .engine import assert_paper_only
from .learning_readiness import learning_readiness, post_close_progress
from .market_time import UTC, MarketCalendar
from .pipeline import ConfigError, load_watchlist
from .replay_store import replay_experiment_summary, replay_inventory
from .startup import WindowsStartup


OPTIONAL_SETTINGS = (
    "GEMINI_API_KEY", "ALPHAPULSE_GEMINI_MODEL", "OPENAI_API_KEY", "ALPHAPULSE_OPENAI_MODEL",
    "FINNHUB_API_KEY", "ALPHAPULSE_SEC_USER_AGENT",
)


def _observation_status(path: Path, now: datetime) -> dict:
    status = {"exists": path.is_file(), "status": "missing"}
    if status["exists"]:
        try:
            report = learning_readiness(path, as_of_utc=now)
            summaries = [values["1d"]["post_close_1d"] for values in report["models"].values()]
            progress = post_close_progress(path, now, MarketCalendar())
            status.update(status="ok", dataset_mode=report["dataset_mode"], forward_post_close=progress,
                          post_close_1d_forecasts={key: sum(summary[key] for summary in summaries)
                                                   for key in ("published", "settled", "eligible_training_candidates")},
                          orphan_forecasts_without_details=report["orphan_forecasts_without_details"])
        except (OSError, sqlite3.Error, ValueError, TypeError):
            status["status"] = "unreadable"
    return status


def _replay_status(path: Path) -> dict:
    status = {"exists": path.is_file(), "status": "missing"}
    if status["exists"]:
        try:
            run = replay_inventory(path)
            experiments = {}
            latest_for_run = {}
            for stage in ("stage3", "stage4", "stage5"):
                manifest = replay_experiment_summary(path, stage)
                if manifest:
                    experiments[stage] = {key: manifest[key] for key in ("experiment_id", "replay_run_id")}
                    if manifest["replay_run_id"] == run["run_id"]:
                        latest_for_run[stage] = experiments[stage]
            status.update(status="ok",
                          latest_run={key: run.get(key) for key in ("run_id", "as_of_utc", "target_symbols",
                                                                  "contracts_and_folds_sha256")},
                          latest_experiments=experiments, experiments_on_latest_run=latest_for_run)
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError):
            status["status"] = "unreadable"
    return status


def doctor(root: Path, db: Path, replay_db: Path, config: Path | None) -> dict:
    assert_paper_only()
    local = db.with_suffix(".watchlist.json")
    path = config or (local if local.is_file() else root / "config" / "watchlist.json")
    now = datetime.now(UTC)
    try:
        settings = dotenv_values(root / ".env", encoding="utf-8-sig")
        env_status = "ok" if (root / ".env").is_file() else "missing"
    except (OSError, UnicodeError):
        settings, env_status = {}, "unreadable"
    configured = {key: {"configured": bool((os.environ.get(key, settings.get(key)) or "").strip())}
                  for key in OPTIONAL_SETTINGS}
    try:
        watchlist, _ = load_watchlist(path)
        watch_status = {"valid": True, "symbol_count": len(watchlist)}
    except ConfigError:
        watch_status = {"valid": False, "message": "Check the watchlist file and its configuration values."}
    try:
        startup = WindowsStartup(root).status()
    except OSError:
        startup = {"available": False, "enabled": False, "conflict": False, "status": "unreadable"}
    return {"version": __version__, "paper_trading_only": PAPER_TRADING_ONLY, "environment": configured,
            "dotenv_status": env_status, "watchlist": watch_status, "windows_startup": startup,
            "observation_db": _observation_status(db, now), "replay_db": _replay_status(replay_db)}
