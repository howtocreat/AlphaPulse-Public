"""Read-only next-day ranges and separately sourced scorecards for the paper desk."""

from datetime import datetime, timedelta
import logging
from math import isfinite
from pathlib import Path
import sqlite3

from .broker_sim import BEIJING
from .evaluation import MIN_GROUP_SAMPLES, sample_status
from .events import event_payload
from .learning_readiness import post_close_progress
from .market_time import NEW_YORK, utc_text
from .replay import CONTRACTS
from .replay_store import stage3_summary
from .storage import read_only_snapshot


LOGGER = logging.getLogger(__name__)
REPLAY_PATH = Path(__file__).resolve().parents[2] / "data" / "alphapulse.replay.db"
REPLAY_MODEL = "existing_t4_unscaled"
REPLAY_MODEL_LABEL = "Neutral Student-t (unscaled)"
DIRECTION_LEAD = 0.08


def _valid_forecast(row, now):
    try:
        reference, cutoff, issued, due = (datetime.fromisoformat(row[key]) for key in
                                          ("reference_at_utc", "evidence_at_utc", "forecast_at_utc", "due_at_utc"))
        valid = (reference <= cutoff <= issued <= now and issued < due and row["reference_price"] > 0
                 and all(isfinite(row[key]) for key in ("reference_price", "return_low_pct", "return_high_pct"))
                 and row["return_low_pct"] <= row["return_high_pct"])
        return due if valid else None
    except (TypeError, ValueError):
        return None


def _forward_snapshot(path, symbol, model, now, sample):
    with read_only_snapshot(path) as conn:
        rows = conn.execute("""SELECT f.forecast_at_utc, f.reference_price, f.prob_up, f.prob_flat, f.prob_down,
                   f.realized_price, f.realized_outcome, f.settled_at_utc, d.reference_at_utc, d.evidence_at_utc,
                   d.due_at_utc, d.return_low_pct, d.return_high_pct
            FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
            WHERE d.symbol = ? AND d.model = ? AND d.horizon = '1d' AND d.interval_coverage = 0.8
            ORDER BY d.reference_at_utc DESC, f.id DESC""", (symbol, model))
        live = not sample and conn.execute("SELECT 1 FROM dataset WHERE mode = 'live'").fetchone() is not None
        latest, latest_due = None, None
        hits = graded = 0
        for row in rows:
            due = _valid_forecast(row, now)
            if due is None:
                continue
            if latest is None:
                latest, latest_due = row, due
            if not live or not row["settled_at_utc"] or not row["realized_outcome"]:
                continue
            try:
                settled = datetime.fromisoformat(row["settled_at_utc"])
                price = row["realized_price"]
                if not due <= settled <= now or not isfinite(price) or price <= 0:
                    continue
            except (TypeError, ValueError):
                continue
            graded += 1
            observed = (price / row["reference_price"] - 1) * 100
            hits += row["return_low_pct"] - 1e-10 <= observed <= row["return_high_pct"] + 1e-10
    return latest, latest_due, {"samples": graded, "hits": hits, "coverage_80": hits / graded if graded else None,
                                "status": sample_status(graded), "min_samples": MIN_GROUP_SAMPLES,
                                "source": "live_forward" if live else "unavailable"}


def _historical_benchmark(path, symbol):
    try:
        summary = stage3_summary(path)
        if summary:
            # Prefer the adaptive contract used for the default live band. A fixed result can cover gaps.
            for contract in reversed(CONTRACTS):
                model = summary["contracts"][contract]["locked_test"]["experiment_a"][REPLAY_MODEL]
                stats = model["by_symbol"].get(symbol)
                if stats and stats["samples"]:
                    return {"label": "Historical replay benchmark", "model": REPLAY_MODEL,
                            "model_name": REPLAY_MODEL_LABEL, "contract": contract,
                            "replay_run_id": summary["replay_run_id"],
                            **{key: stats[key] for key in
                               ("samples", "hits", "coverage_80", "first_et_date", "last_et_date")}}
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        LOGGER.warning("The historical risk-card benchmark is unavailable.", exc_info=True)
    return None


def risk_card(store, replay_path, symbol, model, now, calendar, *, sample=False):
    latest, due, forward = _forward_snapshot(store.db_path, symbol, model, now, sample)
    benchmark = _historical_benchmark(replay_path, symbol)
    interval = None
    lead = None
    if latest is not None:
        low, high = latest["return_low_pct"], latest["return_high_pct"]
        price = latest["reference_price"]
        interval = {"low_pct": low, "high_pct": high, "low_usd": price * (1 + low / 100),
                    "high_usd": price * (1 + high / 100), "reference_price_usd": price,
                    "forecast_at_utc": latest["forecast_at_utc"], "expired": due <= now}
        probabilities = sorted((latest["prob_up"], latest["prob_flat"], latest["prob_down"]), reverse=True)
        lead = probabilities[0] - probabilities[1]
    else:
        _, due = calendar.next_session_bounds(now)

    # Phase 3 records historical evidence only. This release has no approved forward direction model.
    status, message = "unavailable", "Direction estimates are unavailable for this symbol and model."
    if lead is not None:
        status = "weak"
        if lead < DIRECTION_LEAD - 1e-12:
            message = "Probabilities are close together. Focus on the 80% move range and verified events."
        else:
            message = "Direction has yet to pass forward testing. Focus on the 80% move range and verified events."
    recent = store.official_events(symbol, utc_text(now - timedelta(days=10)), utc_text(now), limit=5)
    earnings = store.upcoming_earnings(symbol, utc_text(now))
    return {"symbol": symbol, "model": model, "horizon": "1d", "sample": sample,
            "target_close": {"utc": utc_text(due), "et": due.astimezone(NEW_YORK).isoformat(),
                             "beijing": due.astimezone(BEIJING).isoformat()},
            "interval_80": interval, "live_forward": forward, "historical_replay": benchmark,
            "forward_post_close": post_close_progress(store.db_path, now, calendar, symbol=symbol, model=model),
            "event_brief": store.latest_event_brief(symbol, utc_text(now)),
            "event_watch": {"recent_sec": [event_payload(event) for event in recent],
                            "upcoming_earnings": event_payload(earnings) if earnings else None},
            "direction": {"status": status, "lead_pp": lead * 100 if lead is not None else None,
                          "forward_validated": False, "message": message}}
