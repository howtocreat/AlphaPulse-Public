from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from functools import cache
from math import isfinite
from pathlib import Path
import re
import sqlite3

from .engine import assert_paper_only
from .forecasting import HORIZONS
from .market_time import NEW_YORK, UTC, MarketCalendar, utc_text
from .storage import read_only_snapshot


TIMESTAMP_FIELDS = ("reference_at_utc", "evidence_at_utc", "forecast_at_utc", "due_at_utc", "settled_at_utc")
SUBMICROSECOND_PRECISION = re.compile(r"[.,]\d{6}\d*[1-9]")
LABELS = ("UP", "FLAT", "DOWN")
POST_CLOSE_FIELDS = (
    "published", "settled", "distinct_due_trading_days_published", "distinct_due_trading_days_settled",
    "eligible_training_candidates",
)
FORWARD_CHECKPOINT = 40


def post_close_progress(path: Path, as_of: datetime, calendar: MarketCalendar, *,
                        symbol: str | None = None, model: str | None = None) -> dict:
    """Count distinct XNYS due days with a verifiable, prospectively settled 1d forecast."""
    days = set()
    with read_only_snapshot(path) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")}
        rows = ()
        if {"dataset", "forecast_details", "forecasts"} <= tables:
            modes = {row[0] for row in conn.execute("SELECT mode FROM dataset")}
            fields = {row["name"] for row in conn.execute("PRAGMA table_info(forecasts)")}
            if modes == {"live"} and "settled_at_utc" in fields:
                rows = conn.execute("""SELECT d.reference_at_utc, d.evidence_at_utc, f.forecast_at_utc, d.due_at_utc,
                        f.settled_at_utc, f.realized_price, f.realized_outcome
                    FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
                    WHERE d.horizon = '1d' AND f.realized_outcome IS NOT NULL AND f.settled_at_utc IS NOT NULL
                    AND (? IS NULL OR d.symbol = ?) AND (? IS NULL OR d.model = ?)""", (symbol, symbol, model, model))
        for row in rows:
            times = tuple(_parse_timestamp(row[key]) for key in TIMESTAMP_FIELDS)
            if None in times or _out_of_order(times) or times[-1] > as_of or row["realized_outcome"] not in LABELS:
                continue
            price = row["realized_price"]
            if not isinstance(price, (int, float)) or not isfinite(price) or price <= 0:
                continue
            reference, _, _, due, _ = times
            session = calendar.session(reference)
            if session and reference == session[1] and due == calendar.next_session_bounds(reference)[1]:
                days.add(due.astimezone(NEW_YORK).date())
    return {"settled_days": len(days), "checkpoint_days": FORWARD_CHECKPOINT,
            "remaining_days": max(0, FORWARD_CHECKPOINT - len(days))}


def _parse_timestamp(value: object) -> datetime | None:
    # datetime would truncate nonzero sub-microsecond digits and could admit late captures.
    if isinstance(value, str) and not SUBMICROSECOND_PRECISION.search(value):
        try:
            stamp = datetime.fromisoformat(value)
            if stamp.utcoffset() is not None:
                return stamp.astimezone(UTC)
        except (ValueError, OverflowError):
            pass
    return None


def _out_of_order(timestamps: tuple[datetime | None, ...]) -> bool:
    known = [(index, stamp) for index, stamp in enumerate(timestamps) if stamp is not None]
    for (left, earlier), (right, later) in zip(known, known[1:]):
        # The forecast-to-due boundary is strict, even when an intermediate field is missing.
        if earlier > later or (left <= 2 < right and earlier == later):
            return True
    return False


@dataclass(frozen=True, slots=True)
class ForecastReadiness:
    due_day: date | None
    outcome: str | None
    pending_status: str | None
    missing_settled_at: bool
    format_anomalies: int
    order_anomaly: bool
    eligible: bool
    post_close: bool


def _forecast_readiness(row: sqlite3.Row, as_of: datetime, live: bool, target_bars: set[tuple[str, datetime]],
                        session_close: Callable[[date], datetime | None]) -> ForecastReadiness:
    raw = tuple(row[field] for field in TIMESTAMP_FIELDS)
    timestamps = tuple(map(_parse_timestamp, raw))
    reference, _, _, due, settled_at = timestamps
    outcome = row["realized_outcome"]
    settled = outcome is not None

    pending_status = None
    if not settled:
        if due is None:
            pending_status = "pending_with_invalid_due"
        elif due > as_of:
            pending_status = "not_due"
        elif (row["symbol"], due) in target_bars:
            pending_status = "due_ready_to_grade"
        else:
            pending_status = "due_missing_target_bar"

    due_day = due.astimezone(NEW_YORK).date() if due is not None else None
    if due_day is not None and session_close(due_day) is None:
        due_day = None
    order_anomaly = _out_of_order(timestamps)
    return ForecastReadiness(
        due_day=due_day,
        outcome=outcome,
        pending_status=pending_status,
        missing_settled_at=settled and raw[-1] is None,
        format_anomalies=sum(value is not None and (stamp is None or value != utc_text(stamp))
                             for value, stamp in zip(raw, timestamps, strict=True)),
        order_anomaly=order_anomaly,
        eligible=(live and outcome in LABELS and row["realized_price"] is not None
                  and settled_at is not None and settled_at < as_of and None not in timestamps and not order_anomaly),
        post_close=(row["horizon"] == "1d" and reference is not None
                    and reference == session_close(reference.astimezone(NEW_YORK).date())),
    )


def _summarize(rows: list[ForecastReadiness], *, include_post_close: bool = False) -> dict:
    labels = Counter(row.outcome for row in rows if row.outcome is not None)
    settled = labels.total()
    pending = Counter(row.pending_status for row in rows)
    summary = {
        "published": len(rows),
        "settled": settled,
        "not_due": pending["not_due"],
        "due_missing_target_bar": pending["due_missing_target_bar"],
        "due_ready_to_grade": pending["due_ready_to_grade"],
        "pending_with_invalid_due": pending["pending_with_invalid_due"],
        "settled_label_distribution": {label: labels[label] for label in LABELS},
        "settlement_coverage_rate": settled / len(rows) if rows else None,
        "distinct_due_trading_days_published": len({row.due_day for row in rows if row.due_day is not None}),
        "distinct_due_trading_days_settled": len({row.due_day for row in rows
                                                  if row.due_day is not None and row.outcome is not None}),
        "missing_settled_at": sum(row.missing_settled_at for row in rows),
        "timestamp_format_anomalies": sum(row.format_anomalies for row in rows),
        "timestamp_order_anomalies": sum(row.order_anomaly for row in rows),
        "eligible_training_candidates": sum(row.eligible for row in rows),
        "eligible_training_due_days": len({row.due_day for row in rows if row.due_day is not None and row.eligible}),
    }
    if include_post_close:
        post_close = _summarize([row for row in rows if row.post_close])
        summary["post_close_1d"] = {field: post_close[field] for field in POST_CLOSE_FIELDS}
    return summary


def _read_snapshot(
    conn: sqlite3.Connection, as_of: datetime,
) -> tuple[str, int, list[sqlite3.Row], set[tuple[str, datetime]]]:
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    modes = {row[0] for row in conn.execute("SELECT mode FROM dataset")} if "dataset" in tables else set()
    dataset_mode = next(iter(modes)) if modes in ({"live"}, {"sample"}) else "unmarked"
    if "forecasts" not in tables:
        return dataset_mode, 0, [], set()
    if "forecast_details" not in tables:
        count = conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
        return dataset_mode, count, [], set()

    columns = {row["name"] for row in conn.execute("PRAGMA table_info(forecasts)")}
    settled_at = "f.settled_at_utc" if "settled_at_utc" in columns else "NULL"
    orphan_count = conn.execute("""SELECT COUNT(*) FROM forecasts f WHERE NOT EXISTS
                                  (SELECT 1 FROM forecast_details d WHERE d.forecast_id = f.id)""").fetchone()[0]
    rows = conn.execute(f"""SELECT f.symbol, d.model, d.horizon, d.reference_at_utc, d.evidence_at_utc,
                                   f.forecast_at_utc, d.due_at_utc, {settled_at} AS settled_at_utc,
                                   f.realized_outcome, f.realized_price
                            FROM forecasts f JOIN forecast_details d ON d.forecast_id = f.id""").fetchall()
    target_bars = set()
    if rows and "market_bars" in tables:
        for symbol, closed, captured in conn.execute("SELECT symbol, closed_at_utc, captured_at_utc FROM market_bars"):
            close_at, capture_at = _parse_timestamp(closed), _parse_timestamp(captured)
            if close_at is not None and capture_at is not None and capture_at <= as_of:
                target_bars.add((symbol, close_at))
    return dataset_mode, orphan_count, rows, target_bars


def learning_readiness(db_path: Path, *, as_of_utc: datetime | None = None) -> dict:
    """Inspect one SQLite snapshot. An injected report instant makes the cutoff deterministic."""
    assert_paper_only()
    path = db_path.resolve()
    as_of = datetime.now(UTC) if as_of_utc is None else as_of_utc
    as_of_text = utc_text(as_of)
    as_of = as_of.astimezone(UTC)
    with read_only_snapshot(path) as conn:
        dataset_mode, orphan_count, rows, target_bars = _read_snapshot(conn, as_of)

    live = dataset_mode == "live"
    groups = defaultdict(list)
    if rows:
        calendar = MarketCalendar()
        first_day, last_day = calendar.exchange.first_session.date(), calendar.exchange.last_session.date()

        @cache
        def session_close(day: date) -> datetime | None:
            if first_day <= day <= last_day and calendar.exchange.is_session(day):
                return calendar.bounds(day.isoformat())[1]
            return None

        for row in rows:
            groups[row["model"], row["horizon"]].append((row["symbol"], _forecast_readiness(
                row, as_of, live, target_bars, session_close)))

    models = {}
    for model in sorted({model for model, _ in groups}):
        horizons = models[model] = {}
        for horizon in HORIZONS:
            include_post_close = horizon == "1d"
            group = groups.get((model, horizon), [])
            symbols = defaultdict(list)
            for symbol, forecast in group:
                symbols[symbol].append(forecast)
            horizons[horizon] = _summarize([forecast for _, forecast in group], include_post_close=include_post_close)
            horizons[horizon]["by_symbol"] = {
                symbol: _summarize(symbols[symbol], include_post_close=include_post_close) for symbol in sorted(symbols)
            }
    return {
        "as_of_utc": as_of_text,
        "db_path": str(path),
        "dataset_mode": dataset_mode,
        "eligible_for_live_training": live,
        "orphan_forecasts_without_details": orphan_count,
        "models": models,
    }
