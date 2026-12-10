"""Historical SEC snapshots isolated from the prospective forecast ledger."""

from collections import Counter
from contextlib import closing
from dataclasses import astuple
from datetime import date, datetime, time, timedelta
from pathlib import Path
import sqlite3

import httpx

from .events import EVENT_COLUMNS, EVENT_FIELDS, SEC_CACHE_NAME, CorporateEvent, SecEdgar, available_event
from .market_time import NEW_YORK, UTC, MarketCalendar, utc_text
from .replay_store import _check_schema, replay_inventory


HISTORICAL_SEC = "historical_sec_backfill"
EVENT_SCHEMA = f"""CREATE TABLE IF NOT EXISTS replay_events (
    {EVENT_COLUMNS}, data_origin TEXT NOT NULL, backfilled_at_utc TEXT,
    PRIMARY KEY(symbol, event_key, data_origin),
    CHECK(published_at_utc <= captured_at_utc),
    CHECK((data_origin = 'historical_sec_backfill' AND event_kind = 'official_sec' AND backfilled_at_utc IS NOT NULL)
        OR (data_origin = 'live_capture' AND backfilled_at_utc IS NULL)))"""
COVERAGE_SCHEMA = """CREATE TABLE IF NOT EXISTS replay_event_coverage (
    run_id INTEGER NOT NULL REFERENCES replay_runs(id), symbol TEXT NOT NULL,
    from_et_date TEXT NOT NULL, through_et_date TEXT NOT NULL, fetched_at_utc TEXT NOT NULL,
    PRIMARY KEY(run_id, symbol))"""


def replay_event_window(inventory):
    requested = date.fromisoformat(inventory["requested_start_et_date"])
    before = datetime.combine(requested - timedelta(days=1), time.min, NEW_YORK)
    sessions = MarketCalendar().sessions_between(before - timedelta(days=20), before)
    earliest_required = sessions[-5][0].astimezone(NEW_YORK).date()
    return min(requested.replace(day=1), earliest_required), date.fromisoformat(inventory["last_complete_session_et_date"])


def save_event_backfill(path, run_id, records, start, end, received):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=rw", uri=True, timeout=30)) as conn, conn:
        _check_schema(conn)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(EVENT_SCHEMA)
        conn.execute(COVERAGE_SCHEMA)
        inserted = 0
        for symbol, events in records.items():
            inserted += conn.executemany(
                f"""INSERT INTO replay_events VALUES ({','.join('?' for _ in (*EVENT_FIELDS, 'origin', 'backfill'))})
                    ON CONFLICT DO NOTHING""",
                ((*astuple(event), HISTORICAL_SEC, event.captured_at_utc) for event in events)).rowcount
            conn.execute("""INSERT INTO replay_event_coverage VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, symbol) DO UPDATE SET from_et_date=excluded.from_et_date,
                through_et_date=excluded.through_et_date, fetched_at_utc=excluded.fetched_at_utc
                WHERE excluded.from_et_date <= replay_event_coverage.from_et_date
                AND excluded.through_et_date >= replay_event_coverage.through_et_date""",
                         (run_id, symbol, start.isoformat(), end.isoformat(), utc_text(received)))
    return inserted


def backfill_events(path, run_id):
    inventory = replay_inventory(path, run_id)
    start, required_end = replay_event_window(inventory)
    now = datetime.now(NEW_YORK)
    today = now.date()
    end = min(today, (required_end.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1))
    if end < required_end:
        raise ValueError("The frozen replay ends after the currently available SEC coverage window.")
    symbols = sorted(inventory["target_symbols"])
    with httpx.Client() as client:
        records, errors = SecEdgar(client, path.with_name(SEC_CACHE_NAME)).collect(symbols, start, end, include_archives=True)
    added = save_event_backfill(path, run_id, records, start, end, datetime.now(UTC)) if records else 0
    counts = Counter(event.form_type for events in records.values() for event in events)
    return {"replay_run_id": run_id, "from_et_date": start.isoformat(), "through_et_date": end.isoformat(),
            "data_origin": HISTORICAL_SEC, "fetched_events": sum(counts.values()), "inserted_events": added,
            "form_counts": dict(sorted(counts.items())), "events_by_symbol": {key: len(value) for key, value in records.items()},
            "fetch_errors": errors,
            "nvda_dec_4_nt_10q": [event.published_at_utc for event in records.get("NVDA", [])
                                  if event.form_type == "NT 10-Q" and datetime.fromisoformat(
                                      event.published_at_utc).astimezone(NEW_YORK).date() == date(2026, 12, 4)]}


def read_replay_events(conn, inventory):
    if not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='replay_event_coverage'").fetchone():
        raise ValueError("Run --replay-backfill-events before fitting phase 4.")
    required_start, required_end = replay_event_window(inventory)
    coverage = {row["symbol"]: (row["from_et_date"], row["through_et_date"]) for row in conn.execute(
        "SELECT * FROM replay_event_coverage WHERE run_id = ? ORDER BY symbol", (inventory["run_id"],))}
    missing = [symbol for symbol in inventory["target_symbols"] if symbol not in coverage or
               coverage[symbol][0] > required_start.isoformat() or coverage[symbol][1] < required_end.isoformat()]
    if missing:
        raise ValueError("Incomplete SEC backfill for this frozen replay: " + ", ".join(missing))
    events = []
    for symbol in sorted(inventory["target_symbols"]):
        rows = conn.execute("""SELECT * FROM replay_events WHERE symbol = ? AND data_origin = ?
            ORDER BY published_at_utc, event_key""", (symbol, HISTORICAL_SEC))
        for row in rows:
            published = datetime.fromisoformat(row["published_at_utc"]).astimezone(NEW_YORK).date()
            if required_start <= published <= required_end:
                events.append((CorporateEvent(**{key: row[key] for key in EVENT_FIELDS}), row["data_origin"]))
    return events


def visible_replay_events(records, symbol, after, cutoff):
    """Require a capture for prospective news and use acceptance only for backfilled EDGAR."""
    return [event for event, origin in records if event.symbol == symbol and after < event.published_at_utc
            and available_event(event, cutoff, historical_sec=origin == HISTORICAL_SEC)]
