"""Yahoo price backfill and immutable research snapshots in a dedicated SQLite file."""

from calendar import monthrange
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, astuple, replace
from datetime import date, datetime, time, timedelta
from hashlib import sha256
import json
from math import isfinite, prod
from pathlib import Path
import sqlite3
from urllib.parse import quote

import httpx

from .broker_market import BrokerMarket
from .collectors import HOURLY_RETENTION, backfill_windows
from .engine import assert_paper_only
from .market_time import NEW_YORK, UTC, MarketCalendar, utc_text
from .replay import (
    AVAILABILITY_LAG, BASELINE_REVISION, CONTRACTS, PriceHistory, ReplayPrice, build_contracts, purged_walk_forward,
)
from .storage import read_only_snapshot


APPLICATION_ID = 0x41505250  # APRP
SCHEMA_VERSION = 1
DEFAULT_SECTORS = ("XLK", "SMH", "XLC", "XLY")
YAHOO_SOURCE = "Yahoo Finance Chart"
YAHOO_TERMS = "https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html"
YAHOO_PRICES = "https://help.yahoo.com/kb/finance-for-web/adjusted-close-sln28256.html"
PRICE_FIELDS = tuple(ReplayPrice.__dataclass_fields__)
TIME_FIELDS = PRICE_FIELDS[4:9]
SCHEMA = (
    "CREATE TABLE replay_runs (id INTEGER PRIMARY KEY, inventory_json TEXT NOT NULL)",
    """CREATE TABLE replay_prices (
        symbol TEXT NOT NULL, interval TEXT NOT NULL CHECK (interval IN ('1d','1h')), source TEXT NOT NULL,
        data_origin TEXT NOT NULL CHECK (data_origin IN ('historical_backfill','live_capture')),
        opened_at_utc TEXT NOT NULL, reference_at_utc TEXT NOT NULL, assumed_available_at_utc TEXT NOT NULL,
        backfilled_at_utc TEXT, captured_at_utc TEXT, open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
        close REAL NOT NULL, volume REAL NOT NULL, adj_close REAL, split_factor REAL NOT NULL, dividend REAL NOT NULL,
        revision INTEGER NOT NULL CHECK (revision > 0), first_run_id INTEGER NOT NULL REFERENCES replay_runs(id),
        PRIMARY KEY(symbol, interval, reference_at_utc, source, data_origin, revision),
        CHECK ((data_origin = 'historical_backfill' AND backfilled_at_utc IS NOT NULL AND captured_at_utc IS NULL)
            OR (data_origin = 'live_capture' AND captured_at_utc IS NOT NULL AND backfilled_at_utc IS NULL)))""",
    """CREATE TABLE replay_contracts (
        run_id INTEGER NOT NULL REFERENCES replay_runs(id), contract TEXT NOT NULL, symbol TEXT NOT NULL,
        due_et_date TEXT NOT NULL, contract_json TEXT NOT NULL, PRIMARY KEY(run_id, contract, symbol, due_et_date))""",
)
EXPERIMENT_SCHEMA = """CREATE TABLE IF NOT EXISTS replay_experiments (
    experiment_id TEXT PRIMARY KEY, replay_run_id INTEGER NOT NULL REFERENCES replay_runs(id),
    contracts_and_folds_sha256 TEXT NOT NULL, created_at_utc TEXT NOT NULL, manifest_json TEXT NOT NULL)"""


def reject_ledger_path(path: Path, ledger: Path) -> None:
    if path.resolve() == ledger.resolve() or (path.exists() and ledger.exists() and path.samefile(ledger)):
        raise ValueError("Replay commands require a SQLite file separate from the live ledger.")


def _check_schema(conn):
    if (conn.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID
            or conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION):
        raise ValueError("Expected an AlphaPulse replay database with a supported schema.")


def replay_inventory(path: Path, run_id: int | None = None) -> dict:
    """Load a frozen inventory from one read-only snapshot without creating a database."""
    assert_paper_only()
    with read_only_snapshot(path) as conn:
        _check_schema(conn)
        if run_id is None:
            row = conn.execute("SELECT inventory_json FROM replay_runs ORDER BY id DESC LIMIT 1").fetchone()
        else:
            row = conn.execute("SELECT inventory_json FROM replay_runs WHERE id = ?", (run_id,)).fetchone()
        report = json.loads(row[0]) if row else None
    if report is None:
        raise ValueError("No matching replay backfill run exists.")
    return report


def stage3_summary(path: Path, run_id: int | None = None) -> dict | None:
    """Read the latest saved experiment in a replay snapshot, with optional run filtering."""
    return replay_experiment_summary(path, "stage3", run_id)


def replay_experiment_summary(path: Path, stage: str, run_id: int | None = None) -> dict | None:
    assert_paper_only()
    with read_only_snapshot(path) as conn:
        _check_schema(conn)
        if not conn.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='replay_experiments'").fetchone():
            return None
        # Phase 3 predates explicit stage selection; older manifests may have unprefixed IDs.
        row = conn.execute("""SELECT manifest_json FROM replay_experiments
                            WHERE (experiment_id GLOB ? OR (? = 'stage3' AND experiment_id NOT GLOB 'stage4-*'
                                   AND experiment_id NOT GLOB 'stage5-*'))
                            AND (? IS NULL OR replay_run_id = ?)
                            ORDER BY created_at_utc DESC, rowid DESC LIMIT 1""",
                           (f"{stage}-*", stage, run_id, run_id)).fetchone()
        return json.loads(row[0]) if row else None


def stage3_inputs(path: Path, run_id: int):
    return replay_experiment_inputs(path, run_id)


def replay_experiment_inputs(path: Path, run_id: int, read_extra=None):
    """Load and verify the frozen contract rows, folds and price vintages in one transaction."""
    assert_paper_only()
    with read_only_snapshot(path) as conn:
        _check_schema(conn)
        row = conn.execute("SELECT inventory_json FROM replay_runs WHERE id = ?", (run_id,)).fetchone()
        if not row:
            raise ValueError(f"No replay run {run_id} exists.")
        inventory = json.loads(row[0])
        contracts = [row[0] for row in conn.execute("""SELECT contract_json FROM replay_contracts WHERE run_id = ?
                           ORDER BY symbol, due_et_date, contract DESC""", (run_id,))]
        digest = sha256(_encoded((contracts, inventory["folds"])).encode()).hexdigest()
        if digest != inventory["contracts_and_folds_sha256"]:
            raise ValueError("The stored replay contracts and folds do not match their frozen digest.")
        symbols = inventory["symbols"]
        dates = [row["1d"] for row in symbols.values() if row["1d"]["first_et_date"]]
        if not dates:
            raise ValueError("The replay run has no daily prices.")
        first = inventory.get("requested_start_et_date") or min(row["first_et_date"] for row in dates)
        last = inventory.get("last_complete_session_et_date") or max(row["last_et_date"] for row in dates)
        placeholders = ",".join("?" for _ in symbols)
        prices = list(conn.execute(f"""SELECT * FROM replay_prices WHERE first_run_id <= ?
                            AND reference_at_utc BETWEEN ? AND ? AND symbol IN ({placeholders})
                            AND COALESCE(backfilled_at_utc, captured_at_utc) <= ?
                            ORDER BY symbol, interval, reference_at_utc, source, data_origin, revision""",
                            (run_id, first + "T00:00:00Z", last + "T23:59:59Z", *symbols, inventory["as_of_utc"])))
        price_digest = sha256(_encoded([tuple(row) for row in prices]).encode()).hexdigest()
        result = inventory, [json.loads(row) for row in contracts], PriceHistory(map(_price_row, prices)), price_digest
        return (*result, read_extra(conn, inventory)) if read_extra else result


def save_stage3_experiment(path: Path, manifest: dict) -> None:
    save_replay_experiment(path, manifest)


def save_replay_experiment(path: Path, manifest: dict) -> None:
    """Append only the experiment manifest and verify identical repeats without an update."""
    assert_paper_only()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=60)) as conn, conn:
        _check_schema(conn)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(EXPERIMENT_SCHEMA)
        experiment_id = manifest["experiment_id"]
        encoded = _encoded(manifest)
        row = conn.execute("SELECT manifest_json FROM replay_experiments WHERE experiment_id = ?",
                           (experiment_id,)).fetchone()
        if row:
            if row[0] != encoded:
                raise ValueError("Experiment recomputation differs from the saved manifest.")
            return
        conn.execute("INSERT INTO replay_experiments VALUES (?, ?, ?, ?, ?)",
                     (experiment_id, manifest["replay_run_id"], manifest["contracts_and_folds_sha256"],
                      utc_text(datetime.now(UTC)), encoded))


def _stamp(value):
    return utc_text(value) if value is not None else None


def _encoded(value):
    return json.dumps(value, sort_keys=True, default=utc_text, allow_nan=False, separators=(",", ":"))


def _price_row(row):
    values = {key: row[key] for key in PRICE_FIELDS}
    values.update({key: datetime.fromisoformat(values[key]) for key in TIME_FIELDS if values[key] is not None})
    return ReplayPrice(**values)


def _save_prices(conn, records, run_id):
    inserted = 0
    for row in sorted(records, key=lambda item: item.backfilled_at_utc or item.captured_at_utc):
        previous = conn.execute("""SELECT * FROM replay_prices WHERE symbol=? AND interval=?
                                  AND reference_at_utc=? AND source=? AND data_origin=?
                                  ORDER BY revision DESC LIMIT 1""", (row.symbol, row.interval,
                                  utc_text(row.reference_at_utc), row.source, row.data_origin)).fetchone()
        if previous:
            prior = _price_row(previous)
            if ((row.backfilled_at_utc or row.captured_at_utc) < (prior.backfilled_at_utc or prior.captured_at_utc)
                    or astuple(row)[9:-1] == astuple(prior)[9:-1]):
                continue
            row = replace(row, revision=prior.revision + 1)
        values = tuple(_stamp(getattr(row, key)) if key in TIME_FIELDS else getattr(row, key) for key in PRICE_FIELDS)
        conn.execute(f"INSERT INTO replay_prices VALUES ({', '.join(['?'] * (len(values) + 1))})", (*values, run_id))
        inserted += 1
    return inserted


def _day(stamp):
    return stamp.astimezone(NEW_YORK).date().isoformat()


def _coverage(prices, sessions):
    observed_days = defaultdict(set)
    for row in prices:
        observed_days[_day(row.reference_at_utc)].add(row.reference_at_utc)
    complete_days = [day for day, expected in sessions if expected <= observed_days[day]]
    partial = {day: len(expected - observed_days[day]) for day, expected in sessions
               if 0 < len(observed_days[day]) < len(expected)}
    observed = [day for day, _ in sessions if observed_days[day]]
    return {"first_et_date": observed[0] if observed else None, "last_et_date": observed[-1] if observed else None,
            "observed_trading_days": len(observed), "expected_trading_days": len(sessions),
            "complete_trading_days": len(complete_days), "complete_bars": sum(map(len, observed_days.values())),
            "missing_et_dates": [day for day, _ in sessions if not observed_days[day]],
            "partial_et_dates_and_missing_bars": partial}


def _freeze_inventory(prices, sessions, calendar, manifest, run_id):
    symbols = manifest["symbols"]
    as_of = datetime.fromisoformat(manifest["as_of_utc"])
    history = PriceHistory(prices)
    contracts = build_contracts(history, symbols, sessions, calendar, as_of, manifest["intraday_variance_multipliers"])
    summaries = defaultdict(list)
    for row in contracts:
        summaries[row.symbol, row.contract].append(row.due_et_date)
    daily = [(_day(close), {close}) for _, close in sessions]
    hourly = [(_day(close), set(calendar.session_bar_closes(opened, close))) for opened, close in sessions]
    visible = defaultdict(list)
    for symbol, interval, stamp in history.versions:
        if row := history.visible(symbol, interval, stamp, as_of):
            visible[symbol, interval].append(row)
    by_symbol = {}
    for symbol in symbols:
        days = visible[symbol, "1d"]
        by_symbol[symbol] = {
            "1d": _coverage(days, daily), "1h": _coverage(visible[symbol, "1h"], hourly),
            "splits": [{"et_date": _day(row.reference_at_utc), "split_factor": row.split_factor}
                       for row in days if row.split_factor != 1],
            "dividends": [{"et_date": _day(row.reference_at_utc), "cash_per_share": row.dividend}
                          for row in days if row.dividend],
            "contracts": {key: {"observations": len(summaries[symbol, key]),
                                "effective_trading_days": len(set(summaries[symbol, key]))} for key in CONTRACTS},
        }
    frozen = [(run_id, row.contract, row.symbol, row.due_et_date,
               _encoded({**asdict(row), "due_et_date": row.due_et_date})) for row in contracts]
    folds = {key: purged_walk_forward((row for row in contracts if row.contract == key),
                                    required_symbols=manifest["target_symbols"]) for key in CONTRACTS}
    report = {**manifest, "schema_version": SCHEMA_VERSION, "run_id": run_id, "baseline_revision": BASELINE_REVISION,
              "sources": [{"source": YAHOO_SOURCE, "terms_url": YAHOO_TERMS, "prices_url": YAHOO_PRICES,
                           "usage": "Local research. Yahoo terms require prior permission for automated collection. "
                                    "Access does not grant redistribution rights.",
                           "price_basis": "As-traded OHLC and volume reconstructed from Yahoo split-normalized OHLC. "
                                          "Vendor adjusted close is retained for audit only."}],
              "data_origins": dict(Counter(row.data_origin for row in prices)),
              "source_revision_counts": dict(Counter(row.source for row in prices)),
              "symbols": by_symbol, "folds": folds,
              "contracts_and_folds_sha256": sha256(_encoded(([row[-1] for row in frozen], folds)).encode()).hexdigest()}
    return report, frozen


def freeze_backfill(path, records, sessions, calendar, manifest):
    """Append new vintages and publish an inventory and contracts atomically."""
    assert_paper_only()
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=60)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        if (conn.execute("PRAGMA application_id").fetchone()[0] == 0
                and not conn.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()):
            for statement in SCHEMA:
                conn.execute(statement)
            conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        _check_schema(conn)
        run_id = conn.execute("INSERT INTO replay_runs(inventory_json) VALUES ('{}')").lastrowid
        inserted = _save_prices(conn, records, run_id)
        placeholders = ",".join("?" for _ in manifest["symbols"])
        lower = utc_text(sessions[0][0]) if sessions else manifest["as_of_utc"]
        upper = utc_text(sessions[-1][1]) if sessions else manifest["as_of_utc"]
        prices = [_price_row(row) for row in conn.execute(
            f"""SELECT * FROM replay_prices WHERE reference_at_utc BETWEEN ? AND ?
                AND COALESCE(backfilled_at_utc, captured_at_utc) <= ? AND symbol IN ({placeholders})
                ORDER BY symbol, interval, reference_at_utc, source, data_origin, revision""",
            (lower, upper, manifest["as_of_utc"], *manifest["symbols"]))]
        report, frozen = _freeze_inventory(prices, sessions, calendar, {**manifest, "new_price_revisions": inserted}, run_id)
        conn.executemany("INSERT INTO replay_contracts VALUES (?, ?, ?, ?, ?)", frozen)
        conn.execute("UPDATE replay_runs SET inventory_json = ? WHERE id = ?", (_encoded(report), run_id))
    return report


class YahooReplay:
    def __init__(self, client: httpx.Client, calendar: MarketCalendar):
        self.client = client
        self.calendar = calendar

    def _chart(self, symbol, interval, start, end):
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}"
        params = {"interval": interval, "period1": int(start.timestamp()), "period2": int(end.timestamp()),
                  "includePrePost": "false", "events": "div,splits"}
        try:
            response = self.client.get(url, params=params)
        except (httpx.TimeoutException, httpx.NetworkError):
            response = self.client.get(url, params=params, timeout=12)
        response.raise_for_status()
        data = response.json()["chart"]["result"][0]
        meta = data["meta"]
        if (meta.get("currency") != "USD" or meta.get("exchangeTimezoneName") != "America/New_York"
                or meta.get("instrumentType") not in {"EQUITY", "ETF"}):
            raise ValueError("Expected a USD-priced New York stock or ETF.")
        return data

    @staticmethod
    def _actions(data):
        events = data.get("events", {})
        splits, dividends = {}, defaultdict(float)
        for event in events.get("splits", {}).values():
            factor = float(event["numerator"]) / float(event["denominator"])
            if not isfinite(factor) or factor <= 0:
                raise ValueError("Invalid split factor.")
            splits[_day(datetime.fromtimestamp(event["date"], UTC))] = factor
        for event in events.get("dividends", {}).values():
            amount = float(event["amount"])
            if not isfinite(amount) or amount < 0:
                raise ValueError("Invalid dividend amount.")
            dividends[_day(datetime.fromtimestamp(event["date"], UTC))] += amount
        return splits, dividends

    def _prices(self, data, symbol, interval, splits, dividends, requested, received):
        indicator = data["indicators"].get("adjclose")
        adjusted = dict(zip(data["timestamp"], indicator[0]["adjclose"], strict=True)) if indicator else {}
        for stamp, (opening, high, low, close, volume) in BrokerMarket._rows(data):
            session = self.calendar.session(stamp)
            if session is None:
                continue
            start, finish = session
            opened = start if interval == "1d" else stamp
            reference = finish if interval == "1d" else self.calendar.bar_close(opened)
            available = finish + AVAILABILITY_LAG
            if reference is None or available > min(requested, received):
                continue
            day = _day(stamp)
            factor = prod(ratio for ex_date, ratio in splits.items() if ex_date > day)
            adj = adjusted.get(int(stamp.timestamp()))
            yield ReplayPrice(symbol, interval, YAHOO_SOURCE, "historical_backfill", opened, reference, available,
                              received, None, opening * factor, high * factor, low * factor, close * factor,
                              volume / factor, adj if adj is not None and isfinite(adj) and adj > 0 else None,
                              splits.get(day, 1.0) if interval == "1d" else 1.0,
                              dividends.get(day, 0.0) * factor if interval == "1d" else 0.0)

    def history(self, symbol, start, requested):
        records, errors = [], []
        failures = (httpx.HTTPError, KeyError, ValueError, TypeError, IndexError, OverflowError, OSError,
                    ZeroDivisionError)

        def note(interval, begin, end, error):
            detail = f"HTTP {error.response.status_code}" if isinstance(error, httpx.HTTPStatusError) else str(error)
            errors.append({"symbol": symbol, "interval": interval, "start_utc": utc_text(begin), "end_utc": utc_text(end),
                           "error": f"{type(error).__name__}: {detail}"})

        try:
            data = self._chart(symbol, "1d", start, requested)
            splits, dividends = self._actions(data)
            records = list(self._prices(data, symbol, "1d", splits, dividends, requested, datetime.now(UTC)))
            if not records:
                raise ValueError("No complete daily prices returned.")
        except failures as error:
            note("1d", start, requested, error)
            return [], errors  # Without daily corporate actions the hourly share basis cannot be established.
        floor = max(start, requested - HOURLY_RETENTION + timedelta(hours=1))
        for begin, end in backfill_windows(requested, None, [(floor, requested)]):
            try:
                data = self._chart(symbol, "1h", begin, end)
                block = list(self._prices(data, symbol, "1h", splits, dividends, requested, datetime.now(UTC)))
                records.extend(row for row in block if begin <= row.opened_at_utc < end)
            except failures as error:
                note("1h", begin, end, error)
        return records, errors


def backfill(path, target_symbols, benchmark, sector_symbols, months, multipliers):
    assert_paper_only()
    symbols = sorted(set(target_symbols) | {benchmark} | set(sector_symbols))
    calendar = MarketCalendar()
    requested = datetime.now(UTC)
    today = requested.astimezone(NEW_YORK).date()
    year, month_index = divmod(today.year * 12 + today.month - 1 - months, 12)
    month = month_index + 1
    start_date = date(year, month, min(today.day, monthrange(year, month)[1]))
    start = datetime.combine(start_date, time.min, NEW_YORK)
    sessions = [(opened, closed) for opened, closed in calendar.sessions_between(start, requested)
                if closed + AVAILABILITY_LAG <= requested]
    with httpx.Client(headers={"User-Agent": "Mozilla/5.0 AlphaPulse"}, timeout=8) as client:
        source = YahooReplay(client, calendar)
        with ThreadPoolExecutor(max_workers=4) as pool:
            batches = list(pool.map(lambda symbol: source.history(symbol, start, requested), symbols))
    prices = [row for batch, _ in batches for row in batch]
    manifest = {"requested_months": months, "requested_start_et_date": start_date.isoformat(),
                "last_complete_session_et_date": _day(sessions[-1][1]) if sessions else None,
                "requested_at_utc": utc_text(requested), "as_of_utc": utc_text(datetime.now(UTC)),
                "symbols": symbols, "target_symbols": sorted(target_symbols) or [benchmark], "benchmark": benchmark,
                "sector_symbols": sorted(sector_symbols), "intraday_variance_multipliers": multipliers,
                "received_price_rows": len(prices), "fetch_errors": [error for _, errors in batches for error in errors]}
    return freeze_backfill(path, prices, sessions, calendar, manifest)
