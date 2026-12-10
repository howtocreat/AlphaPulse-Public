"""Yahoo and offline sample inputs for manual execution and chart display."""

from collections import defaultdict
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta
from hashlib import sha256
from math import isfinite, sin
import sqlite3
from threading import Lock
from urllib.parse import quote as url_quote

import httpx

from .broker_sim import BAR_GRACE, Quote, decimal_value, valid_regular_quote
from .market_time import NEW_YORK, UTC, utc_text
from .models import MarketBar
from .storage import ForecastStore


CHART_RANGES = {"1m": 31, "3m": 93, "6m": 186, "1y": 366}
FIELDS = ("open", "high", "low", "close", "volume")
BAR_FIELDS = (*MarketBar.__dataclass_fields__,)
MARKET_SCHEMA = """
CREATE TABLE IF NOT EXISTS sim_execution_bars (
    symbol TEXT NOT NULL, opened_at_utc TEXT NOT NULL, closed_at_utc TEXT NOT NULL,
    captured_at_utc TEXT NOT NULL, open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
    close REAL NOT NULL, volume REAL NOT NULL, history_only INTEGER NOT NULL,
    PRIMARY KEY(symbol, closed_at_utc)
);
CREATE TABLE IF NOT EXISTS chart_daily_bars (
    symbol TEXT NOT NULL, opened_at_utc TEXT NOT NULL, closed_at_utc TEXT NOT NULL,
    captured_at_utc TEXT NOT NULL, open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
    close REAL NOT NULL, volume REAL NOT NULL, history_only INTEGER NOT NULL,
    PRIMARY KEY(symbol, closed_at_utc)
);
CREATE TABLE IF NOT EXISTS chart_daily_fetches (
    symbol TEXT PRIMARY KEY, attempted_at_utc TEXT NOT NULL, complete_through_utc TEXT
);
"""


def quote_payload(quote: Quote | None) -> dict | None:
    if quote is None:
        return None
    return {"price": float(quote.price), "at_utc": utc_text(quote.at), "captured_at_utc": utc_text(quote.captured_at),
            "source": quote.source}


def bar_quote(bar: MarketBar, source="Stored regular-session close") -> Quote:
    return Quote(decimal_value(bar.close), datetime.fromisoformat(bar.closed_at_utc), source,
                 datetime.fromisoformat(bar.captured_at_utc))


def price_row(values):
    try:
        opening, high, low, close, volume = map(float, values)
    except (TypeError, ValueError):
        return None
    if (not all(map(isfinite, (opening, high, low, close, volume))) or volume < 0
            or not 0 < low <= min(opening, close) <= max(opening, close) <= high <= 1_000_000):
        return None
    return opening, high, low, close, volume


class BrokerMarket:
    def __init__(self, store: ForecastStore, calendar, clock, *, sample=False) -> None:
        self.store = store
        self.calendar = calendar
        self.clock = clock
        self.sample = sample
        self.lock = Lock()
        self.opening_lock = Lock()
        self.quotes = {}
        self.probes = {}
        self.opening_retries = {}
        with closing(self._connect()) as conn, conn:
            conn.executescript(MARKET_SCHEMA)

    def _connect(self):
        conn = sqlite3.connect(self.store.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _bars(self, table, symbol, start, end, *, live_only=False):
        with closing(self._connect()) as conn:
            rows = conn.execute(f"""SELECT * FROM {table} WHERE symbol = ? AND closed_at_utc BETWEEN ? AND ?
                                  AND captured_at_utc <= ? AND (? = 0 OR history_only = 0)
                                  ORDER BY closed_at_utc""", (symbol, start, end, end, live_only))
            return [MarketBar(**dict(row)) for row in rows]

    def _store(self, conn, table, bars):
        conn.executemany(f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                         (tuple(getattr(bar, key) for key in BAR_FIELDS) for bar in bars))

    @staticmethod
    def _yahoo(symbol, interval, period, *, timeout=5):
        response = httpx.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{url_quote(symbol, safe='')}",
            params={"interval": interval, "range": period, "includePrePost": "false"},
            headers={"User-Agent": "Mozilla/5.0 AlphaPulse"}, timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()["chart"]["result"][0]
        meta = data["meta"]
        if (meta.get("currency") != "USD" or meta.get("exchangeTimezoneName") != "America/New_York"
                or meta.get("instrumentType") not in {"EQUITY", "ETF"}):
            raise ValueError("Yahoo did not return a U.S. stock or ETF.")
        return data

    @staticmethod
    def _rows(data):
        records = data["indicators"]["quote"][0]
        return [(datetime.fromtimestamp(epoch, UTC), row) for epoch, *values in
                zip(data["timestamp"], *(records[field] for field in FIELDS), strict=True)
                if (row := price_row(values))]

    def quote(self, symbol, now, *, fetch):
        if self.sample:
            session = self.calendar.session(now)
            if session and session[0] <= now < session[1]:
                opened = session[0] + timedelta(hours=(now - session[0]) // timedelta(hours=1))
                sample = self._sample_bar(symbol, opened, self.calendar.bar_close(opened), self._sample_basis(symbol, now))
                return Quote(decimal_value(sample.open), now, "Synthetic sample quote", now)
            return None
        with self.lock:
            cached = self.quotes.get(symbol)
        if not fetch:
            return cached[1] if cached else None
        if cached and now - cached[0] < timedelta(seconds=10):
            return cached[1] if valid_regular_quote(self.calendar.session(now), now, cached[1]) else None
        try:
            meta = self._yahoo(symbol, "1m", "1d", timeout=9)["meta"]
            price = decimal_value(meta["regularMarketPrice"])
            at = datetime.fromtimestamp(meta["regularMarketTime"], UTC)
            result = Quote(price, at, "Yahoo Finance · may be delayed", self.clock())
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, OverflowError, OSError):
            result = None
        with self.lock:
            checked_at = self.clock()
            session = self.calendar.session(checked_at)
            if not valid_regular_quote(session, checked_at, result):
                result = None
            cached = self.quotes.get(symbol)
            previous = cached[1] if cached else None
            if valid_regular_quote(session, checked_at, previous) and (result is None or previous.at > result.at):
                result = previous
            if cached is None and len(self.quotes) >= 256:
                self.quotes.pop(next(iter(self.quotes)))
            self.quotes[symbol] = (checked_at, result)
        return result

    def latest_close(self, symbol, now):
        if self.sample:
            close = self.calendar.latest_bar_close(now)
            opened, end = self.calendar.session(close)
            start = max(opened, opened + timedelta(hours=(close - opened - timedelta(microseconds=1)) // timedelta(hours=1)))
            return bar_quote(self._sample_bar(symbol, start, close, self._sample_basis(symbol, now)), "Synthetic sample close")
        rows = self.store.bars(symbol, utc_text(now), 1)
        timely = self._bars("sim_execution_bars", symbol, utc_text(now - timedelta(days=10)), utc_text(now))
        quote = max([*rows, *timely[-1:]], key=lambda row: row.closed_at_utc, default=None)
        return bar_quote(quote) if quote and quote.closed_at_utc <= utc_text(now) else None

    def _probe(self, symbol, expected, now):
        with self.lock:
            last = self.probes.get(symbol)
            if last and now - last < timedelta(seconds=45):
                return []
            self.probes = {key: at for key, at in self.probes.items() if now - at < BAR_GRACE}
            self.probes[symbol] = now
        try:
            data = self._yahoo(symbol, "1h", "1d")
            captured = self.clock()
            bars = [
                MarketBar(symbol, utc_text(opened), utc_text(expected), utc_text(captured), *values)
                for opened, values in self._rows(data)
                if self.calendar.bar_close(opened) == expected and expected <= captured <= expected + BAR_GRACE
            ]
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, OverflowError, OSError):
            return []
        if bars:
            with closing(self._connect()) as conn, conn:
                self._store(conn, "sim_execution_bars", bars)
        return bars

    def _recover_opening(self, symbol, opened, closed, now):
        key = symbol, opened
        close_key = utc_text(closed)
        with self.opening_lock:
            # Another request may have recovered the bar while this one waited for the lock.
            cached = self._bars("sim_execution_bars", symbol, close_key, utc_text(self.clock()))
            if bar := next((bar for bar in cached if bar.closed_at_utc == close_key), None):
                return bar
            self.opening_retries = {key: at for key, at in self.opening_retries.items() if now - at < BAR_GRACE}
            if key in self.opening_retries and now - self.opening_retries[key] < timedelta(minutes=1):
                return None
            self.opening_retries[key] = now
            try:
                data = self._yahoo(symbol, "1h", "5d")
                captured = self.clock()
                for stamp, values in self._rows(data):
                    if stamp == opened and captured >= closed:
                        bar = MarketBar(symbol, utc_text(opened), close_key, utc_text(captured), *values, True)
                        with closing(self._connect()) as conn, conn:
                            self._store(conn, "sim_execution_bars", [bar])
                        return bar
            except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, OverflowError, OSError):
                return None
        return None

    def execution_inputs(self, pending, held, now, *, fetch=False, opening_orders=None, deferred_openings=None):
        expected = self.calendar.latest_bar_close(now) if pending and fetch and not self.sample else None
        batches, marks = {}, {}
        earliest_session = utc_text(now - BAR_GRACE)
        for symbol, eligible in pending.items():
            # An old GTC order can only use bars captured promptly. Saved timely bars remain available on a restart.
            if self.sample:
                start = max(eligible, utc_text(now - timedelta(days=2)))
                rows = self._sample_hours(symbol, datetime.fromisoformat(start), now)
                basis = self._sample_basis(symbol, now)
                for stamp in sorted((opening_orders or {}).get(symbol, ())):
                    opened = datetime.fromisoformat(stamp)
                    closed = self.calendar.bar_close(opened)
                    if stamp < start and closed and closed <= now:
                        rows.insert(0, self._sample_bar(symbol, opened, closed, basis))
                batches[symbol] = rows
                continue
            as_of = utc_text(self.clock())
            local = self._bars("market_bars", symbol, eligible, as_of, live_only=True)
            sim = self._bars("sim_execution_bars", symbol, eligible, as_of)
            rows = {bar.closed_at_utc: bar for bar in sorted([*local, *sim], key=lambda bar: bar.captured_at_utc, reverse=True)
                    if not bar.history_only
                    and datetime.fromisoformat(bar.captured_at_utc) <= datetime.fromisoformat(bar.closed_at_utc) + BAR_GRACE}
            if expected and earliest_session <= utc_text(expected) and utc_text(expected) not in rows:
                session_open, _ = self.calendar.session(expected)
                opened = session_open + timedelta(hours=(expected - session_open - timedelta(microseconds=1)) // timedelta(hours=1))
                if eligible <= utc_text(opened):
                    rows.update((bar.closed_at_utc, bar) for bar in self._probe(symbol, expected, now))
            for stamp in sorted((opening_orders or {}).get(symbol, ())):
                opened = datetime.fromisoformat(stamp)
                closed = self.calendar.bar_close(opened)
                if not closed or closed > now or utc_text(closed) in rows:
                    continue
                close_key = utc_text(closed)
                # Keep backfilled opening bars marked history-only even when they arrived promptly.
                with closing(self._connect()) as conn:
                    row = conn.execute("""SELECT * FROM market_bars WHERE symbol = ? AND closed_at_utc = ?
                                          AND captured_at_utc <= ?""", (symbol, close_key, as_of)).fetchone()
                history = [*sim, MarketBar(**dict(row))] if row else sim
                recovered = min((bar for bar in history if bar.opened_at_utc == stamp and bar.closed_at_utc == close_key),
                                key=lambda bar: bar.captured_at_utc, default=None)
                if recovered is None and now > closed + BAR_GRACE:
                    recovered = self._recover_opening(symbol, opened, closed, now)
                if recovered:
                    rows[close_key] = MarketBar(**{**asdict(recovered), "history_only": True})
                elif deferred_openings is not None:
                    _, recovery_close = self.calendar.next_session_bounds(opened)
                    if now < recovery_close + BAR_GRACE:
                        deferred_openings.add((symbol, stamp))
            batches[symbol] = [rows[key] for key in sorted(rows)]
        for symbol in held | set(pending):
            if quote := self.latest_close(symbol, self.clock()):
                marks[symbol] = quote
        return batches, marks

    def _sample_basis(self, symbol, now):
        seeded = self.store.bars(symbol, utc_text(now), 1)
        return seeded[-1].close if seeded else None

    @staticmethod
    def _sample_bar(symbol, opened, closed, basis):
        seed = int.from_bytes(sha256(symbol.encode()).digest()[:2]) % 220
        index = opened.timestamp() / 3600
        trend = (index / 24 % 180) / 24
        base = (basis if basis is not None else 52 + seed) + trend + 3 * sin(index / 61 + seed)
        opening = round(base + 0.8 * sin(index / 2), 4)
        finish = round(base + 0.8 * sin(index / 2 + 0.5), 4)
        return MarketBar(symbol, utc_text(opened), utc_text(closed), utc_text(closed),
                         opening, max(opening, finish) + 0.39, min(opening, finish) - 0.31, finish,
                         int(16000 + 4900 * sin(index / 9 + seed)))

    def _sample_hours(self, symbol, start, now):
        basis = self._sample_basis(symbol, now)
        return [self._sample_bar(symbol, opened, closed, basis)
                for opened, closed in self.calendar.bars_between(start, now)]

    def _daily_history(self, symbol, now):
        session = self.calendar.session(now)
        expected = session[1] if session and now >= session[1] + BAR_GRACE else self.calendar.latest_bar_close(
            session[0] if session else now)
        end = utc_text(expected)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            state = conn.execute("SELECT * FROM chart_daily_fetches WHERE symbol = ?", (symbol,)).fetchone()
            if state and (state["complete_through_utc"] == end or
                          now - datetime.fromisoformat(state["attempted_at_utc"]) < timedelta(minutes=3)):
                return
            conn.execute("""INSERT INTO chart_daily_fetches VALUES (?, ?, NULL) ON CONFLICT(symbol)
                            DO UPDATE SET attempted_at_utc = excluded.attempted_at_utc""", (symbol, utc_text(now)))
        try:
            data = self._yahoo(symbol, "1d", "1y")
            captured = self.clock()
            bars = []
            for at, values in self._rows(data):
                bounds = self.calendar.session(at)
                if bounds and bounds[1] <= min(expected, captured):
                    bars.append(MarketBar(symbol, utc_text(bounds[0]), utc_text(bounds[1]), utc_text(captured), *values, True))
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, OverflowError, OSError):
            return
        with closing(self._connect()) as conn, conn:
            self._store(conn, "chart_daily_bars", bars)
            conn.execute("UPDATE chart_daily_fetches SET complete_through_utc = ? WHERE symbol = ?",
                         (max((bar.closed_at_utc for bar in bars), default=None), symbol))

    def chart(self, symbol, interval, span, now):
        start = now - timedelta(days=CHART_RANGES[span])
        warmup = start - timedelta(days=35)
        if self.sample:
            hours_by_close = {bar.closed_at_utc: bar for bar in self._sample_hours(symbol, warmup, now)}
            hours_by_close.update((bar.closed_at_utc, bar) for bar in
                                  self._bars("market_bars", symbol, utc_text(warmup), utc_text(now)))
            hours = [hours_by_close[key] for key in sorted(hours_by_close)]
        else:
            hours = self._bars("market_bars", symbol, utc_text(warmup), utc_text(now))
        rows = [(bar, True, "sample" if self.sample else "hourly") for bar in hours]
        if interval == "1d":
            sessions = defaultdict(list)
            for bar in hours:
                session = self.calendar.session(datetime.fromisoformat(bar.opened_at_utc))
                if session:
                    sessions[session].append(bar)
            daily = {}
            if not self.sample:
                self._daily_history(symbol, now)
                daily = {bar.opened_at_utc: (bar, True, "daily_cache") for bar in
                         self._bars("chart_daily_bars", symbol, utc_text(warmup), utc_text(self.clock()))}
            for (opened, closed), bars in sessions.items():
                expected_ends = [utc_text(at) for at in self.calendar.session_bar_closes(opened, closed)]
                complete = [bar.closed_at_utc for bar in bars] == expected_ends
                key = utc_text(opened)
                if complete or key not in daily:
                    aggregate = MarketBar(symbol, key, bars[-1].closed_at_utc,
                                          max(bar.captured_at_utc for bar in bars), bars[0].open,
                                          max(bar.high for bar in bars), min(bar.low for bar in bars),
                                          bars[-1].close, sum(bar.volume for bar in bars), True)
                    daily[key] = (aggregate, complete, "sample" if self.sample else "hourly_aggregate")
            rows = [daily[key] for key in sorted(daily)]

        candles, closes = [], []
        prev_session = None
        value = volume = 0
        for bar, complete, source in rows:
            session = datetime.fromisoformat(bar.opened_at_utc).astimezone(NEW_YORK).date().isoformat()
            if session != prev_session:
                value = volume = 0
                prev_session = session
            closes.append(bar.close)
            previous = closes[-2] if len(closes) > 1 else bar.open
            value += (bar.high + bar.low + bar.close) * bar.volume / 3
            volume += bar.volume
            if bar.closed_at_utc >= utc_text(start):
                candles.append({**asdict(bar), "session_date": session, "complete": complete, "source": source,
                                "change_pct": bar.close / previous - 1,
                                "ma5": sum(closes[-5:]) / 5 if len(closes) >= 5 else None,
                                "ma20": sum(closes[-20:]) / 20 if len(closes) >= 20 else None,
                                "vwap": value / volume if interval == "1h" and volume else None})
        return candles, utc_text(start)
