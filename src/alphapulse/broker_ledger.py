"""SQLite persistence for manual paper seasons. Forecast and model ledgers are separate."""

from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal
import json
from pathlib import Path
import sqlite3

from .broker_sim import (
    BAR_GRACE, ZERO, Quote, SimConflict, SimError, Terms, Ticket, Trade, cents,
    market_reference, match_bar, order_window, settlement_date, size_trade, valid_regular_quote,
)
from .engine import assert_paper_only
from .market_time import NEW_YORK, MarketCalendar, utc_text
from .models import MarketBar


# Decimal quantities and USD are stored as text to avoid floating-point ledger drift.
SCHEMA = """
CREATE TABLE IF NOT EXISTS sim_accounts (
    id INTEGER PRIMARY KEY, started_at_utc TEXT NOT NULL, ended_at_utc TEXT,
    initial_cash TEXT NOT NULL, settled_cash TEXT NOT NULL, fee_plan TEXT NOT NULL,
    slippage_bps TEXT NOT NULL, sec_per_million TEXT NOT NULL,
    peak_equity TEXT NOT NULL, max_drawdown TEXT NOT NULL DEFAULT '0'
);
CREATE UNIQUE INDEX IF NOT EXISTS sim_active_season ON sim_accounts ((1)) WHERE ended_at_utc IS NULL;
CREATE TABLE IF NOT EXISTS sim_orders (
    id INTEGER PRIMARY KEY, account_id INTEGER NOT NULL REFERENCES sim_accounts(id),
    client_order_id TEXT, symbol TEXT NOT NULL, side TEXT NOT NULL, kind TEXT NOT NULL,
    tif TEXT NOT NULL, unit TEXT NOT NULL, size TEXT NOT NULL, limit_price TEXT,
    created_at_utc TEXT NOT NULL, eligible_at_utc TEXT NOT NULL, expires_at_utc TEXT,
    quantity TEXT, reserved_cash TEXT NOT NULL, reserved_shares TEXT NOT NULL,
    status TEXT NOT NULL, updated_at_utc TEXT NOT NULL, reason TEXT,
    UNIQUE (account_id, client_order_id)
);
CREATE INDEX IF NOT EXISTS sim_order_status ON sim_orders(account_id, status, symbol);
CREATE TABLE IF NOT EXISTS sim_fills (
    order_id INTEGER PRIMARY KEY REFERENCES sim_orders(id), account_id INTEGER NOT NULL REFERENCES sim_accounts(id),
    symbol TEXT NOT NULL, side TEXT NOT NULL, executed_at_utc TEXT NOT NULL,
    price_at_utc TEXT NOT NULL, captured_at_utc TEXT NOT NULL, recorded_at_utc TEXT NOT NULL, bar_opened_at_utc TEXT,
    source TEXT NOT NULL, trade_json TEXT NOT NULL, realized_pnl TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sim_fills_symbol ON sim_fills(account_id, symbol, executed_at_utc);
CREATE TABLE IF NOT EXISTS sim_settlements (
    order_id INTEGER PRIMARY KEY REFERENCES sim_fills(order_id), account_id INTEGER NOT NULL REFERENCES sim_accounts(id),
    settle_date TEXT NOT NULL, original_cash TEXT NOT NULL, remaining_cash TEXT NOT NULL, settled_at_utc TEXT
);
CREATE TABLE IF NOT EXISTS sim_positions (
    account_id INTEGER NOT NULL REFERENCES sim_accounts(id), symbol TEXT NOT NULL,
    shares TEXT NOT NULL, basis TEXT NOT NULL, mark TEXT NOT NULL, mark_at_utc TEXT NOT NULL,
    PRIMARY KEY (account_id, symbol)
);
CREATE TABLE IF NOT EXISTS sim_share_locks (
    order_id INTEGER PRIMARY KEY REFERENCES sim_fills(order_id), account_id INTEGER NOT NULL REFERENCES sim_accounts(id),
    symbol TEXT NOT NULL, shares TEXT NOT NULL, release_date TEXT NOT NULL
);
"""

DEFAULT_CASH = Decimal("10000.00")
ORDER_NUMBERS = ("size", "limit_price", "quantity", "reserved_cash", "reserved_shares")


def _ticket(row) -> Ticket:
    return Ticket(row["symbol"], row["side"], row["kind"], row["tif"], row["unit"],
                  Decimal(row["size"]), Decimal(row["limit_price"]) if row["limit_price"] is not None else None)


def _order_view(row) -> dict:
    return {**dict(row), **{key: float(row[key]) if row[key] is not None else None for key in ORDER_NUMBERS}}


def trade_view(trade: Trade) -> dict:
    return {key: float(value) for key, value in {**asdict(trade), "fees": trade.fees}.items()}


def _fill_view(row) -> dict:
    data = dict(row)
    data.update({key: float(value) for key, value in json.loads(data.pop("trade_json")).items()})
    data["realized_pnl"] = float(data["realized_pnl"])
    return data


class SimLedger:
    def __init__(self, path: Path, calendar: MarketCalendar) -> None:
        assert_paper_only()
        self.path = path
        self.calendar = calendar
        with self._transaction(write=False) as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _transaction(self, *, write: bool = True):
        with closing(sqlite3.connect(self.path, timeout=15)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn

    def _active(self, conn, now, account_id=None):
        row = conn.execute("SELECT * FROM sim_accounts WHERE ended_at_utc IS NULL").fetchone()
        if row is None:
            self._create(conn, now, DEFAULT_CASH, Terms())
            row = conn.execute("SELECT * FROM sim_accounts WHERE ended_at_utc IS NULL").fetchone()
        if account_id is not None and account_id != row["id"]:
            raise SimConflict("Your active season has changed. Refresh the trading desk and try again.")
        return row

    @staticmethod
    def _create(conn, now, cash, terms):
        return conn.execute("""INSERT INTO sim_accounts (started_at_utc, initial_cash, settled_cash, fee_plan,
                            slippage_bps, sec_per_million, peak_equity) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                            (utc_text(now), str(cash), str(cash), terms.fee_plan,
                             str(terms.slippage_bps), str(terms.sec_per_million), str(cash))).lastrowid

    @staticmethod
    def _terms(account):
        return Terms(account["fee_plan"], Decimal(account["slippage_bps"]), Decimal(account["sec_per_million"]))

    @staticmethod
    def _cash(conn, account_id):
        return Decimal(conn.execute("SELECT settled_cash FROM sim_accounts WHERE id = ?", (account_id,)).fetchone()[0])

    @staticmethod
    def _unsettled(conn, account_id):
        return conn.execute("""SELECT * FROM sim_settlements WHERE account_id = ? AND settled_at_utc IS NULL
                               ORDER BY settle_date, order_id""", (account_id,)).fetchall()

    @staticmethod
    def _orders(conn, account_id):
        return conn.execute("SELECT * FROM sim_orders WHERE account_id = ? AND status = 'OPEN' ORDER BY id",
                            (account_id,)).fetchall()

    @staticmethod
    def _position(conn, account_id, symbol):
        return conn.execute("SELECT * FROM sim_positions WHERE account_id = ? AND symbol = ?",
                            (account_id, symbol)).fetchone()

    @staticmethod
    def _locked(conn, account_id, symbol, now):
        date = now.astimezone(NEW_YORK).date().isoformat()
        return sum((Decimal(row[0]) for row in conn.execute(
            "SELECT shares FROM sim_share_locks WHERE account_id = ? AND symbol = ? AND release_date > ?",
            (account_id, symbol, date))), ZERO)

    def _settle(self, conn, account_id, now):
        today = now.astimezone(NEW_YORK).date().isoformat()
        due = [row for row in self._unsettled(conn, account_id) if row["settle_date"] <= today]
        if due:
            cash = self._cash(conn, account_id) + sum(Decimal(row["remaining_cash"]) for row in due)
            conn.execute("UPDATE sim_accounts SET settled_cash = ? WHERE id = ?", (str(cash), account_id))
            conn.executemany("UPDATE sim_settlements SET settled_at_utc = ? WHERE order_id = ?",
                             ((utc_text(now), row["order_id"]) for row in due))

    def _available(self, conn, account_id, exclude=None):
        settled = self._cash(conn, account_id)
        unsettled = sum((Decimal(row["remaining_cash"]) for row in self._unsettled(conn, account_id)), ZERO)
        reserved = sum((Decimal(row["reserved_cash"]) for row in self._orders(conn, account_id) if row["id"] != exclude), ZERO)
        return settled, unsettled, reserved

    def _check_sell(self, conn, account_id, symbol, quantity, now, exclude=None):
        position = self._position(conn, account_id, symbol)
        held = Decimal(position["shares"]) if position else ZERO
        reserved = sum((Decimal(row["reserved_shares"]) for row in self._orders(conn, account_id)
                        if row["symbol"] == symbol and row["id"] != exclude), ZERO)
        if quantity > held - reserved:
            raise SimError("Not enough available shares. This cash account cannot sell short or reuse shares in an open order.")
        if quantity > held - reserved - self._locked(conn, account_id, symbol, now):
            raise SimError("Good faith violation guard: wait for the earlier sale to settle before selling shares bought "
                           "with those proceeds. See the T+1 date in Positions.")

    def _spend(self, conn, account_id, total):
        settled = self._cash(conn, account_id)
        from_settled = min(total, settled)
        conn.execute("UPDATE sim_accounts SET settled_cash = ? WHERE id = ?", (str(settled - from_settled), account_id))
        need = total - from_settled
        release = None
        for row in self._unsettled(conn, account_id):
            if not need:
                break
            available = Decimal(row["remaining_cash"])
            used = min(need, available)
            if used:
                conn.execute("UPDATE sim_settlements SET remaining_cash = ? WHERE order_id = ?",
                             (str(available - used), row["order_id"]))
                release = row["settle_date"]
                need -= used
        assert need == ZERO
        return release

    def _prepare(self, conn, account, ticket, now, quote, fallback):
        terms = self._terms(account)
        reference = max((candidate for candidate in (quote, fallback) if candidate and candidate.captured_at <= now),
                        key=lambda candidate: candidate.at, default=None)
        if ticket.kind == "MARKET":
            reference = market_reference(self.calendar, now, quote)
        elif ticket.kind == "LIMIT":
            reference = Quote(ticket.limit_price, now, "Limit price", now)
        if reference is None and (ticket.side != "BUY" or ticket.unit != "usd"):
            raise SimError("A reference price is needed to size this opening order. Try a limit order or a dollar buy.")
        trade = size_trade(ticket, reference.price, terms) if reference else None
        reserve = ZERO
        warning = None
        if ticket.side == "BUY":
            settled, unsettled, reserved = self._available(conn, account["id"])
            required = ticket.size if ticket.kind != "MARKET" and ticket.unit == "usd" else trade.cash
            if required > settled + unsettled - reserved:
                raise SimError("Insufficient buying power. Cash reserved for open orders is unavailable.")
            if required > max(ZERO, settled - reserved):
                warning = "This order may use unsettled cash. Shares bought with it are locked until the earlier sale settles."
            if ticket.kind != "MARKET":
                reserve = required
        else:
            self._check_sell(conn, account["id"], ticket.symbol, trade.shares, now)
        return trade, reference, reserve, warning

    def _record_fill(self, conn, account, order_id, ticket, trade, quote, executed, now, bar_open=None):
        account_id = account["id"]
        position = self._position(conn, account_id, ticket.symbol)
        held = Decimal(position["shares"]) if position else ZERO
        basis = Decimal(position["basis"]) if position else ZERO
        realized = ZERO
        release = due = None
        if ticket.side == "BUY":
            settled, unsettled, reserved = self._available(conn, account_id, exclude=order_id)
            if trade.cash > settled + unsettled - reserved:
                raise SimError("Insufficient buying power at the fill price, including the opening gap and fees.")
            release = self._spend(conn, account_id, trade.cash)
            held += trade.shares
            basis += trade.cash
        else:
            self._check_sell(conn, account_id, ticket.symbol, trade.shares, executed, exclude=order_id)
            removed = basis if trade.shares == held else cents(basis * trade.shares / held)
            held -= trade.shares
            basis -= removed
            realized = trade.cash - removed
            due = settlement_date(self.calendar, executed)

        mark_at = utc_text(quote.at)
        mark = str(quote.price)
        if position and position["mark_at_utc"] > mark_at:
            mark_at, mark = position["mark_at_utc"], position["mark"]
        conn.execute("""INSERT INTO sim_positions VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(account_id, symbol) DO UPDATE SET shares = excluded.shares, basis = excluded.basis,
                        mark = excluded.mark, mark_at_utc = excluded.mark_at_utc""",
                     (account_id, ticket.symbol, str(held), str(basis), mark, mark_at))
        conn.execute("INSERT INTO sim_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (order_id, account_id, ticket.symbol, ticket.side, utc_text(executed), utc_text(quote.at),
                      utc_text(quote.captured_at), utc_text(now), bar_open, quote.source,
                      json.dumps({**asdict(trade), "fees": trade.fees}, default=str), str(realized)))
        if due:
            conn.execute("INSERT INTO sim_settlements VALUES (?, ?, ?, ?, ?, NULL)",
                         (order_id, account_id, due, str(trade.cash), str(trade.cash)))
        if release:
            conn.execute("INSERT INTO sim_share_locks VALUES (?, ?, ?, ?, ?)",
                         (order_id, account_id, ticket.symbol, str(trade.shares), release))
        self._close_order(conn, order_id, "FILLED", now)

    @staticmethod
    def _close_order(conn, order_id, status, now, reason=None):
        conn.execute("""UPDATE sim_orders SET status = ?, updated_at_utc = ?, reason = ?,
                        reserved_cash = '0', reserved_shares = '0' WHERE id = ?""",
                     (status, utc_text(now), reason, order_id))

    def _sync(self, conn, account, now, bars, marks, deferred_openings):
        account_id = account["id"]
        orders = self._orders(conn, account_id)
        candidates = []
        for order in orders:
            ticket = _ticket(order)
            start = datetime.fromisoformat(order["eligible_at_utc"])
            created = datetime.fromisoformat(order["created_at_utc"])
            end = datetime.fromisoformat(order["expires_at_utc"]) if order["expires_at_utc"] else None
            for bar in bars.get(ticket.symbol, ()):
                match = match_bar(self.calendar, ticket, bar, start, end, now, created=created)
                if match:
                    ref, executed = match
                    candidates.append((bar.captured_at_utc, executed, order["id"], order, ticket, ref, bar.opened_at_utc))
                    break
        for captured, executed, order_id, order, ticket, ref, bar_open in sorted(candidates, key=lambda item: item[:3]):
            receipt = datetime.fromisoformat(captured)
            self._settle(conn, account_id, receipt)
            try:
                qty = Decimal(order["quantity"]) if order["quantity"] is not None else None
                trade = size_trade(ticket, ref, self._terms(account), qty)
                self._record_fill(conn, account, order_id, ticket, trade,
                                  Quote(ref, executed, "Regular-session 1H bar", receipt), executed, now, bar_open)
            except SimError as error:
                self._close_order(conn, order_id, "REJECTED", now, str(error))

        for order in self._orders(conn, account_id):
            expires = order["expires_at_utc"]
            if expires and now >= datetime.fromisoformat(expires) + BAR_GRACE:
                if order["kind"] == "MOO" and (order["symbol"], order["eligible_at_utc"]) in deferred_openings:
                    continue
                reason = ("The scheduled opening bar was unavailable." if order["kind"] == "MOO"
                          else "The Day order ended without an eligible fill.")
                self._close_order(conn, order["id"], "EXPIRED", now, reason)
        self._settle(conn, account_id, now)
        for symbol, quote in marks.items():
            if quote.at <= quote.captured_at <= now and quote.price > ZERO:
                conn.execute("""UPDATE sim_positions SET mark = ?, mark_at_utc = ? WHERE account_id = ? AND symbol = ?
                                AND mark_at_utc <= ?""",
                             (str(quote.price), utc_text(quote.at), account_id, symbol, utc_text(quote.at)))
        self._checkpoint(conn, account_id)

    def _checkpoint(self, conn, account_id):
        equity = self._cash(conn, account_id)
        equity += sum((Decimal(row["remaining_cash"]) for row in self._unsettled(conn, account_id)), ZERO)
        equity += sum((cents(Decimal(row["shares"]) * Decimal(row["mark"])) for row in conn.execute(
            "SELECT shares, mark FROM sim_positions WHERE account_id = ?", (account_id,))), ZERO)
        account = conn.execute("SELECT peak_equity, max_drawdown FROM sim_accounts WHERE id = ?", (account_id,)).fetchone()
        peak = max(equity, Decimal(account["peak_equity"]))
        drawdown = max(Decimal(account["max_drawdown"]), 1 - equity / peak)
        if (peak, drawdown) != (Decimal(account["peak_equity"]), Decimal(account["max_drawdown"])):
            conn.execute("UPDATE sim_accounts SET peak_equity = ?, max_drawdown = ? WHERE id = ?",
                         (str(peak), str(drawdown), account_id))
        return equity, drawdown

    def targets(self, *, opening_orders=None):
        """Return market data needs without opening an account or mutating the ledger."""
        with self._transaction(write=False) as conn:
            conn.execute("BEGIN")
            account = conn.execute("SELECT id FROM sim_accounts WHERE ended_at_utc IS NULL").fetchone()
            if account is None:
                return {}, set()
            pending = {}
            for row in self._orders(conn, account["id"]):
                pending.setdefault(row["symbol"], row["eligible_at_utc"])
                if (opening_orders is not None and row["kind"] == "MOO"
                        and row["created_at_utc"] < row["eligible_at_utc"]):
                    opening_orders.setdefault(row["symbol"], set()).add(row["eligible_at_utc"])
            held = {row["symbol"] for row in conn.execute("SELECT * FROM sim_positions WHERE account_id = ?", (account["id"],))
                    if Decimal(row["shares"]) > ZERO}
            return pending, held

    def synchronize(self, now, bars, marks, *, deferred_openings=()):
        with self._transaction() as conn:
            self._sync(conn, self._active(conn, now), now, bars, marks, deferred_openings)

    def preview(self, account_id, ticket, now, quote=None, fallback=None):
        with self._transaction() as conn:
            account = self._active(conn, now, account_id)
            self._settle(conn, account["id"], now)
            trade, reference, reserve, warning = self._prepare(conn, account, ticket, now, quote, fallback)
            return {"trade": trade_view(trade) if trade else None, "reserved_cash": float(reserve),
                    "source": reference.source if reference else None,
                    "price_at_utc": utc_text(reference.at) if reference else None, "warning": warning}

    def place(self, account_id, ticket, now, quote=None, fallback=None, client_order_id=None):
        with self._transaction() as conn:
            account = self._active(conn, now, account_id)
            if client_order_id:
                existing = conn.execute("SELECT * FROM sim_orders WHERE account_id = ? AND client_order_id = ?",
                                        (account_id, client_order_id)).fetchone()
                if existing:
                    if _ticket(existing) != ticket:
                        raise SimConflict("This order key was already used for a different ticket.")
                    return _order_view(existing)
            self._settle(conn, account_id, now)
            trade, reference, reserve, warning = self._prepare(conn, account, ticket, now, quote, fallback)
            start, close = order_window(self.calendar, ticket, now)
            fixed_qty = trade.shares if trade and (ticket.side == "SELL" or ticket.unit == "shares") else None
            locked = trade.shares if ticket.side == "SELL" else ZERO
            at = utc_text(now)
            order_id = conn.execute("""INSERT INTO sim_orders (account_id, client_order_id, symbol, side, kind, tif,
                unit, size, limit_price, created_at_utc, eligible_at_utc, expires_at_utc, quantity, reserved_cash,
                reserved_shares, status, updated_at_utc, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)""",
                (account_id, client_order_id, ticket.symbol, ticket.side, ticket.kind, ticket.tif, ticket.unit,
                 str(ticket.size), str(ticket.limit_price) if ticket.limit_price is not None else None,
                 at, utc_text(start), utc_text(close) if close else None, str(fixed_qty) if fixed_qty is not None else None,
                 str(reserve), str(locked), at, warning)).lastrowid
            if ticket.kind == "MARKET":
                self._record_fill(conn, account, order_id, ticket, trade, reference, now, now)
                self._checkpoint(conn, account_id)
            return _order_view(conn.execute("SELECT * FROM sim_orders WHERE id = ?", (order_id,)).fetchone())

    def cancel(self, account_id, order_id, now, bars, marks, *, deferred_openings=()):
        with self._transaction() as conn:
            account = self._active(conn, now, account_id)
            self._sync(conn, account, now, bars, marks, deferred_openings)
            order = conn.execute("SELECT * FROM sim_orders WHERE id = ? AND account_id = ?", (order_id, account_id)).fetchone()
            if order is not None and order["status"] == "OPEN":
                self._close_order(conn, order_id, "CANCELED", now, "Canceled by you.")
                return _order_view(conn.execute("SELECT * FROM sim_orders WHERE id = ?", (order_id,)).fetchone())
        raise SimConflict("This order is no longer open in the current season.")

    def reset(self, account_id, cash, terms, now, bars, marks, *, deferred_openings=()):
        if not Decimal("0.01") <= cash <= 100_000_000 or cash != cents(cash):
            raise SimError("Enter initial cash from $0.01 to $100,000,000 with up to two decimals.")
        with self._transaction() as conn:
            account = self._active(conn, now, account_id)
            self._sync(conn, account, now, bars, marks, deferred_openings)
            for order in self._orders(conn, account_id):
                self._close_order(conn, order["id"], "CANCELED", now, "Season ended.")
            conn.execute("UPDATE sim_accounts SET ended_at_utc = ? WHERE id = ?", (utc_text(now), account_id))
            return self._create(conn, now, cash, terms)

    def view(self, now, bars, marks, season_id=None, *, quotes=None, deferred_openings=()):
        with self._transaction() as conn:
            active = self._active(conn, now)
            self._sync(conn, active, now, bars, marks, deferred_openings)
            account = conn.execute("SELECT * FROM sim_accounts WHERE id = ?", (season_id or active["id"],)).fetchone()
            if account is None:
                raise SimError("That paper season was not found.")
            account_id = account["id"]
            is_active = account_id == active["id"]
            recorded_at = now if is_active else datetime.fromisoformat(account["ended_at_utc"])
            settled, unsettled, reserved = self._available(conn, account_id)
            rows = conn.execute("SELECT * FROM sim_positions WHERE account_id = ? ORDER BY symbol", (account_id,))
            positions = []
            orders = self._orders(conn, account_id)
            session = self.calendar.session(now) if is_active and quotes else None
            for row in rows:
                quantity, basis, mark = map(Decimal, (row["shares"], row["basis"], row["mark"]))
                if not quantity:
                    continue
                mark_at = row["mark_at_utc"]
                quote = quotes.get(row["symbol"]) if session else None
                if valid_regular_quote(session, now, quote) and utc_text(quote.at) >= mark_at:
                    mark, mark_at = quote.price, utc_text(quote.at)
                value = cents(quantity * mark)
                locked = self._locked(conn, account_id, row["symbol"], recorded_at)
                shares_reserved = sum((Decimal(order["reserved_shares"]) for order in orders
                                       if order["symbol"] == row["symbol"]), ZERO)
                release = conn.execute("""SELECT MAX(release_date) FROM sim_share_locks WHERE account_id = ?
                                        AND symbol = ?""", (account_id, row["symbol"])).fetchone()[0] if locked else None
                positions.append({"symbol": row["symbol"], "shares": float(quantity), "avg_cost": float(basis / quantity),
                                  "mark": float(mark), "mark_at_utc": mark_at, "value": float(value),
                                  "unrealized_pnl": float(value - basis), "locked_shares": float(locked),
                                  "release_date": release, "reserved_shares": float(shares_reserved),
                                  "available_shares": float(quantity - locked - shares_reserved)})
            fills = [_fill_view(row) for row in conn.execute(
                """SELECT f.*, s.settle_date, l.release_date FROM sim_fills f
                   LEFT JOIN sim_settlements s USING(order_id) LEFT JOIN sim_share_locks l USING(order_id)
                   WHERE f.account_id = ? ORDER BY executed_at_utc DESC, order_id DESC""", (account_id,))]
            costs = {}
            for fill in fills:
                totals = costs.setdefault(fill["symbol"], dict.fromkeys(("realized_pnl", "fees", "slippage"), 0.0))
                for key in totals:
                    totals[key] += fill[key]
            for position in positions:
                position.update(costs[position["symbol"]])
            equity = float(settled + unsettled) + sum(row["value"] for row in positions)
            initial = float(account["initial_cash"])
            return {
                "id": account_id, "active_id": active["id"], "started_at_utc": account["started_at_utc"],
                "ended_at_utc": account["ended_at_utc"], "initial_cash": initial,
                "seasons": [dict(row) for row in conn.execute(
                    "SELECT id, started_at_utc, ended_at_utc FROM sim_accounts ORDER BY id DESC")],
                "terms": {key: str(value) for key, value in asdict(self._terms(account)).items()},
                "settled_cash": float(max(ZERO, settled - reserved)),
                "unsettled_cash": float(unsettled - max(ZERO, reserved - settled)),
                "reserved_cash": float(reserved), "buying_power": float(settled + unsettled - reserved),
                "settlements": [{"order_id": row["order_id"], "settle_date": row["settle_date"],
                                 "original_cash": float(row["original_cash"]), "remaining_cash": float(row["remaining_cash"])}
                                for row in self._unsettled(conn, account_id)],
                "positions": positions, "orders": [_order_view(row) for row in conn.execute(
                    "SELECT * FROM sim_orders WHERE account_id = ? ORDER BY id DESC", (account_id,))],
                "fills": fills, "equity": equity, "return_pct": equity / initial - 1,
                "max_drawdown": float(account["max_drawdown"]),
                "fees": sum(row["fees"] for row in fills), "slippage": sum(row["slippage"] for row in fills),
                "realized_pnl": sum(row["realized_pnl"] for row in fills),
                "unrealized_pnl": sum(row["unrealized_pnl"] for row in positions),
            }

    def chart_overlay(self, symbol, cutoff):
        with self._transaction(write=False) as conn:
            conn.execute("BEGIN")
            account = conn.execute("SELECT id FROM sim_accounts WHERE ended_at_utc IS NULL").fetchone()
            if not account:
                return [], None
            position = self._position(conn, account["id"], symbol)
            avg_cost = None
            if position and Decimal(position["shares"]) > ZERO:
                avg_cost = float(Decimal(position["basis"]) / Decimal(position["shares"]))
            fills = [_fill_view(row) for row in conn.execute(
                """SELECT * FROM sim_fills WHERE account_id = ? AND symbol = ? AND executed_at_utc >= ?
                   ORDER BY executed_at_utc, order_id""", (account["id"], symbol, cutoff))]
            return fills, avg_cost
