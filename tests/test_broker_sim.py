from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.broker_ledger import SimLedger
from alphapulse.broker_market import BrokerMarket
from alphapulse.broker_sim import Quote, SimConflict, SimError, Terms, Ticket, market_reference, match_bar, size_trade
from alphapulse.market_time import MarketCalendar, utc_text
from alphapulse.models import MarketBar
from alphapulse.storage import ForecastStore


D = Decimal


def at(value):
    return datetime.fromisoformat(value.replace(" ", "T") + ":00Z")


def ticket(side="BUY", kind="MARKET", size="1", *, symbol="ABC", unit="shares", limit=None, tif="DAY"):
    return Ticket(symbol, side, kind, tif, unit, D(size), D(limit) if limit else None)


def quote(now, price="100", *, minutes=0, source="Test quote"):
    return Quote(D(price), now - timedelta(minutes=minutes), source, now)


def bar(opened, *, o=100, high=105, low=95, c=102, minutes=60, lag=5, history=False, symbol="ABC"):
    closed = opened + timedelta(minutes=minutes)
    return MarketBar(symbol, utc_text(opened), utc_text(closed), utc_text(closed + timedelta(minutes=lag)),
                     o, high, low, c, 1234, history)


def yahoo_bars(openings, market_time):
    return {"timestamp": [int(stamp.timestamp()) for stamp in openings],
            "meta": {"regularMarketPrice": 100, "regularMarketTime": int(market_time.timestamp())},
            "indicators": {"quote": [{key: [value] * len(openings) for key, value in
                                     zip(("open", "high", "low", "close", "volume"), (100, 105, 95, 102, 1234))}]}}


class SimLedgerTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "paper.db"
        self.calendar = MarketCalendar()
        self.ledger = SimLedger(self.path, self.calendar)
        self.now = at("2026-12-10 15:45")
        self.account = self.view()["id"]

    def view(self, now=None, bars=None):
        return self.ledger.view(now or self.now, bars or {}, {})

    def configure(self, cash="10000", terms=None):
        self.account = self.ledger.reset(self.account, D(cash), terms or Terms(), self.now, {}, {})

    def place(self, req, now=None, price="100", key=None):
        now = now or self.now
        return self.ledger.place(self.account, req, now, quote(now, price), client_order_id=key)

    def test_market_buy_sell_costs_weighted_average_and_reopen(self):
        self.configure(terms=Terms("ibkr_tiered_style"))
        first = self.place(ticket(size="10"))
        self.assertEqual(first["status"], "FILLED")
        snap = self.view()
        fill, = snap["fills"]
        self.assertEqual((fill["price"], fill["gross"], fill["slippage"], fill["commission"], fill["cash"]),
                         (100.05, 1000.50, 0.50, 1.00, 1001.50))
        self.assertEqual(snap["positions"][0]["avg_cost"], 100.15)
        self.place(ticket(size="10"), price="200")
        self.ledger = SimLedger(self.path, self.calendar)
        self.assertEqual(self.view()["positions"][0]["avg_cost"], 150.175)
        self.place(ticket("SELL", size="2"), price="200")
        snap = self.view()
        fill = next(fill for fill in snap["fills"] if fill["side"] == "SELL")
        self.assertEqual((fill["price"], fill["commission"], fill["taf"], fill["sec"], fill["cash"]),
                         (199.9, 1.0, 0.01, 0.01, 398.78))
        self.assertEqual(fill["realized_pnl"], 98.43)
        self.assertEqual(snap["unsettled_cash"], 398.78)
        self.assertGreater(snap["max_drawdown"], 0)

    def test_market_rejects_stale_overnight_future_or_missing_quotes(self):
        for candidate in (quote(self.now, minutes=21), quote(self.now, minutes=-1), None,
                          quote(at("2026-12-10 14:00"))):
            with self.subTest(candidate=candidate), self.assertRaisesRegex(SimError, "recent regular-session quote"):
                market_reference(self.calendar, self.now, candidate)
        self.assertEqual(market_reference(self.calendar, self.now, quote(self.now, minutes=20)).price, D(100))

    def test_yahoo_quote_allows_ten_seconds_of_drift_at_open(self):
        opened = at("2026-12-10 14:30")
        market = BrokerMarket(ForecastStore(self.path), self.calendar, lambda: opened)
        for symbol, stamp, accepted in (("ABC", opened + timedelta(seconds=10), True),
                                        ("DEF", opened + timedelta(seconds=11), False),
                                        ("GHI", opened - timedelta(seconds=1), False)):
            with self.subTest(stamp=stamp), patch.object(market, "_yahoo", return_value=yahoo_bars([], stamp)):
                result = market.quote(symbol, opened, fetch=True)
                if accepted:
                    self.assertEqual(market_reference(self.calendar, opened, result).at, stamp)
                else:
                    self.assertIsNone(result)
        closed = at("2026-12-10 21:00")
        self.assertRaises(SimError, market_reference, self.calendar, closed - timedelta(seconds=1),
                          Quote(D(100), closed + timedelta(seconds=1), "Test", closed - timedelta(seconds=1)))

    def test_yahoo_quote_retains_newest_quote_through_failure_until_expiry(self):
        now = first = self.now
        market = BrokerMarket(ForecastStore(self.path), self.calendar, lambda: now)
        with patch.object(market, "_yahoo", side_effect=[
            yahoo_bars([], first),
            httpx.ConnectTimeout("Yahoo handshake timed out"),
            yahoo_bars([], first - timedelta(minutes=1)),
            httpx.ConnectTimeout("Yahoo handshake timed out"),
        ]) as fetch:
            original = market.quote("ABC", now, fetch=True)
            self.assertEqual(original.at, first)
            now = first + timedelta(seconds=11)
            self.assertEqual(market.quote("ABC", now, fetch=True), original)
            now = first + timedelta(seconds=22)
            self.assertEqual(market.quote("ABC", now, fetch=True), original)
            now = first + timedelta(minutes=20)
            self.assertEqual(market_reference(self.calendar, now, market.quote("ABC", now, fetch=True)), original)
            now += timedelta(seconds=1)
            self.assertIsNone(market.quote("ABC", now, fetch=True))
            self.assertEqual(fetch.call_count, 4)

    def test_yahoo_probe_accepts_last_second_regular_and_early_close_only_after_completion(self):
        cases = [(at("2026-12-10 20:30"), at("2026-12-10 21:00")),
                 (at("2026-12-24 17:30"), at("2026-12-24 18:00"))]
        for index, (opened, closed) in enumerate(cases):
            market = BrokerMarket(ForecastStore(self.path), self.calendar, lambda: now)
            data = yahoo_bars([opened - timedelta(days=1), opened], closed - timedelta(seconds=1))
            with self.subTest(closed=closed), patch.object(market, "_yahoo", return_value=data):
                now = closed - timedelta(seconds=1)
                self.assertEqual(market._probe(f"EARLY{index}", closed, now), [])
                now = closed + timedelta(seconds=1)
                row, = market._probe(f"VALID{index}", closed, now)
                self.assertEqual((row.opened_at_utc, row.closed_at_utc), (utc_text(opened), utc_text(closed)))
                now = closed + timedelta(minutes=21)
                self.assertEqual(market._probe(f"LATE{index}", closed, now), [])

    def test_recovery_settles_before_open_moo_next_day_without_backfilling_limits(self):
        created, opened, resume = map(at, ("2026-12-10 14:00", "2026-12-10 14:30", "2026-12-11 16:00"))
        moo = self.place(ticket(kind="MOO"), created)
        limit = self.place(ticket(kind="LIMIT", limit="101"), created)
        now = at("2026-12-10 21:20")
        market = BrokerMarket(ForecastStore(self.path), self.calendar, lambda: now)
        openings = {}
        pending, held = self.ledger.targets(opening_orders=openings)
        deferred = set()
        with patch.object(market, "_yahoo", side_effect=OSError("Provider unavailable")):
            batches, marks = market.execution_inputs(pending, held, now, opening_orders=openings, deferred_openings=deferred)
        wait = self.ledger.view(now, batches, marks, deferred_openings=deferred)
        self.assertEqual({row["id"]: row["status"] for row in wait["orders"]},
                         {moo["id"]: "OPEN", limit["id"]: "EXPIRED"})
        now = resume
        data = yahoo_bars([opened, opened + timedelta(hours=1)], resume)
        with patch.object(market, "_yahoo", return_value=data) as source:
            batches, marks = market.execution_inputs(pending, held, resume, opening_orders=openings)
        source.assert_called_once_with("ABC", "1h", "5d")
        recovered, = batches["ABC"]
        self.assertTrue(recovered.history_only)
        result = self.ledger.view(resume, batches, marks)
        fill, = result["fills"]
        self.assertEqual((fill["order_id"], fill["executed_at_utc"]), (moo["id"], utc_text(opened)))
        self.assertEqual({row["id"]: row["status"] for row in result["orders"]},
                         {moo["id"]: "FILLED", limit["id"]: "EXPIRED"})
        after_open = self.place(ticket(kind="MOO"), resume)
        self.assertEqual(after_open["eligible_at_utc"], utc_text(at("2026-12-14 14:30")))
        self.assertIsNone(match_bar(self.calendar, ticket(kind="MOO"), recovered, opened, None, resume, created=opened))
        self.assertEqual(len(self.ledger.view(resume, batches, marks)["fills"]), 1)

    def test_position_quote_changes_display_and_respects_saved_mark(self):
        self.place(ticket(size="2"))
        baseline = self.view()
        now = self.now + timedelta(minutes=1)
        recent = quote(now, "112")
        display = self.ledger.view(now, {}, {}, quotes={"ABC": recent})
        self.assertEqual((display["positions"][0]["mark"], display["positions"][0]["mark_at_utc"], display["equity"]),
                         (112, utc_text(now), baseline["equity"] + 24))
        self.assertEqual(display["max_drawdown"], baseline["max_drawdown"])
        self.assertEqual(self.view(now)["positions"], baseline["positions"])
        earlier = self.ledger.view(now, {}, {}, quotes={"ABC": quote(now, "120", minutes=2)})
        self.assertEqual(earlier["positions"], baseline["positions"])

    def test_closed_phases_and_market_on_open_uses_exact_next_open(self):
        dates = [
            ("2026-12-10 14:00", "pre market", "2026-12-10 14:30"),
            ("2026-12-10 22:00", "after hours", "2026-12-11 14:30"),
            ("2026-12-12 16:00", "closed", "2026-12-14 14:30"),
            ("2026-12-25 16:00", "Christmas", "2026-12-28 14:30"),
            ("2026-12-24 18:00", "after hours", "2026-12-28 14:30"),
        ]
        for time, phase, opened in dates:
            now, expected = at(time), at(opened)
            with self.subTest(phase=phase), self.assertRaisesRegex(SimError, phase):
                market_reference(self.calendar, now, quote(now))
            pending = self.place(ticket(kind="MOO"), now)
            self.assertEqual(pending["eligible_at_utc"], utc_text(expected))
            self.assertEqual(pending["status"], "OPEN")
        opening = at("2026-12-10 14:30")
        live = bar(opening, o=103)
        early = self.view(opening, {"ABC": [live]})
        self.assertFalse(early["fills"])
        seen = self.view(opening + timedelta(minutes=65), {"ABC": [live]})
        fill, = seen["fills"]
        self.assertEqual((fill["executed_at_utc"], fill["reference_price"], fill["price"]),
                         (utc_text(opening), 103, 103.0515))

    def test_limit_touch_thresholds_gap_improvement_and_point_in_time_boundaries(self):
        opened = at("2026-12-10 16:30")
        buy = self.place(ticket(kind="LIMIT", limit="95", tif="GTC"))
        end = opened + timedelta(minutes=65)
        old = bar(opened - timedelta(hours=1), low=91)
        late = bar(opened, low=91, lag=30)
        historical = bar(opened, low=91, history=True)
        no_touch = bar(opened, low=95.0001)
        for supplied in (old, late, historical, no_touch):
            with self.subTest(supplied=supplied):
                self.assertFalse(self.view(end, {"ABC": [supplied]})["fills"])
        self.assertEqual(self.view(end, {"ABC": [bar(opened, low=95)]})["fills"][0]["price"], 95)
        sale = self.place(ticket("SELL", "LIMIT", limit="110", tif="GTC"), end)
        self.assertEqual(sale["reserved_shares"], 1)
        follow = opened + timedelta(hours=2)
        empty = self.view(follow + timedelta(minutes=65), {"ABC": [bar(follow, high=109.9999)]})
        self.assertEqual(len(empty["fills"]), 1)
        filled = self.view(follow + timedelta(minutes=65), {"ABC": [bar(follow, o=112, high=114, c=113)]})
        sell, buy_fill = filled["fills"]
        self.assertEqual((sell["reference_price"], sell["price"], buy["id"], buy_fill["order_id"]), (112, 111.944, buy["id"], buy["id"]))
        self.assertEqual(len(self.view(follow + timedelta(minutes=70), {"ABC": [bar(follow, o=112, high=114, c=113)]})["fills"]), 2)

    def test_limit_buy_opening_improvement_and_sell_touch(self):
        buy = self.place(ticket(kind="LIMIT", limit="100", tif="GTC"))
        opened = at("2026-12-10 16:30")
        self.view(opened + timedelta(minutes=65), {"ABC": [bar(opened, o=96)]})
        sale = self.place(ticket("SELL", "LIMIT", limit="105", tif="GTC"), opened + timedelta(minutes=65))
        later = opened + timedelta(hours=2)
        snap = self.view(later + timedelta(minutes=65), {"ABC": [bar(later, high=105)]})
        self.assertEqual([(fill["order_id"], fill["price"]) for fill in snap["fills"]],
                         [(sale["id"], 105), (buy["id"], 96.048)])

    def test_reservations_cancellation_and_idempotent_concurrent_buy(self):
        self.configure(cash="100")
        req = ticket(kind="LIMIT", size="1", limit="100", tif="GTC")
        with ThreadPoolExecutor(max_workers=2) as executor:
            one, two = executor.map(lambda _: self.place(req, key="same-order"), range(2))
        self.assertEqual(one["id"], two["id"])
        self.assertEqual(self.view()["reserved_cash"], 100)
        with self.assertRaisesRegex(SimError, "Insufficient buying power"):
            self.place(ticket(size="0.5"))
        with self.assertRaisesRegex(SimError, "Not enough available shares"):
            self.place(ticket("SELL", size="1"))
        result = self.ledger.cancel(self.account, one["id"], self.now, {}, {})
        self.assertEqual((result["status"], self.view()["reserved_cash"]), ("CANCELED", 0))
        self.place(ticket(size="0.5"), key="fractional")
        sale = self.place(ticket("SELL", "LIMIT", size="0.5", limit="120", tif="GTC"))
        with self.assertRaisesRegex(SimError, "Not enough available shares"):
            self.place(ticket("SELL", size="0.3"))
        self.ledger.cancel(self.account, sale["id"], self.now, {}, {})
        self.assertEqual(self.view()["positions"][0]["available_shares"], 0.5)

    def test_day_expiry_releases_funds_and_missing_open_does_not_roll(self):
        now = at("2026-12-24 17:55")
        order = self.place(ticket(kind="LIMIT", limit="94"), now)
        self.assertEqual(order["expires_at_utc"], utc_text(at("2026-12-24 18:00")))
        self.assertEqual(self.view(at("2026-12-24 18:20"))["orders"][0]["status"], "EXPIRED")
        self.assertEqual(self.view(at("2026-12-24 18:20"))["reserved_cash"], 0)
        opening_order = self.place(ticket(kind="MOO"), at("2026-12-25 18:00"))
        later = at("2026-12-28 15:30")
        self.view(later + timedelta(minutes=65), {"ABC": [bar(later)]})
        snap = self.view(at("2026-12-28 21:20"))
        self.assertEqual(snap["orders"][0]["id"], opening_order["id"])
        self.assertEqual(snap["orders"][0]["status"], "EXPIRED")
        self.assertFalse(snap["fills"])

    def test_t_plus_one_spending_and_gfv_across_christmas_weekend(self):
        self.configure("1000", Terms(slippage_bps=D(0)))
        friday_eve = at("2026-12-24 15:30")
        self.place(ticket(size="10"), friday_eve)
        self.place(ticket("SELL", size="4"), friday_eve)
        self.assertEqual(self.view(friday_eve)["settlements"][0]["settle_date"], "2026-12-28")
        self.place(ticket(size="3", symbol="XYZ"), friday_eve)
        shifted = self.view(at("2026-12-27 23:30"))
        self.assertEqual((shifted["settled_cash"], shifted["unsettled_cash"]), (0, 99.98))
        self.assertEqual(shifted["positions"][1]["locked_shares"], 3)
        with self.assertRaisesRegex(SimError, "Good faith violation guard"):
            self.place(ticket("SELL", size="1", symbol="XYZ"), friday_eve)
        monday = at("2026-12-28 15:30")
        settled = self.view(monday)
        self.assertEqual((settled["settled_cash"], settled["unsettled_cash"]), (99.98, 0))
        self.assertEqual(settled["positions"][1]["available_shares"], 3)
        self.place(ticket("SELL", size="1", symbol="XYZ"), monday)

    def test_dollar_budget_and_sell_fee_rounding(self):
        t = Terms("ibkr_tiered_style")
        trade = size_trade(ticket(unit="usd", size="25"), D("100"), t)
        self.assertEqual(trade.cash, D("25.00"))
        self.assertEqual(trade.commission, D("0.24"))
        huge = size_trade(ticket("SELL", size="100001.25"), D("100"), Terms(slippage_bps=D(0)))
        self.assertEqual(huge.taf, D("8.30"))
        self.assertEqual(huge.sec, D("206.01"))
        fraction = size_trade(ticket("SELL", size="0.125"), D("100"), Terms(slippage_bps=D(0), sec_per_million=D(0)))
        self.assertEqual((fraction.taf, fraction.sec), (D("0.01"), D("0.00")))

    def test_season_reset_archives_history_and_cancels_existing_orders(self):
        old = self.account
        self.place(ticket())
        self.place(ticket(kind="LIMIT", limit="90"))
        self.configure("1234.56")
        self.assertEqual(self.view()["equity"], 1234.56)
        archived = self.ledger.view(self.now, {}, {}, old)
        self.assertEqual(len(archived["fills"]), 1)
        self.assertEqual(archived["orders"][0]["status"], "CANCELED")
        with self.assertRaises(SimConflict):
            self.ledger.place(old, ticket(), self.now, quote(self.now))


if __name__ == "__main__":
    unittest.main()
