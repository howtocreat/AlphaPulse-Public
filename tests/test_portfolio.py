from __future__ import annotations

from datetime import datetime, timedelta
from math import floor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.market_time import MarketCalendar, UTC, utc_text
from alphapulse.models import ForecastDetails, HourlyForecast, MarketBar, WatchlistItem
from alphapulse.paper_ledger import PaperDesk
from alphapulse.portfolio import PaperAccount, PaperEpoch, PaperSignal, rebalance
from alphapulse.reporting import forecast_evaluation, grade_due
from alphapulse.storage import ForecastStore, PaperEpochConflict


def bar(symbol: str, opened: datetime, open_price: float, close_price: float, *, history_only: bool = False) -> MarketBar:
    closed = opened + timedelta(hours=1)
    return MarketBar(symbol, utc_text(opened), utc_text(closed), utc_text(closed + timedelta(minutes=1)),
                     open_price, max(open_price, close_price), min(open_price, close_price), close_price, 100, history_only)


class RebalanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.opened = datetime(2026, 11, 30, 14, 30, tzinfo=UTC)
        self.at = utc_text(self.opened)
        self.account = PaperAccount.start(PaperEpoch(1, self.at, 10000, "SPY", ["ABC"]))

    def target(self, forecast_id, weight, price=123.45):
        signal = PaperSignal(forecast_id, "ABC", utc_text(self.opened - timedelta(minutes=5)), self.at, weight)
        return rebalance(self.account, self.at, {"ABC": bar("ABC", self.opened, price, price)}, {"ABC": signal})

    def test_fractional_cost_basis_unchanged_target_add_trim_and_sell(self) -> None:
        buy, = self.target(1, 0.25)
        expected_shares = floor(2500 / 123.45 * 1e8) / 1e8
        self.assertEqual(buy.action, "BUY")
        self.assertEqual(buy.shares, expected_shares)
        self.assertAlmostEqual(buy.price, 123.45 * 1.0005)
        self.assertAlmostEqual(buy.slippage_cost, buy.shares * 123.45 * 0.0005)
        self.assertEqual(self.target(2, 0.26), [])
        add, = self.target(3, 0.40, 126)
        self.assertEqual(add.action, "ADD")
        average = (buy.amount + add.amount) / (buy.shares + add.shares)
        self.assertAlmostEqual(self.account.positions["ABC"].avg_cost, average)
        trim, = self.target(4, 0.20, 130)
        self.assertEqual(trim.action, "TRIM")
        self.assertAlmostEqual(trim.realized_pnl, trim.shares * (130 * 0.9995 - average))
        sell, = self.target(5, 0, 120)
        self.assertEqual(sell.action, "SELL")
        self.assertEqual(self.account.positions, {})
        self.assertAlmostEqual(self.account.cash - 10000, trim.realized_pnl + sell.realized_pnl)

    def test_buying_is_cash_capped_without_selling_an_unsignaled_holding(self) -> None:
        self.target(1, 0.75)
        existing = self.account.positions["ABC"].shares
        signals = {symbol: PaperSignal(index, symbol, self.at, self.at, 0.7)
                   for index, symbol in ((2, "DEF"), (3, "XYZ"))}
        fills = rebalance(self.account, self.at, {s: bar(s, self.opened, 10, 10) for s in signals}, signals)
        self.assertGreaterEqual(self.account.cash, 0)
        self.assertLess(self.account.cash, 1e-5)
        self.assertAlmostEqual(fills[0].amount, fills[1].amount, places=5)
        self.assertEqual(self.account.positions["ABC"].shares, existing)


class PortfolioLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = ForecastStore(Path(tmp.name) / "portfolio.db")
        self.calendar = MarketCalendar()
        self.day, _ = self.calendar.bounds("2026-11-30")
        self.desk = PaperDesk(self.store, self.calendar)
        self.epoch = self.store.open_paper_epoch(utc_text(self.day), 10000, "SPY", ["ABC"])

    def signal(self, index, weight, *, model="rules", symbol="ABC", action="PAPER_LONG"):
        reference = self.day + timedelta(hours=index)
        issued = utc_text(reference + timedelta(minutes=5))
        details = ForecastDetails(model, "1h", utc_text(reference), issued, utc_text(reference + timedelta(hours=1)),
                                  0.35, -1, 1)
        return self.store.save_forecast(HourlyForecast(symbol, issued, 1, 100, 0.6, 0.2, 0.2, 1.0,
                                                       action, weight, "Point-in-time fixture", details=details))

    def test_outage_carries_positions_and_checkpoints_without_retroactive_fills(self) -> None:
        buy_id = self.signal(0, 0.25)
        self.signal(1, 0, action="PAPER_EXIT")
        first = self.day + timedelta(hours=1)
        first_quotes = [bar("ABC", first, 100, 110), bar("SPY", first, 500, 500)]
        self.store.save_bars(first_quotes)
        first_report = self.desk.view(self.epoch, first_quotes[-1].captured_at_utc, "rules")
        self.assertEqual([row["forecast_id"] for row in first_report["trades"]], [buy_id])
        self.assertEqual(first_report["holdings"][0]["shares"], 25)

        # The exit has an exact market bar, but it arrives through historical recovery.
        recovered = bar("ABC", first + timedelta(hours=1), 112, 115, history_only=True)
        resumed = bar("ABC", first + timedelta(hours=3), 116, 120)
        self.store.save_bars([recovered, resumed, bar("SPY", first + timedelta(hours=3), 500, 510)])
        reopened = ForecastStore(self.store.db_path)
        report = PaperDesk(reopened, self.calendar).view(self.epoch, resumed.captured_at_utc, "rules")
        self.assertEqual([row["forecast_id"] for row in report["trades"]], [buy_id])
        self.assertEqual(report["holdings"][0]["shares"], 25)
        self.assertAlmostEqual(report["summary"]["equity"], 10498.75)
        self.assertEqual(report["points"][-3]["paper"], report["points"][-2]["paper"])
        self.assertEqual(report["points"][-1]["at"], resumed.closed_at_utc)
        self.assertEqual(report["missed_signals"], 1)
        self.assertEqual(PaperDesk(reopened, self.calendar).view(self.epoch, resumed.captured_at_utc, "rules"), report)

    def test_reset_leaves_calibration_and_prior_fills_and_restarts_models_equally(self) -> None:
        rules_id = self.signal(0, 0.25)
        self.signal(0, 0.12, model="gemini:test")
        self.signal(0, 1, model="persistence")
        first = self.day + timedelta(hours=1)
        captured = bar("ABC", first, 100, 102)
        self.store.save_bars([captured, bar("SPY", first, 500, 505)])
        # No grade occurs on the wrong bar. Use the exact maturity at the next open.
        grade_bar = bar("ABC", self.day, 100, 101)
        self.store.save_bars([grade_bar])
        self.assertEqual(grade_due(self.store, captured.captured_at_utc), 3)
        previous_scores = forecast_evaluation(self.store, horizon="1h")["calibration"]
        old = self.desk.view(self.epoch, captured.captured_at_utc, "rules")
        self.assertEqual([row["model"] for row in old["arena"]], ["rules", "gemini:test"])
        self.assertEqual(old["trades"][0]["forecast_id"], rules_id)
        self.assertIsNotNone(self.store.paper_fill_forecast(rules_id))
        self.assertEqual(self.store.recent_paper_fills(self.epoch.id, "rules", before=utc_text(first)), [])

        watchlist = [WatchlistItem("ABC", "Example", "Test")]
        reset_at = utc_text(first + timedelta(hours=2))
        next_epoch = self.desk.reset(reset_at, watchlist, {"benchmark_symbol": "SPY"}, self.epoch, 22222.5, self.epoch.id)
        current = self.desk.view(next_epoch, reset_at, "gemini:test")
        self.assertGreater(next_epoch.id, self.epoch.id)
        self.assertEqual(current["holdings"], [])
        self.assertEqual(current["trades"], [])
        self.assertEqual([row["equity"] for row in current["arena"]], [22222.5, 22222.5])
        self.assertEqual(forecast_evaluation(self.store, horizon="1h")["calibration"], previous_scores)
        self.assertEqual(len(self.store.recent_paper_fills(self.epoch.id, "rules")), 1)
        with self.assertRaises(PaperEpochConflict):
            self.desk.reset(reset_at, watchlist, {"benchmark_symbol": "SPY"}, next_epoch, 10, self.epoch.id)
