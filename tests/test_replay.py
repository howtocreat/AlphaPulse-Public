from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alphapulse.evaluation import day_block_bootstrap_ci, paired_day_errors
from alphapulse.market_time import MarketCalendar, utc_text
from alphapulse.models import EvidenceItem
from alphapulse.replay import (
    ADAPTIVE_CONTRACT, AVAILABILITY_LAG, FIXED_CONTRACT, UNIFORM, PriceHistory, ReplayContract, ReplayPrice,
    build_contracts, post_close_climatology, purged_walk_forward, same_horizon_persistence, visible_evidence,
)
from alphapulse.replay_store import YahooReplay, freeze_backfill, replay_inventory
from alphapulse.storage import ForecastStore


NOW = datetime.fromisoformat("2026-12-10T20:00Z")


def price(bounds, close, *, symbol="NVDA", split=1, interval="1d", available=None, **kwargs):
    opened, reference = bounds
    return ReplayPrice(symbol, interval, "Fixture", "historical_backfill", opened, reference,
                       available or reference + AVAILABILITY_LAG, NOW, None,
                       close, close * 1.001, close * 0.999, close, 100, split_factor=split, **kwargs)


def manifest(symbols=("NVDA",), as_of=NOW):
    return {"symbols": list(symbols), "target_symbols": list(symbols), "as_of_utc": utc_text(as_of),
            "intraday_variance_multipliers": (1.5, 1.2), "fetch_errors": []}


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calendar = MarketCalendar()

    def sessions(self, start, end):
        return self.calendar.sessions_between(datetime.fromisoformat(start + "T16:00Z"),
                                              datetime.fromisoformat(end + "T23:00Z"))

    def test_early_close_split_return_and_future_revision_are_frozen(self):
        early, following = self.sessions("2026-11-27", "2026-11-30")
        self.assertEqual(utc_text(early[1]), "2026-11-27T18:00:00.000000Z")  # 13:00 ET
        initial = price(early, 120, adj_close=59)
        target = price(following, 61, split=2, adj_close=60)
        late_initial = replace(initial, close=200, revision=2)
        late_target = replace(target, close=55, revision=2)
        history = PriceHistory([late_initial, target, late_target, initial])
        row, = build_contracts(history, ["NVDA"], [early, following], self.calendar, NOW)
        self.assertEqual((row.contract, row.reference_at_utc, row.evidence_cutoff_utc, row.due_at_utc),
                         (FIXED_CONTRACT, early[1], early[1] + AVAILABILITY_LAG, following[1]))
        self.assertEqual((row.reference_revision, row.target_revision, row.outcome, row.flat_band_pct), (1, 1, "UP", 0.8))
        self.assertAlmostEqual(row.realized_return_pct, (122 / 120 - 1) * 100)
        self.assertIsNone(history.visible("NVDA", "1d", following[1], early[1] + AVAILABILITY_LAG))
        self.assertEqual(history.visible("NVDA", "1d", early[1], NOW).revision, 2)

    def test_adaptive_uses_complete_hourly_grid_and_known_split_only(self):
        sessions = self.sessions("2026-10-26", "2026-11-30")[-25:]
        prices = []
        hours = []
        for index, (opened, closed) in enumerate(sessions):
            close = 120 if index < 12 else 60
            prices.append(price((opened, closed), close, split=2 if index == 12 else 1))
            ends = self.calendar.session_bar_closes(opened, closed)
            hours.extend(replace(price((start, stop), close, interval="1h", available=closed + AVAILABILITY_LAG),
                                 high=close, low=close)
                         for start, stop in zip([opened, *ends[:-1]], ends, strict=True))
        complete = build_contracts(PriceHistory([*prices, *hours]), ["NVDA"], sessions, self.calendar, NOW)
        adaptive, = [row for row in complete if row.contract == ADAPTIVE_CONTRACT]
        self.assertEqual(adaptive.reference_at_utc, sessions[-2][1])
        self.assertEqual(adaptive.flat_band_pct, 0.1)  # Adjusting the split avoids artificial overnight sigma.
        missing = build_contracts(PriceHistory([*prices, *hours[1:]]), ["NVDA"], sessions, self.calendar, NOW)
        self.assertFalse(any(row.contract == ADAPTIVE_CONTRACT for row in missing))
        self.assertEqual(len(missing), 24)

    def test_nvda_december_3_to_4_news_sec_and_macro_vintage_cutoffs(self):
        def event(category, headline, published, captured):
            return EvidenceItem("NVDA", captured, "Roadmap fixture", category, headline, 0, published_at_utc=published)

        hearing = event("news", "Senate hearing", "2026-12-03T15:00Z", "2026-12-03T15:35Z")
        press = event("news", "Reported potential delay", "2026-12-04T13:00Z", "2026-12-04T15:35Z")
        notice = event("sec_filing", "SEC accepted delay notice", "2026-12-04T21:45:13Z", "2026-12-04T21:46Z")
        initial = event("macro", "Initial vintage", "2026-12-03T13:30Z", "2026-12-03T13:31Z")
        revised = event("macro", "Revised vintage", "2026-12-04T22:10Z", "2026-12-04T22:11Z")
        unknown = event("news", "Unknown first public timestamp", "", "2026-12-03T17:00Z")
        items = [hearing, press, notice, initial, revised, unknown]
        for at, expected in [("2026-12-03T21:05Z", [hearing, initial]), ("2026-12-04T15:34Z", [hearing, initial]),
                             ("2026-12-04T21:05Z", [hearing, press, initial]),
                             ("2026-12-04T21:46Z", [hearing, press, notice, initial]),
                             ("2026-12-04T22:11Z", [hearing, press, notice, initial, revised])]:
            self.assertEqual(visible_evidence(items, datetime.fromisoformat(at)), expected)

    def test_same_frequency_persistence_and_climatology_by_eastern_due_date(self):
        bounds = self.sessions("2026-11-09", "2026-11-16")
        prices = [price(day, value) for day, value in zip(bounds, [100, 101, 101, 101, 114, 110], strict=True)]
        closes = [day[1] for day in bounds]
        cutoff = closes[-1] + AVAILABILITY_LAG
        history = PriceHistory(prices)
        self.assertEqual(same_horizon_persistence(history, "NVDA", "1d", closes, cutoff, 0.8), (0.25, 0.25, 0.5))
        self.assertEqual(same_horizon_persistence(history, "NVDA", "5d", closes, cutoff, 1.8), (0.5, 0.25, 0.25))
        self.assertEqual(same_horizon_persistence(PriceHistory(prices[2:]), "NVDA", "5d", closes, cutoff, 1.8), UNIFORM)

        samples = self.sample_days("2026-08-03", "2026-09-16")[:31]
        original = samples[0]
        cutoff = samples[29].label_available_at_utc
        accepted = [replace(row, outcome="UP" if index < 20 else "DOWN") for index, row in enumerate(samples)]
        polluted = [*accepted, replace(original, outcome="FLAT", label_available_at_utc=cutoff),
                    replace(original, due_at_utc=cutoff, outcome="FLAT", reference_at_utc=original.reference_at_utc
                            - timedelta(hours=1)), replace(original, symbol="SPY"),
                    replace(original, contract=ADAPTIVE_CONTRACT)]
        session_closes = {row.reference_at_utc for row in samples}
        self.assertEqual(post_close_climatology(polluted, "NVDA", FIXED_CONTRACT, cutoff, session_closes),
                         (20 / 30, 0, 10 / 30))
        self.assertEqual(post_close_climatology(polluted, "NVDA", FIXED_CONTRACT, cutoff - timedelta(seconds=1),
                                                session_closes), UNIFORM)

    def sample_days(self, start, end):
        closes = [closed for _, closed in self.sessions(start, end)]
        return [ReplayContract(FIXED_CONTRACT, "NVDA", reference, reference + AVAILABILITY_LAG,
                               due, due + AVAILABILITY_LAG, 0.8, 100, 101, 1.0, "UP", "Fixture",
                               "historical_backfill", 1, "Fixture", "historical_backfill", 1)
                for reference, due in zip(closes, closes[1:])]

    def test_walk_forward_groups_symbols_purges_late_labels_and_locks_40_days(self):
        samples = self.sample_days("2025-01-02", "2026-02-02")[:226]
        late = replace(samples[125], symbol="AAPL", label_available_at_utc=samples[127].due_at_utc)
        second = [late if index == 125 else replace(row, symbol="AAPL") for index, row in enumerate(samples)]
        folds = purged_walk_forward([*samples, *second], required_symbols=["AAPL", "NVDA"])
        self.assertEqual(folds["eligible_days"], 226)
        first, *rest = folds["validation"]
        self.assertEqual([len(row["evaluation_due_et_dates"]) for row in [first, *rest]], [20, 20, 20])
        self.assertEqual(first["purged_due_et_dates"], [late.due_et_date])
        self.assertEqual(len(first["train_due_et_dates"]), 125)
        self.assertEqual(len(folds["locked_test"]["evaluation_due_et_dates"]), 40)
        self.assertTrue(folds["coverage_warning"])
        for fold in [*folds["validation"], folds["locked_test"]]:
            cutoff = datetime.fromisoformat(fold["split_cutoff_utc"])
            for row in [*samples, *second]:
                if row.due_et_date in fold["train_due_et_dates"]:
                    self.assertLessEqual(max(row.due_at_utc, row.label_available_at_utc), cutoff)
        tiny = purged_walk_forward(samples[:4] + second[:3], required_symbols=["AAPL", "NVDA"])
        self.assertEqual((tiny["eligible_days"], tiny["excluded_incomplete_due_et_dates"]), (3, [samples[3].due_et_date]))
        self.assertTrue(tiny["coverage_warning"])
        self.assertEqual(len(tiny["locked_test"]["evaluation_due_et_dates"]), 1)

    def test_paired_errors_are_averaged_by_day_and_bootstrap_is_seeded(self):
        first, second, third = (date(2026, 12, day) for day in (3, 4, 7))
        utc_midnight = datetime.fromisoformat("2026-12-04T00:00Z")
        errors = paired_day_errors([(second, 3, 1), (first, 1, 1), (utc_midnight, 0, 0), (third, 5, 1)])
        self.assertEqual(errors, {first: 0, second: 2, third: 4})
        ci = day_block_bootstrap_ci(errors, block_days=2, seed=64)
        self.assertAlmostEqual(ci[0], 2 / 3)
        self.assertAlmostEqual(ci[1], 8 / 3)
        self.assertEqual(day_block_bootstrap_ci(dict(reversed(list(errors.items()))), block_days=2, seed=64), ci)
        self.assertIsNone(day_block_bootstrap_ci({first: 0}))

    def test_yahoo_restores_as_traded_ohlc_and_keeps_adj_close_for_audit(self):
        before, after = self.sessions("2026-11-27", "2026-11-30")
        epochs = [int(day[0].timestamp()) for day in (before, after)]
        data = {"timestamp": epochs,
                "events": {"splits": {"split": {"date": epochs[1], "numerator": 2, "denominator": 1}},
                           "dividends": {"cash": {"date": epochs[0], "amount": 0.50}}},
                "indicators": {"quote": [{"open": [59, 61], "high": [61, 63], "low": [58, 60],
                                           "close": [60, 62], "volume": [800, 1200]}],
                               "adjclose": [{"adjclose": [58.2, 60.6]}]}}
        provider = YahooReplay(None, self.calendar)
        rows = list(provider._prices(data, "NVDA", "1d", *provider._actions(data), NOW, NOW))
        self.assertEqual([(row.close, row.adj_close, row.volume, row.split_factor, row.dividend) for row in rows],
                         [(120, 58.2, 400, 1, 1), (62, 60.6, 1200, 2, 0)])

    def test_inventory_cli_is_read_only_and_runs_freeze_original_revisions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "replay #ä.db"
            bounds = self.sessions("2026-11-27", "2026-11-30")
            prices = [price(day, value) for day, value in zip(bounds, [100, 101], strict=True)]
            first = freeze_backfill(path, prices, bounds, self.calendar, manifest())
            later = NOW + timedelta(days=1)
            changed = replace(prices[0], close=110, backfilled_at_utc=later)
            live = replace(prices[1], source="Live fixture", data_origin="live_capture", backfilled_at_utc=None,
                           captured_at_utc=later)
            second = freeze_backfill(path, [changed, prices[1], live], bounds, self.calendar, manifest(as_of=later))
            self.assertEqual((first["new_price_revisions"], second["new_price_revisions"]), (2, 2))
            self.assertEqual(first["contracts_and_folds_sha256"], second["contracts_and_folds_sha256"])
            self.assertEqual(second["data_origins"], {"historical_backfill": 3, "live_capture": 1})
            self.assertEqual(first["symbols"]["NVDA"]["1d"]["complete_trading_days"], 2)
            self.assertEqual(first["symbols"]["NVDA"]["1h"]["missing_et_dates"], ["2026-11-27", "2026-11-30"])
            with closing(sqlite3.connect(path)) as conn:
                self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM replay_contracts").fetchone()[0], 2)
            before = sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns, sorted(path.parent.iterdir())
            command = [sys.executable, str(ROOT / "run.py"), "--replay-inventory", "--replay-db", str(path),
                       "--replay-run", "1", "--config", str(path.parent / "absent-config.json")]
            result = subprocess.run(command, capture_output=True, text=True, check=True, cwd=ROOT)
            self.assertEqual(json.loads(result.stdout), replay_inventory(path, 1))
            statements = []
            connect = sqlite3.connect

            def tracked(database, **kwargs):
                self.assertTrue(database.endswith("?mode=ro"))
                conn = connect(database, **kwargs)
                conn.set_trace_callback(statements.append)
                return conn

            with patch("alphapulse.storage.sqlite3.connect", side_effect=tracked):
                self.assertEqual(replay_inventory(path)["run_id"], 2)
            self.assertEqual(statements.count("BEGIN"), 1)
            self.assertIn("PRAGMA query_only = ON", statements)
            with self.assertRaisesRegex(ValueError, "own SQLite file"):
                ForecastStore(path)
            self.assertEqual((sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns, sorted(path.parent.iterdir())),
                             before)
            with closing(sqlite3.connect(path)) as conn:
                self.assertEqual(conn.execute("PRAGMA journal_mode = WAL").fetchone()[0], "wal")
            quiet = sorted(path.parent.iterdir())
            with self.assertRaisesRegex(sqlite3.OperationalError, "missing its -wal or -shm file"):
                replay_inventory(path)
            self.assertEqual(sorted(path.parent.iterdir()), quiet)

    def test_backfill_and_inventory_reject_a_forecast_ledger(self):
        with TemporaryDirectory() as directory:
            ledger = Path(directory) / "other.db"
            ForecastStore(ledger)
            stamp = ledger.stat().st_mtime_ns
            digest = sha256(ledger.read_bytes()).hexdigest()
            for action in (lambda: replay_inventory(ledger),
                           lambda: freeze_backfill(ledger, [], [], self.calendar, manifest())):
                with self.assertRaisesRegex(ValueError, "Expected an AlphaPulse replay database"):
                    action()
            self.assertEqual((ledger.stat().st_mtime_ns, sha256(ledger.read_bytes()).hexdigest()), (stamp, digest))


if __name__ == "__main__":
    unittest.main()
