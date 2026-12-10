from __future__ import annotations

from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from alphapulse.learning_readiness import learning_readiness  # noqa: E402
from alphapulse.models import ForecastDetails, HourlyForecast, MarketBar  # noqa: E402
from alphapulse.storage import ForecastStore  # noqa: E402


AS_OF = datetime.fromisoformat("2026-12-10T21:05:00Z")
REFERENCE = "2026-12-01T21:00:00.000000Z"
ISSUED = "2026-12-01T21:05:00.000000Z"
DUE = "2026-12-02T21:00:00.000000Z"
SETTLED = "2026-12-02T21:05:00.000000Z"


class LearningReadinessTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.db_path = self.directory / "ledger # 100% 测试.sqlite"
        self.store = ForecastStore(self.db_path)

    def cli(self, path: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-X", "utf8", str(ROOT_DIR / "run.py"), "--learning-readiness",
                               "--db", str(path), *args], cwd=self.directory, capture_output=True,
                              encoding="utf-8", timeout=30)

    def sql(self, statement: str, parameters: tuple = ()) -> None:
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            connection.execute(statement, parameters)

    def forecast(self, *, symbol: str = "NVDA", horizon: str = "1d", model: str = "rules", reference: str = REFERENCE,
                 evidence: str = ISSUED, issued: str = ISSUED, due: str = DUE, label: str | None = "UP",
                 settled_at: str | None = SETTLED, with_details: bool = True) -> None:
        details = ForecastDetails(model, horizon, reference, evidence, due, 0.8, -2, 2) if with_details else None
        self.store.save_forecast(HourlyForecast(symbol, issued, 24, 100, 0.5, 0.25, 0.25, 1, "HOLD_CASH", 0,
                                                "Fixture", [], details=details))
        if label is not None:
            self.sql("UPDATE forecasts SET realized_price=101, realized_outcome=?, brier_score=0.375, settled_at_utc=? "
                     "WHERE id=(SELECT MAX(id) FROM forecasts)", (label, settled_at))

    def bar(self, close: str, capture: str, symbol: str = "NVDA") -> None:
        self.store.save_bars([MarketBar(symbol, "2026-12-10T19:00:00.000000Z", close, capture, 100, 101, 99, 100, 50)])

    def report(self, as_of: datetime = AS_OF) -> dict:
        return learning_readiness(self.db_path, as_of_utc=as_of)

    def test_missing_path_leaves_no_file_or_parent(self) -> None:
        missing = self.directory / "absent" / "missing.sqlite"
        result = self.cli(missing)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SQLite database file does not exist", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertFalse(missing.parent.exists())

    def test_cli_reads_encoded_database_path_without_loading_config_or_writing(self) -> None:
        self.forecast()
        invalid = self.directory / "broken.json"
        invalid.write_text("{")
        paths = (self.db_path, invalid)
        before = [(sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns) for path in paths]
        contents = set(self.directory.iterdir())
        for config in (invalid, self.directory / "missing.json"):
            with self.subTest(config=config):
                result = self.cli(self.db_path, "--config", str(config))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                report = json.loads(result.stdout)
                self.assertEqual(report["db_path"], str(self.db_path.resolve()))
                self.assertEqual(report["dataset_mode"], "unmarked")
                self.assertEqual(report["models"]["rules"]["1d"]["published"], 1)
        self.assertEqual([(sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns) for path in paths], before)
        self.assertEqual(set(self.directory.iterdir()), contents)

    def test_sample_and_unmarked_datasets_are_ineligible(self) -> None:
        self.forecast()
        for mode in (None, "sample", "live"):
            with self.subTest(mode=mode):
                self.sql("DELETE FROM dataset")
                if mode:
                    self.sql("INSERT INTO dataset VALUES (?)", (mode,))
                report = self.report()
                self.assertEqual(report["dataset_mode"], mode or "unmarked")
                self.assertEqual(report["eligible_for_live_training"], mode == "live")
                day = report["models"]["rules"]["1d"]
                self.assertEqual(day["eligible_training_candidates"], int(mode == "live"))
                self.assertEqual(day["eligible_training_due_days"], int(mode == "live"))
                self.assertEqual(day["post_close_1d"]["eligible_training_candidates"], int(mode == "live"))

    def test_wal_snapshot_reads_committed_data_without_creating_missing_sidecars(self) -> None:
        self.forecast()
        with closing(sqlite3.connect(self.db_path)) as writer:
            self.assertEqual(writer.execute("PRAGMA journal_mode=WAL").fetchone()[0], "wal")
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute("INSERT INTO dataset VALUES ('live')")
            writer.commit()
            files = set(self.directory.iterdir())
            self.assertEqual(self.report()["dataset_mode"], "live")
            self.assertEqual(set(self.directory.iterdir()), files)
        files = set(self.directory.iterdir())
        self.assertEqual(files, {self.db_path})
        before = (sha256(self.db_path.read_bytes()).hexdigest(), self.db_path.stat().st_mtime_ns)
        with self.assertRaisesRegex(sqlite3.OperationalError, "WAL-mode database is missing"):
            self.report()
        self.assertEqual(set(self.directory.iterdir()), files)
        self.assertEqual((sha256(self.db_path.read_bytes()).hexdigest(), self.db_path.stat().st_mtime_ns), before)

    def test_old_schema_missing_columns_and_orphan(self) -> None:
        self.forecast()
        self.forecast(with_details=False)
        self.sql("DROP TABLE dataset")
        self.sql("ALTER TABLE forecasts DROP COLUMN settled_at_utc")
        report = self.report()
        self.assertEqual(report["dataset_mode"], "unmarked")
        self.assertEqual(report["orphan_forecasts_without_details"], 1)
        summary = report["models"]["rules"]["1d"]
        self.assertEqual(summary["settled"], 1)
        self.assertEqual(summary["missing_settled_at"], 1)
        self.assertEqual(summary["timestamp_format_anomalies"], 0)
        self.assertEqual(summary["eligible_training_candidates"], 0)
        self.sql("DROP TABLE forecast_details")
        self.assertEqual(self.report()["orphan_forecasts_without_details"], 2)

    def test_post_close_subset_uses_xnys_close_and_counts_distinct_due_days(self) -> None:
        self.store.protect_dataset(False)
        self.forecast(reference="2026-11-25T21:00:00.000000Z", evidence="2026-11-25T21:05:00.000000Z",
                      issued="2026-11-25T21:05:00.000000Z", due="2026-11-27T18:00:00.000000Z",
                      settled_at="2026-11-27T18:05:00.000000Z", label="DOWN")
        for hour in (16, 17, 18, 21):
            self.forecast(reference=f"2026-11-27T{hour}:00:00.000000Z", evidence=f"2026-11-27T{hour}:05:00.000000Z",
                          issued=f"2026-11-27T{hour}:05:00.000000Z", due="2026-11-30T21:00:00.000000Z",
                          settled_at="2026-11-30T21:05:00.000000Z")
        self.forecast(symbol="AAPL", reference="2026-11-27T18:00:00.000000Z", evidence="2026-11-27T18:05:00.000000Z",
                      issued="2026-11-27T18:05:00.000000Z", due="2026-11-30T21:00:00.000000Z",
                      settled_at="2026-11-30T21:05:00.000000Z", label="FLAT")
        model = self.report()["models"]["rules"]
        self.assertEqual(tuple(model), ("1h", "1d", "5d"))
        summary = model["1d"]
        self.assertEqual(summary["published"], 6)
        self.assertEqual(summary["settled"], 6)
        self.assertEqual(summary["distinct_due_trading_days_published"], 2)
        self.assertEqual(summary["distinct_due_trading_days_settled"], 2)
        self.assertEqual(summary["eligible_training_due_days"], 2)
        self.assertEqual(summary["settled_label_distribution"], {"UP": 4, "FLAT": 1, "DOWN": 1})
        self.assertEqual(summary["settlement_coverage_rate"], 1)
        self.assertEqual(summary["post_close_1d"], {
            "published": 3, "settled": 3, "distinct_due_trading_days_published": 2,
            "distinct_due_trading_days_settled": 2, "eligible_training_candidates": 3,
        })
        self.assertEqual(summary["by_symbol"]["NVDA"]["post_close_1d"]["published"], 2)
        self.assertEqual(summary["by_symbol"]["AAPL"]["post_close_1d"]["published"], 1)
        self.assertNotIn("post_close_1d", model["1h"])

    def test_utc_midnight_does_not_split_the_same_eastern_trading_day(self) -> None:
        self.store.protect_dataset(False)
        for symbol, due in (("NVDA", "2026-12-02T23:30:00.000000Z"), ("AAPL", "2026-12-03T00:15:00.000000Z")):
            self.forecast(symbol=symbol, due=due, settled_at=due)
        summary = self.report()["models"]["rules"]["1d"]
        self.assertEqual(summary["distinct_due_trading_days_published"], 1)
        self.assertEqual(summary["distinct_due_trading_days_settled"], 1)
        self.assertEqual(summary["eligible_training_candidates"], 2)
        self.assertEqual(summary["eligible_training_due_days"], 1)

    def test_pending_requires_exact_instant_symbol_and_bar_capture_by_cutoff(self) -> None:
        for minute in (0, 1, 2, 3, 5, 6):
            self.forecast(horizon="1h", reference=f"2026-12-10T20:{minute:02}:00.000000Z",
                          evidence="2026-12-10T20:30:00.000000Z", issued="2026-12-10T20:30:00.000000Z",
                          due=f"2026-12-10T21:{minute:02}:00.000000Z", label=None)
        self.bar("2026-12-10T21:00:00.000001Z", "2026-12-10T21:04:00.000000Z")
        self.bar("2026-12-10T21:01:00.000000Z", "2026-12-10T21:05:00.000001Z")
        self.bar("2026-12-10T21:02:00.000000Z", "2026-12-10T21:04:00.000000Z", symbol="SPY")
        self.bar("2026-12-10T21:03:00.000000Z", "2026-12-10T21:05:00.0000001Z")
        self.bar("2026-12-10T21:05:00+00:00", "2026-12-10T21:05:00Z")
        summary = self.report()["models"]["rules"]["1h"]
        self.assertEqual(summary["published"], 6)
        self.assertEqual(summary["settled"], 0)
        self.assertEqual(summary["not_due"], 1)
        self.assertEqual(summary["due_missing_target_bar"], 4)
        self.assertEqual(summary["due_ready_to_grade"], 1)
        self.assertEqual(summary["by_symbol"]["NVDA"]["due_missing_target_bar"], 4)

    def test_chronology_and_strict_training_cutoff(self) -> None:
        self.store.protect_dataset(False)
        cases = {
            "VALID": {},
            "NO_TIME": {"settled_at": None},
            "EQUAL_CUTOFF": {"settled_at": "2026-12-10T21:05:00.000000Z"},
            "AFTER_CUTOFF": {"settled_at": "2026-12-10T21:05:00.000001Z"},
            "REF_GT_EVIDENCE": {"reference": "2026-12-01T21:05:00.000001Z"},
            "EVIDENCE_GT_ISSUE": {"evidence": "2026-12-01T21:05:00.000001Z"},
            "ISSUE_EQ_DUE": {"due": ISSUED},
            "ISSUE_GT_DUE": {"due": "2026-12-01T21:04:59.999999Z"},
            "DUE_GT_SETTLEMENT": {"settled_at": ISSUED},
            "MISSING_PRICE": {},
        }
        for symbol, values in cases.items():
            self.forecast(symbol=symbol, **values)
        self.sql("UPDATE forecasts SET realized_price=NULL WHERE symbol='MISSING_PRICE'")
        report = self.report(datetime.fromisoformat("2026-12-11T05:05:00+08:00"))
        self.assertEqual(report["as_of_utc"], "2026-12-10T21:05:00.000000Z")
        summary = report["models"]["rules"]["1d"]
        self.assertEqual(summary["missing_settled_at"], 1)
        self.assertEqual(summary["timestamp_order_anomalies"], 5)
        self.assertEqual(summary["eligible_training_candidates"], 1)
        self.assertEqual(summary["eligible_training_due_days"], 1)
        for symbol in cases:
            self.assertEqual(summary["by_symbol"][symbol]["eligible_training_candidates"], int(symbol == "VALID"))

    def test_noncanonical_aware_times_are_normalized_and_invalid_times_are_flagged(self) -> None:
        self.store.protect_dataset(False)
        self.forecast(reference="2026-12-01T16:00:00-05:00", evidence="2026-12-01T21:05:00Z",
                      due="2026-12-02T21:00:00+00:00")
        self.forecast(symbol="NO_ZONE", due="2026-12-02T21:00:00", label=None)
        self.forecast(symbol="BAD_TEXT", settled_at="invalid")
        summary = self.report()["models"]["rules"]["1d"]
        self.assertEqual(summary["timestamp_format_anomalies"], 5)
        self.assertEqual(summary["timestamp_order_anomalies"], 0)
        self.assertEqual(summary["pending_with_invalid_due"], 1)
        self.assertEqual(summary["missing_settled_at"], 0)
        self.assertEqual(summary["eligible_training_candidates"], 1)
        self.assertEqual(summary["by_symbol"]["NVDA"]["post_close_1d"]["published"], 1)

    def test_non_session_due_dates_do_not_add_trading_days(self) -> None:
        self.forecast(due="2026-12-05T21:00:00.000000Z", label=None)
        summary = self.report()["models"]["rules"]["1d"]
        self.assertEqual(summary["published"], 1)
        self.assertEqual(summary["due_missing_target_bar"], 1)
        self.assertEqual(summary["distinct_due_trading_days_published"], 0)


if __name__ == "__main__":
    unittest.main()
