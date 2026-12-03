from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.market_time import NEW_YORK, UTC, MarketCalendar
from alphapulse.scheduler import MarketBarTrigger


def eastern(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=NEW_YORK)


class MarketClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.calendar = MarketCalendar()

    def test_pre_market(self) -> None:
        clock = self.calendar.status(eastern("2026-12-02 04:00"))
        self.assertEqual(clock["phase"], "PRE_MARKET")
        self.assertEqual(clock["seconds_to_next_transition"], 5.5 * 3600)
        self.assertEqual(clock["next_transition"], {"phase": "OPEN", "at": clock["session_open"]})
        self.assertEqual(clock["next_session_open"], clock["session_open"])
        self.assertEqual(clock["session_open"]["et"], "2026-12-02T09:30:00-05:00")

    def test_mid_session_and_first_hourly_bar(self) -> None:
        clock = self.calendar.status(eastern("2026-12-02 12:00"))
        self.assertEqual(clock["phase"], "OPEN")
        self.assertEqual(clock["seconds_to_next_transition"], 4 * 3600)
        self.assertEqual(clock["session_close"]["utc"], "2026-12-02T21:00:00.000000Z")
        self.assertFalse(clock["is_early_close"])
        self.assertEqual(len(clock["bars"]), 7)
        self.assertEqual(clock["bars"][0]["open"], clock["session_open"])
        self.assertEqual(clock["bars"][0]["close"]["et"], "2026-12-02T10:30:00-05:00")
        self.assertEqual(clock["bars"][0]["duration_minutes"], 60)
        self.assertEqual(clock["next_session_open"]["et"], "2026-12-03T09:30:00-05:00")
        self.assertEqual([(item["date"], item["kind"]) for item in clock["upcoming_exceptions"]],
                         [("2026-12-24", "EARLY_CLOSE"), ("2026-12-25", "HOLIDAY"), ("2027-01-01", "HOLIDAY")])

    def test_final_half_hour_bar(self) -> None:
        clock = self.calendar.status(eastern("2026-12-02 15:45"))
        self.assertEqual(clock["phase"], "OPEN")
        self.assertEqual(clock["seconds_to_next_transition"], 15 * 60)
        self.assertEqual(clock["bars"][-1]["duration_minutes"], 30)
        self.assertEqual(clock["bars"][-1]["open"]["et"], "2026-12-02T15:30:00-05:00")
        self.assertEqual(clock["bars"][-1]["close"], clock["session_close"])

    def test_early_close_and_after_hours(self) -> None:
        clock = self.calendar.status(eastern("2026-12-24 13:30"))
        self.assertEqual(clock["phase"], "AFTER_HOURS")
        self.assertTrue(clock["is_early_close"])
        self.assertEqual(clock["session_close"]["et"], "2026-12-24T13:00:00-05:00")
        self.assertEqual(len(clock["bars"]), 4)
        self.assertEqual(clock["bars"][-1]["duration_minutes"], 30)
        self.assertEqual(clock["bars"][-1]["close"], clock["session_close"])
        self.assertEqual(clock["next_transition"]["at"]["et"], "2026-12-24T20:00:00-05:00")
        self.assertEqual(clock["next_session_open"]["et"], "2026-12-28T09:30:00-05:00")

    def test_holiday_is_closed(self) -> None:
        clock = self.calendar.status(eastern("2026-12-25 10:00"))
        self.assertEqual(clock["phase"], "CLOSED")
        self.assertTrue(clock["is_holiday"])
        self.assertIn("Christmas", clock["holiday_name"])
        self.assertIsNone(clock["session_open"])
        self.assertIsNone(clock["session_close"])
        self.assertEqual(clock["bars"], [])
        self.assertEqual(clock["next_transition"]["at"]["et"], "2026-12-28T04:00:00-05:00")

    def test_dst_changes_real_countdown_and_utc_open(self) -> None:
        friday = self.calendar.status(eastern("2027-03-12 20:00"))
        before = self.calendar.status(eastern("2027-03-14 01:59"))
        after = self.calendar.status(eastern("2027-03-14 03:01"))
        monday = self.calendar.status(eastern("2027-03-15 09:30"))
        self.assertEqual(friday["seconds_to_next_transition"], 55 * 3600)
        self.assertEqual((before["phase"], after["phase"]), ("CLOSED", "CLOSED"))
        self.assertFalse(after["is_holiday"])
        self.assertEqual(before["seconds_to_next_transition"] - after["seconds_to_next_transition"], 120)
        self.assertEqual(before["next_session_open"], after["next_session_open"])
        self.assertEqual(monday["phase"], "OPEN")
        self.assertEqual(monday["session_open"], {"et": "2027-03-15T09:30:00-04:00", "utc": "2027-03-15T13:30:00.000000Z"})

    def test_closed_before_pre_market_and_at_after_hours_end(self) -> None:
        before = self.calendar.status(eastern("2026-12-02 03:59"))
        after = self.calendar.status(eastern("2026-12-02 20:00"))
        self.assertEqual(before["phase"], "CLOSED")
        self.assertEqual(before["seconds_to_next_transition"], 60)
        self.assertEqual(after["phase"], "CLOSED")
        self.assertEqual(after["seconds_to_next_transition"], 8 * 3600)

    def test_rejects_naive_timestamps(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            self.calendar.status(datetime(2026, 12, 2, 9, 30))


class MarketBarTriggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.trigger = MarketBarTrigger(MarketCalendar())

    def test_regular_schedule_fires_once_per_bar(self) -> None:
        now = eastern("2026-12-02 10:35")
        previous = None
        for expected in ("10:35", "11:35", "12:35", "13:35", "14:35", "15:35", "16:05"):
            previous = self.trigger.get_next_fire_time(previous, now)
            self.assertEqual(previous, eastern("2026-12-02 " + expected))
            self.assertEqual(previous.tzinfo, NEW_YORK)
        self.assertEqual(self.trigger.get_next_fire_time(previous, now), eastern("2026-12-03 10:35"))

    def test_early_close_then_holiday_and_weekend(self) -> None:
        now = eastern("2026-12-24 12:36")
        final = self.trigger.get_next_fire_time(None, now)
        self.assertEqual(final, eastern("2026-12-24 13:05"))
        expected = eastern("2026-12-28 10:35")
        self.assertEqual(self.trigger.get_next_fire_time(final, final), expected)
        self.assertEqual(self.trigger.get_next_fire_time(None, eastern("2026-12-25 08:00")), expected)

    def test_next_run_moves_in_utc_across_dst(self) -> None:
        friday = eastern("2027-03-12 16:05")
        monday = self.trigger.get_next_fire_time(friday, friday + timedelta(minutes=1))
        self.assertEqual(monday, eastern("2027-03-15 10:35"))
        self.assertEqual(monday.astimezone(UTC).hour, 14)
