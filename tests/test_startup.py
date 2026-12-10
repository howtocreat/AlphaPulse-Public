from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.market_time import MarketCalendar, UTC, utc_text
from alphapulse.scheduler import CatchUpMonitor, market_collection_due
from alphapulse.startup import RUN_KEY, RUN_VALUE, StartupConflict, WindowsStartup, background_args, startup_command


class StartupTests(unittest.TestCase):
    def test_hkcu_entry_uses_a_quoted_pythonw_command_and_is_reversible(self) -> None:
        with TemporaryDirectory(prefix="Alpha Pulse ", dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory)
            pythonw, runner, _ = background_args(root)
            Path(pythonw).parent.mkdir(parents=True)
            Path(pythonw).touch()
            Path(runner).touch()
            registry = MagicMock(HKEY_CURRENT_USER=100, KEY_QUERY_VALUE=1, KEY_SET_VALUE=2, REG_SZ=3)
            entry = {}
            registry.QueryValueEx.side_effect = lambda _key, name: (entry[name], 3) if name in entry else self.no_entry()
            registry.SetValueEx.side_effect = lambda _key, name, _reserved, _kind, value: entry.update({name: value})
            registry.DeleteValue.side_effect = lambda _key, name: entry.pop(name)
            startup = WindowsStartup(root, registry)
            self.assertEqual(startup_command(root), f'"{pythonw}" "{runner}" --background')
            self.assertEqual(startup.status(), {"available": True, "enabled": False, "conflict": False})
            startup.set_enabled(True)
            startup.set_enabled(True)
            self.assertEqual(entry, {RUN_VALUE: startup_command(root)})
            registry.CreateKeyEx.assert_called_once_with(100, RUN_KEY, 0, 2)
            self.assertEqual(registry.SetValueEx.call_count, 1)
            self.assertTrue(startup.status()["enabled"])
            startup.set_enabled(False)
            startup.set_enabled(False)
            self.assertFalse(entry)
            registry.DeleteValue.assert_called_once()
            entry[RUN_VALUE] = '"C:\\Other\\pythonw.exe" other.py --background'
            self.assertTrue(startup.status()["conflict"])
            with self.assertRaises(StartupConflict):
                startup.set_enabled(True)
            with self.assertRaises(StartupConflict):
                startup.set_enabled(False)

    @staticmethod
    def no_entry():
        raise FileNotFoundError

    def test_startup_stale_detection_uses_completed_sessions(self) -> None:
        calendar = MarketCalendar()
        monday_open, _ = calendar.bounds("2026-11-30")
        _, friday_close = calendar.bounds("2026-11-27")
        self.assertFalse(market_collection_due(calendar, utc_text(friday_close), monday_open))
        self.assertFalse(market_collection_due(calendar, utc_text(friday_close), monday_open + timedelta(minutes=59)))
        self.assertTrue(market_collection_due(calendar, utc_text(friday_close), monday_open + timedelta(hours=1)))
        self.assertTrue(market_collection_due(calendar, None, monday_open))

    def test_catchup_coalesces_normal_runs_and_detects_a_wake_without_a_new_bar(self) -> None:
        now = datetime(2026, 11, 30, 15, 31, tzinfo=UTC)
        need_clock = Mock(return_value=True)
        job = Mock(return_value=True)
        monitor = CatchUpMonitor(job, need_clock)
        self.assertTrue(monitor.poll(now))
        need_clock.assert_called_once_with(now)
        self.assertFalse(monitor.dispatch(now + timedelta(seconds=10)))
        self.assertFalse(monitor.poll(now + timedelta(seconds=30)))
        need_clock.return_value = False
        wake = now + timedelta(minutes=3)
        self.assertTrue(monitor.poll(wake))
        self.assertFalse(monitor.poll(wake + timedelta(seconds=30)))
        self.assertEqual(job.call_count, 2)

    def test_wake_waits_for_busy_refresh_worker(self) -> None:
        now = datetime(2026, 11, 30, tzinfo=UTC)
        job = Mock(side_effect=[False, True])
        monitor = CatchUpMonitor(job, lambda _: False)
        self.assertFalse(monitor.poll(now))
        self.assertFalse(monitor.poll(now + timedelta(minutes=2)))
        self.assertTrue(monitor.wake_pending)
        self.assertTrue(monitor.poll(now + timedelta(minutes=2, seconds=30)))
        self.assertFalse(monitor.wake_pending)

    def test_native_suspend_counter_detects_a_short_resume(self) -> None:
        now = datetime(2026, 11, 30, tzinfo=UTC)
        job = Mock(return_value=True)
        monitor = CatchUpMonitor(job, lambda _: False)
        self.assertFalse(monitor.poll(now, suspended=43.25))
        self.assertTrue(monitor.poll(now + timedelta(seconds=30), suspended=51.0))
        self.assertFalse(monitor.poll(now + timedelta(seconds=60), suspended=51.0))
        job.assert_called_once()
