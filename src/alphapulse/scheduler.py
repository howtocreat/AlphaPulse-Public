from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
import sys
from threading import Lock

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.base import BaseTrigger

from .market_time import NEW_YORK, UTC, MarketCalendar, utc_text


REFRESH_DELAY = timedelta(minutes=5)
HEARTBEAT_SECONDS = 30
WAKE_GAP = timedelta(seconds=90)
RETRY_DELAY = timedelta(minutes=5)


def windows_suspended_seconds() -> float | None:
    if sys.platform != "win32":
        return None
    import ctypes

    kernel = ctypes.windll.kernel32
    awake = ctypes.c_ulonglong()
    try:
        ticks = kernel.GetTickCount64
        ticks.restype = ctypes.c_ulonglong
        if kernel.QueryUnbiasedInterruptTime(ctypes.byref(awake)):
            return max(0.0, ticks() / 1000 - awake.value / 10_000_000)
    except (AttributeError, OSError):
        pass
    return None


def market_collection_due(calendar: MarketCalendar, last_close: str | None, now: datetime) -> bool:
    return last_close is None or last_close < utc_text(calendar.latest_bar_close(now))


class CatchUpMonitor:
    """Coalesce startup, wake-up, and regular work around a single refresh callback."""

    def __init__(self, job: Callable[[], object], needs_prices: Callable[[datetime], bool]) -> None:
        self.job = job
        self.needs_prices = needs_prices
        self.last_poll: datetime | None = None
        self.last_attempt: datetime | None = None
        self.last_suspended: float | None = None
        self.wake_pending = False
        self.in_flight = Lock()

    def dispatch(self, now: datetime) -> bool:
        if not self.in_flight.acquire(blocking=False):
            return False
        try:
            if self.last_attempt is not None and timedelta() <= now - self.last_attempt < timedelta(seconds=20):
                return False
            if self.job() is False:
                return False
            self.last_attempt = now
            return True
        finally:
            self.in_flight.release()

    def poll(self, now: datetime, suspended: float | None = None) -> bool:
        startup = self.last_poll is None
        if suspended is not None and self.last_suspended is not None:
            woke = suspended - self.last_suspended >= 1
        else:
            woke = not startup and now - self.last_poll >= WAKE_GAP
        if woke:
            self.wake_pending = True
        self.last_poll = now
        self.last_suspended = suspended
        retry_wait = self.last_attempt is not None and timedelta() <= now - self.last_attempt < RETRY_DELAY
        if not self.wake_pending and (retry_wait or not self.needs_prices(now if startup else now - REFRESH_DELAY)):
            return False
        accepted = self.dispatch(now)
        if accepted:
            self.wake_pending = False
        return accepted


class MarketBarTrigger(BaseTrigger):
    def __init__(self, calendar: MarketCalendar) -> None:
        self.calendar = calendar

    def get_next_fire_time(self, previous_fire_time: datetime | None, now: datetime) -> datetime:
        # APScheduler advances from the last fire time when resolving misfires.
        start = now if previous_fire_time is None else previous_fire_time + timedelta(microseconds=1)
        bounds = self.calendar.session(start)
        if bounds is not None:
            for close in self.calendar.session_bar_closes(*bounds):
                if close + REFRESH_DELAY >= start:
                    return (close + REFRESH_DELAY).astimezone(NEW_YORK)
        next_bounds = self.calendar.next_session_bounds(start)
        first_close = self.calendar.session_bar_closes(*next_bounds)[0]
        return (first_close + REFRESH_DELAY).astimezone(NEW_YORK)


def hourly_scheduler(job: Callable[[], object], calendar: MarketCalendar | None = None, *,
                     needs_prices: Callable[[datetime], bool] | None = None) -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone=NEW_YORK)
    regular = job
    if needs_prices is not None:
        monitor = CatchUpMonitor(job, needs_prices)
        scheduler.add_job(lambda: monitor.poll(datetime.now(UTC), windows_suspended_seconds()), "interval", seconds=HEARTBEAT_SECONDS,
                          next_run_time=datetime.now(UTC), id="market-catch-up", coalesce=True,
                          max_instances=1, misfire_grace_time=None)
        regular = lambda: monitor.dispatch(datetime.now(UTC))
    scheduler.add_job(regular, MarketBarTrigger(calendar or MarketCalendar()),
                      id="hourly-refresh", coalesce=True, max_instances=1, misfire_grace_time=120)
    return scheduler
