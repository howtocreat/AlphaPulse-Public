from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from math import ceil
from zoneinfo import ZoneInfo

import exchange_calendars


UTC = timezone.utc
NEW_YORK = ZoneInfo("America/New_York")
HOUR = timedelta(hours=1)
PRE_MARKET_OPEN = time(4)
REGULAR_CLOSE = time(16)
AFTER_HOURS_CLOSE = time(20)


def utc_text(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required")
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _market_time(value: datetime) -> dict[str, str]:
    return {"et": value.astimezone(NEW_YORK).isoformat(), "utc": utc_text(value)}


class MarketCalendar:
    def __init__(self) -> None:
        self.exchange = exchange_calendars.get_calendar("XNYS", start="1990-01-01", end="2050-12-31")

    def session(self, at: datetime) -> tuple[datetime, datetime] | None:
        date = at.astimezone(NEW_YORK).date().isoformat()
        if not self.exchange.is_session(date):
            return None
        return self.bounds(date)

    def bounds(self, session: str) -> tuple[datetime, datetime]:
        return (
            self.exchange.session_open(session).to_pydatetime(),
            self.exchange.session_close(session).to_pydatetime(),
        )

    def sessions_between(self, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
        first = start.astimezone(NEW_YORK).date().isoformat()
        last = end.astimezone(NEW_YORK).date().isoformat()
        return [self.bounds(session) for session in self.exchange.sessions_in_range(first, last)]

    def next_session_bounds(self, at: datetime) -> tuple[datetime, datetime]:
        """Return the first regular session whose opening is strictly after at."""
        today = at.astimezone(NEW_YORK).date()
        session = self.exchange.date_to_session(today, direction="next")
        opened, closed = self.bounds(session)
        return self.bounds(self.exchange.next_session(session)) if opened <= at else (opened, closed)

    def status(self, at: datetime) -> dict:
        """Describe the XNYS market clock at a caller-supplied, timezone-aware instant."""
        as_of = utc_text(at)
        today = at.astimezone(NEW_YORK).date()
        next_open, _ = self.next_session_bounds(at)
        next_pre_market = datetime.combine(next_open.astimezone(NEW_YORK).date(), PRE_MARKET_OPEN, NEW_YORK)
        bounds = self.session(at)
        phase, transition, next_phase = "CLOSED", next_pre_market, "PRE_MARKET"
        opened = closed = None
        bars = []
        if bounds is not None:
            opened, closed = bounds
            pre_market = datetime.combine(today, PRE_MARKET_OPEN, NEW_YORK)
            after_hours_close = datetime.combine(today, AFTER_HOURS_CLOSE, NEW_YORK)
            if pre_market <= at < opened:
                phase, transition, next_phase = "PRE_MARKET", opened, "OPEN"
            elif opened <= at < closed:
                phase, transition, next_phase = "OPEN", closed, "AFTER_HOURS"
            elif closed <= at < after_hours_close:
                phase, transition, next_phase = "AFTER_HOURS", after_hours_close, "CLOSED"
            ends = self.session_bar_closes(opened, closed)
            bars = [{"open": _market_time(start), "close": _market_time(end),
                     "duration_minutes": (end - start) // timedelta(minutes=1)}
                    for start, end in zip([opened, *ends[:-1]], ends, strict=True)]

        end_date = today + timedelta(days=365)
        names = self.exchange.regular_holidays.holidays(today, end_date, return_name=True)
        holidays = {date.date(): "Exchange closure" for date in self.exchange.adhoc_holidays
                    if today <= date.date() <= end_date}
        holidays.update((date.date(), name) for date, name in names.items())
        exceptions = {date: {"date": date.isoformat(), "kind": "HOLIDAY", "name": name, "close": None}
                      for date, name in holidays.items() if date > today}
        early_days = self.exchange.early_closes
        early_days = early_days[early_days.slice_indexer((today + timedelta(days=1)).isoformat(), end_date.isoformat())]
        for day in early_days:
            date = day.date()
            exceptions[date] = {"date": date.isoformat(), "kind": "EARLY_CLOSE", "name": "Early close",
                                "close": _market_time(self.bounds(day)[1])}

        return {
            "as_of_utc": as_of,
            "session_date": today.isoformat(),
            "phase": phase,
            "session_open": _market_time(opened) if opened is not None else None,
            "session_close": _market_time(closed) if closed is not None else None,
            "is_early_close": closed is not None and closed.astimezone(NEW_YORK).time() < REGULAR_CLOSE,
            "is_holiday": bounds is None and today in holidays,
            "holiday_name": holidays.get(today) if bounds is None else None,
            "seconds_to_next_transition": ceil((transition.astimezone(UTC) - at.astimezone(UTC)).total_seconds()),
            "next_transition": {"phase": next_phase, "at": _market_time(transition)},
            "next_session_open": _market_time(next_open),
            "bars": bars,
            "upcoming_exceptions": [exceptions[date] for date in sorted(exceptions)[:3]],
        }

    def bar_close(self, opened_at: datetime) -> datetime | None:
        bounds = self.session(opened_at)
        if bounds is None:
            return None
        opened, closed = bounds
        if not opened <= opened_at < closed or (opened_at - opened) % HOUR:
            return None
        return min(opened_at + HOUR, closed)

    def session_bar_closes(self, opened: datetime, closed: datetime) -> list[datetime]:
        count = (closed - opened) // HOUR
        return [opened + HOUR * index for index in range(1, count + 1) if opened + HOUR * index < closed] + [closed]

    def latest_bar_close(self, at: datetime) -> datetime:
        bounds = self.session(at)
        if bounds is not None:
            closes = [close for close in self.session_bar_closes(*bounds) if close <= at]
            if closes:
                return closes[-1]
        date = at.astimezone(NEW_YORK).date()
        session = self.exchange.date_to_session(date, direction="previous")
        if bounds is not None:
            session = self.exchange.previous_session(session)
        return self.bounds(session)[1]

    def bars_between(self, start: datetime, end: datetime):
        """Yield complete regular-session intervals whose opening is at or after start."""
        for session_open, session_close in self.sessions_between(start, end):
            ends = self.session_bar_closes(session_open, session_close)
            for opened, closed in zip([session_open, *ends[:-1]], ends, strict=True):
                if start <= opened and closed <= end:
                    yield opened, closed

    def forecast_reference(self, at: datetime) -> datetime | None:
        bounds = self.session(at)
        if bounds is None or at > bounds[1] + timedelta(minutes=45):
            return None
        eligible = [close for close in self.session_bar_closes(*bounds) if close <= at - timedelta(minutes=3)]
        return eligible[-1] if eligible else None

    def horizons(self, reference: datetime) -> dict[str, datetime]:
        date = reference.astimezone(NEW_YORK).date()
        sessions = self.exchange.sessions_in_range(date.isoformat(), (date + timedelta(days=20)).isoformat())
        bounds = [self.bounds(session) for session in sessions[:6]]
        next_bar = next((close for close in self.session_bar_closes(*bounds[0]) if close > reference), None)
        return {"1h": next_bar or self.session_bar_closes(*bounds[1])[0], "1d": bounds[1][1], "5d": bounds[5][1]}

    def next_bar_open(self, at: datetime) -> datetime:
        date = at.astimezone(NEW_YORK).date().isoformat()
        session = self.exchange.date_to_session(date, direction="next")
        opened, closed = self.bounds(session)
        slot = opened + HOUR * max(0, (at - opened) // HOUR + 1)
        if slot < closed:
            return slot
        return self.bounds(self.exchange.next_session(session))[0]
