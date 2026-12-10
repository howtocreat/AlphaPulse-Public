from __future__ import annotations

from datetime import datetime, timedelta
import json
from math import cos, sin

from .engine import decide_paper_action
from .events import CorporateEvent, scheduled_earnings
from .forecasting import forecast_now, offline_models
from .market_time import NEW_YORK, UTC, MarketCalendar, utc_text
from .models import EvidenceItem, MarketBar, PaperAction, WatchlistItem
from .reporting import grade_due
from .stage5 import record_event_briefs
from .storage import ForecastStore
from .volatility import DEFAULT_INTRADAY_MULTIPLIERS


def _sample_allocation(up: float, down: float) -> tuple[PaperAction, float]:
    """Exercise state changes using the sample's synthetic forecasts."""
    edge = up - down
    if edge > 0.012:
        return "PAPER_LONG", min(0.25, 0.08 + 1.5 * edge)
    return decide_paper_action(up, down)


def seed_sample(store: ForecastStore, watchlist: list[WatchlistItem], benchmark: str, band_mode: str = "adaptive",
                intraday_multipliers: tuple[float, float] = DEFAULT_INTRADAY_MULTIPLIERS, *,
                temperature_scaling: bool = False, event_now: datetime | None = None) -> int:
    calendar = MarketCalendar()
    now = event_now or datetime.now(UTC)
    _, ended = next((opened, closed) for opened, closed in reversed(calendar.sessions_between(
        now - timedelta(days=10), now)) if closed + timedelta(minutes=5) <= now)
    published = utc_text(ended - timedelta(minutes=15))
    received = utc_text(ended + timedelta(minutes=1))
    upcoming, _ = calendar.next_session_bounds(now + timedelta(days=3))
    date = upcoming.astimezone(NEW_YORK).date()
    store.save_events([event for item in watchlist for event in (
        CorporateEvent(item.symbol, f"sample-filing:{published}", "official_sec", "8-K",
                       "Synthetic 8-K earnings release", "Offline chart example.", "Offline Sample", "",
                       published, published, received, "reported",
                       json.dumps({"published_precision": "second", "items": ["2.02"]})),
        scheduled_earnings(item.symbol, date, date, now, source="Offline Sample", url=""),
    )])
    sessions = calendar.exchange.sessions_in_range("2026-11-16", "2026-11-27")
    symbols = list(dict.fromkeys([*(item.symbol for item in watchlist), benchmark]))
    models = offline_models()
    sample_headlines = [
        "Example beats guidance as demand accelerates",
        "Example faces a lawsuit amid product recall",
        "Example wins a contract after sector upgrade",
    ]
    total = 0
    sequence = 0
    for session in sessions:
        opened, closed = calendar.bounds(session)
        for ended in calendar.session_bar_closes(opened, closed):
            captured = ended + timedelta(minutes=1)
            issue = ended + timedelta(minutes=5)
            bar_time, receipt, reference = utc_text(opened), utc_text(captured), utc_text(ended)
            bars = []
            for index, symbol in enumerate(symbols):
                base = 83 + index * 23
                phase = sequence * 0.49 + index * 0.6
                change = 0.009 * sin(phase) + 0.004 * cos(sequence / 3) + 0.001
                if symbol == benchmark:
                    change /= 6
                start = base * (1 + sequence * 0.0013 + 0.034 * sin(phase / 3))
                finish = start * (1 + change)
                bars.append(MarketBar(symbol, bar_time, reference, receipt, start, max(start, finish) * 1.002,
                                      min(start, finish) * 0.998, finish, 14000 + 2200 * cos(phase)))
            store.save_bars(bars)
            grade_due(store, receipt)
            if sequence % 2 == 0:
                headline = sample_headlines[(sequence // 2) % len(sample_headlines)]
                store.save_news([EvidenceItem(
                    item.symbol, utc_text(ended - timedelta(minutes=4)), "Offline Sample", "news",
                    f"{headline} ({sequence})", 0, f"sample:news/{sequence}",
                    utc_text(ended - timedelta(minutes=15)),
                ) for item in watchlist])
                forecasts, _ = forecast_now(store, watchlist, calendar, models, lambda: issue,
                                             source="Offline Sample", benchmark=benchmark, band_mode=band_mode,
                                             intraday_multipliers=intraday_multipliers, temperature_scaling=temperature_scaling,
                                             paper_allocation=_sample_allocation)
                total += len(forecasts)
            opened = ended
            sequence += 1
    record_event_briefs(store, (item.symbol for item in watchlist), now, clock=lambda: now)
    return total
