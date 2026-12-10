from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import os

import httpx

from .collectors import CompanyNews, YahooMarket, collect_now
from .events import SEC_CACHE_NAME, SecEdgar, collect_earnings_calendar
from .forecasting import configured_models, forecast_now
from .market_time import NEW_YORK, UTC, MarketCalendar, utc_text
from .paper_ledger import PaperDesk
from .pipeline import ConfigError, load_watchlist
from .reporting import grade_due
from .scheduler import market_collection_due
from .stage5 import configured_brief_provider, record_event_briefs
from .storage import ForecastStore


@dataclass(slots=True)
class CycleResult:
    market: dict[str, dict[str, float | None]] = field(default_factory=dict)
    added_news: int = 0
    forecasts: int = 0
    graded: int = 0
    models: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    added_events: int = 0


def collect_corporate_events(client, symbols, cache_path):
    if not symbols:
        return [], []
    today = datetime.now(NEW_YORK).date()
    with ThreadPoolExecutor(max_workers=5) as workers:
        filings = workers.submit(SecEdgar(client, cache_path).collect, symbols, today - timedelta(days=35), today)
        calendars = {symbol: workers.submit(collect_earnings_calendar, symbol) for symbol in symbols}
        by_symbol, errors = filings.result()
        events = [event for batch in by_symbol.values() for event in batch]
        warnings = [f"{symbol}: {error}" for symbol, error in errors.items()]
        for symbol, response in calendars.items():
            try:
                event = response.result()
                if event is not None:
                    events.append(event)
            except Exception as error:
                warnings.append(f"{symbol}: earnings calendar unavailable ({type(error).__name__})")
    return events, warnings


def catch_up_needed(config_path: Path, store: ForecastStore, calendar: MarketCalendar, expected_at: datetime) -> bool:
    try:
        _, meta = load_watchlist(config_path)
    except ConfigError:
        return False
    last_close = store.latest_bar_close(meta["benchmark_symbol"], utc_text(datetime.now(UTC)))
    return market_collection_due(calendar, last_close, expected_at)


def run_cycle(config_path: Path, store: ForecastStore, mode: str = "full") -> CycleResult:
    watchlist, meta = load_watchlist(config_path)
    calendar = MarketCalendar()
    desk = PaperDesk(store, calendar)
    epoch = desk.open(utc_text(datetime.now(UTC)), watchlist, meta)
    result = CycleResult()
    if mode != "cached":
        soon = utc_text(datetime.now(UTC) + timedelta(minutes=5))
        extra = [*store.pending_symbols(soon), *store.paper_market_symbols()]
        symbols = [item.symbol for item in watchlist]
        with httpx.Client(timeout=10, follow_redirects=True) as client, ThreadPoolExecutor(max_workers=1) as worker:
            corporate = worker.submit(collect_corporate_events, client, symbols, store.db_path.with_name(SEC_CACHE_NAME))
            collection = collect_now(store, symbols, meta.get("benchmark_symbol", "SPY"),
                                     YahooMarket(calendar, client), CompanyNews(client, os.getenv("FINNHUB_API_KEY", "")),
                                     extra_market_symbols=extra)
            events, event_warnings = corporate.result()
        result.added_events = store.save_events(events)
        result.warnings.extend(event_warnings)
        result.market = collection.market
        result.added_news = collection.added_news
        result.warnings.extend(collection.errors)
    if mode != "collect":
        result.graded = grade_due(store, utc_text(datetime.now(UTC)))
        with configured_models(cached_only=mode == "cached") as models:
            forecasts, issues = forecast_now(store, watchlist, calendar, models, benchmark=meta["benchmark_symbol"],
                                             band_mode=meta["band_mode"],
                                             intraday_multipliers=tuple(meta["intraday_variance_multipliers"]),
                                             temperature_scaling=meta["temperature_scaling"])
            result.models = [model.name for model in models]
        result.forecasts = len(forecasts)
        result.warnings.extend(issues)
    desk.sync(epoch, utc_text(datetime.now(UTC)))
    cutoff = datetime.now(UTC)
    provider = os.getenv("ALPHAPULSE_EVENT_BRIEF_PROVIDER", "").strip().lower()
    with ExitStack() as stack:
        cloud = None
        if provider and mode == "full":
            try:
                cloud = stack.enter_context(configured_brief_provider(provider))
            except Exception as error:
                result.warnings.append(f"Event Brief cloud provider unavailable ({type(error).__name__}).")
        symbols = [item.symbol for item in watchlist]
        result.warnings.extend(record_event_briefs(store, symbols, cutoff, cloud))
    return result
