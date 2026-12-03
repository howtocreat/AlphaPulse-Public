from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import os

import httpx

from .collectors import CompanyNews, YahooMarket, collect_now
from .forecasting import configured_models, forecast_now
from .market_time import UTC, MarketCalendar, utc_text
from .paper_ledger import PaperDesk
from .pipeline import ConfigError, load_watchlist
from .reporting import grade_due
from .scheduler import market_collection_due
from .storage import ForecastStore


@dataclass(slots=True)
class CycleResult:
    market: dict[str, dict[str, float | None]] = field(default_factory=dict)
    added_news: int = 0
    forecasts: int = 0
    graded: int = 0
    models: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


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
        with httpx.Client(timeout=10, follow_redirects=True) as client:
            collection = collect_now(store, [item.symbol for item in watchlist], meta.get("benchmark_symbol", "SPY"),
                                     YahooMarket(calendar, client), CompanyNews(client, os.getenv("FINNHUB_API_KEY", "")),
                                     extra_market_symbols=extra)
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
    return result
