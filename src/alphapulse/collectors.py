from __future__ import annotations

from calendar import timegm
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from statistics import mean
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

import feedparser
import httpx
import yfinance

from .market_time import HOUR, UTC, MarketCalendar, utc_text
from .models import EvidenceItem, MarketBar
from .storage import ForecastStore
from .volatility import HISTORY_BARS, intraday_reference, intraday_sigma, session_date, wilder_rsi


DEFAULT_HISTORY = timedelta(days=30)
HOURLY_RETENTION = timedelta(days=730)
BACKFILL_CHUNK = timedelta(days=60)
HistoryWindow = tuple[datetime, datetime]


def backfill_windows(requested_at: datetime, last_close: datetime | None,
                     additional: Sequence[HistoryWindow] = ()) -> list[HistoryWindow]:
    floor = requested_at - HOURLY_RETENTION
    needed = list(additional)
    if last_close is not None and last_close < requested_at - DEFAULT_HISTORY:
        needed.append((last_close, requested_at))
    merged: list[HistoryWindow] = []
    for start, end in sorted((max(start, floor), min(end, requested_at)) for start, end in needed):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], end)
        else:
            merged.append((start, end))
    windows = []
    for start, end in merged:
        while start < end:
            stop = min(start + BACKFILL_CHUNK, end)
            windows.append((start, stop))
            start = stop
    return windows


def canonical_url(url: str) -> str:
    try:
        parts = urlsplit(url.strip())
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
            return ""
        query = sorted(
            (key, value) for key, value in parse_qsl(parts.query)
            if not key.lower().startswith("utm_") and key.lower() not in {"gclid", "fbclid"}
        )
        return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path.rstrip("/") or "/", urlencode(query), ""))
    except ValueError:
        return ""


class YahooMarket:
    def __init__(self, calendar: MarketCalendar, client: httpx.Client) -> None:
        self.calendar = calendar
        self.client = client

    def history(self, symbol: str, requested_at: datetime, *, store: ForecastStore | None = None,
                retries: list[tuple[str, str]] | None = None) -> list[MarketBar]:
        last_close = None
        recovery = []
        if store is not None:
            cutoff = utc_text(requested_at)
            latest = store.latest_bar_close(symbol, cutoff)
            last_close = datetime.fromisoformat(latest) if latest else None
            recovery = [(datetime.fromisoformat(start), datetime.fromisoformat(end))
                        for start, end in store.market_retries(symbol)]
            for deadline in store.missing_due_closes(
                symbol, utc_text(requested_at - HOURLY_RETENTION + HOUR), utc_text(requested_at - DEFAULT_HISTORY),
            ):
                due = datetime.fromisoformat(deadline)
                recovery.append((due - HOUR, due))
        windows: list[HistoryWindow | None] = list(backfill_windows(requested_at, last_close, recovery))
        if last_close is None or last_close >= requested_at - DEFAULT_HISTORY:
            windows.append(None)
        bars = {}
        error = None
        latest_close = self.calendar.latest_bar_close(requested_at)
        for window in windows:
            try:
                rows = self._price_rows(symbol, window)
                if window is not None:
                    rows = [(opened, values) for opened, values in rows
                            if opened.tzinfo is not None and window[0] <= opened < window[1]]
                batch = self._bars(symbol, requested_at, rows, latest_close)
            except Exception as failure:
                error, batch = failure, []
            if batch:
                for bar in batch:
                    bars.setdefault(bar.closed_at_utc, bar)
            elif window is not None and retries is not None:
                until = min(requested_at, window[1] + HOUR)
                if any(opened < window[1] for opened, _ in self.calendar.bars_between(window[0], until)):
                    retries.append((utc_text(window[0]), utc_text(window[1])))
        if error is not None and not bars:
            raise error
        return [bars[closed] for closed in sorted(bars)]

    def _price_rows(self, symbol: str, window: HistoryWindow | None) -> list[tuple[datetime, tuple]]:
        if window is not None:
            # The oldest boundary moves while Yahoo receives the request.
            start = max(window[0], datetime.now(UTC) - HOURLY_RETENTION + timedelta(minutes=1))
            if start >= window[1]:
                return []
            window = start, window[1]
        period = {"period": "1mo"} if window is None else {"start": window[0], "end": window[1]}
        try:
            frame = yfinance.Ticker(symbol).history(
                **period, interval="1h", prepost=False, auto_adjust=False, actions=False, timeout=7, raise_errors=True,
            )
            if not frame.empty:
                return [(timestamp.to_pydatetime(), tuple(row[key] for key in ("Open", "High", "Low", "Close", "Volume")))
                        for timestamp, row in frame.iterrows()]
        except (OSError, yfinance.exceptions.YFException):
            pass
        return self._chart_rows(symbol, window)

    def _chart_rows(self, symbol: str, window: HistoryWindow | None) -> list[tuple[datetime, tuple]]:
        endpoint = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}"
        params = {"interval": "1h", "includePrePost": "false"}
        if window is None:
            params["range"] = "1mo"
        else:
            params.update(period1=int(window[0].timestamp()), period2=int(window[1].timestamp()))
        headers = {"User-Agent": "Mozilla/5.0 AlphaPulse"}
        try:
            response = self.client.get(endpoint, params=params, headers=headers, timeout=6)
        except (httpx.TimeoutException, httpx.NetworkError):
            response = self.client.get(endpoint, params=params, headers=headers, timeout=9)
        response.raise_for_status()
        chart = response.json()
        try:
            result = chart["chart"]["result"][0]
            quotes = result["indicators"]["quote"][0]
            values = zip(result["timestamp"], *(quotes[key] for key in ("open", "high", "low", "close", "volume")), strict=True)
            return [(datetime.fromtimestamp(epoch, UTC), tuple(prices)) for epoch, *prices in values]
        except (KeyError, TypeError, ValueError, IndexError, OverflowError, OSError) as error:
            raise ValueError("Invalid Yahoo hourly chart response") from error

    def _bars(self, symbol: str, requested_at: datetime, rows, latest_close: datetime) -> list[MarketBar]:
        captured_at = datetime.now(UTC)
        bars = []
        for opened, row in rows:
            if opened.tzinfo is None:
                continue
            closed = self.calendar.bar_close(opened)
            if closed is None or closed > min(captured_at, requested_at):
                continue
            try:
                prices = [float(value) for value in row]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in prices) or min(prices[:4]) <= 0 or prices[4] < 0:
                continue
            if prices[2] > min(prices[0], prices[3]) or prices[1] < max(prices[0], prices[3]):
                continue
            history_only = closed != latest_close or captured_at - closed >= HOUR
            bars.append(MarketBar(symbol, utc_text(opened), utc_text(closed), utc_text(captured_at), *prices, history_only))
        return sorted(bars, key=lambda bar: bar.closed_at_utc)


def market_metrics(bars: Sequence[MarketBar], calendar: MarketCalendar | None = None) -> dict[str, float | None]:
    latest = bars[-1]
    previous = bars[:-1]
    baseline = mean(bar.volume for bar in previous[-20:]) if previous else 0
    date = session_date(latest)
    day_bars = [bar for bar in bars if session_date(bar) == date]
    day_volume = sum(bar.volume for bar in day_bars)
    vwap = sum((bar.high + bar.low + bar.close) / 3 * bar.volume for bar in day_bars) / day_volume if day_volume else 0
    ranges = []
    for index in range(max(0, len(bars) - 14), len(bars)):
        current = bars[index]
        reference = intraday_reference(current, bars[index - 1] if index else None)
        ranges.append(max(current.high, reference) - min(current.low, reference))
    prior = previous[-1] if previous else None
    gap_pct = None
    if prior is not None and session_date(prior) != date:
        calendar = calendar or MarketCalendar()
        prior_end = datetime.fromisoformat(prior.closed_at_utc)
        prior_bounds = calendar.session(prior_end)
        if (prior_bounds is not None and prior_end == prior_bounds[1]
                and calendar.next_session_bounds(prior_end)[0] == datetime.fromisoformat(latest.opened_at_utc)):
            gap_pct = (latest.open / prior.close - 1) * 100
    return {
        "price": latest.close,
        "change_pct": (latest.close / intraday_reference(latest, prior) - 1) * 100,
        "gap_pct": gap_pct,
        "volume_ratio": latest.volume / baseline if baseline else None,
        "vwap_gap_pct": (latest.close / vwap - 1) * 100 if vwap else None,
        "rsi14": wilder_rsi([bar.close for bar in bars]),
        "atr14": mean(ranges) if len(ranges) == 14 else None,
        "intraday_volatility_pct": intraday_sigma(bars) * 100,
        "drawdown_pct": (latest.close / max(bar.high for bar in day_bars) - 1) * 100,
    }


class CompanyNews:
    def __init__(self, client: httpx.Client, finnhub_key: str = "") -> None:
        self.client = client
        self.finnhub_key = finnhub_key

    def yahoo(self, symbol: str) -> list[EvidenceItem]:
        return self._rss(symbol, "Yahoo RSS", "https://feeds.finance.yahoo.com/rss/2.0/headline",
                         {"s": symbol, "region": "US", "lang": "en-US"}, timeout=5)

    def yahoo_finance(self, symbol: str) -> list[EvidenceItem]:
        records = yfinance.Ticker(symbol).get_news(count=12, tab="news")
        received = datetime.now(UTC)
        articles = []
        for record in records:
            content = record.get("content") if isinstance(record, dict) else None
            if not isinstance(content, dict):
                continue
            try:
                published = datetime.fromisoformat(content.get("pubDate", ""))
            except (TypeError, ValueError):
                continue
            if published.tzinfo is None:
                continue
            links = [content.get(key) for key in ("canonicalUrl", "clickThroughUrl")]
            link = next((entry["url"] for entry in links if isinstance(entry, dict)
                         and isinstance(entry.get("url"), str) and canonical_url(entry["url"])), "")
            item = self._article(symbol, "Yahoo Finance News", content.get("title"), link, published.timestamp(), received)
            if item is not None:
                articles.append(item)
        return articles

    def google(self, symbol: str) -> list[EvidenceItem]:
        return self._rss(symbol, "Google News RSS", "https://news.google.com/rss/search",
                         {"q": f'"{symbol}" stock when:3d', "hl": "en-US", "gl": "US", "ceid": "US:en"})

    def _rss(self, symbol: str, source: str, url: str, params: dict[str, str], timeout: int = 10) -> list[EvidenceItem]:
        response = self.client.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        feed = feedparser.parse(response.content)
        if feed.get("bozo") and not feed.entries:
            raise ValueError(f"Invalid {source} response")
        received = datetime.now(UTC)
        articles = []
        for entry in feed.entries:
            title = entry.get("title")
            publisher = entry.get("source", {}).get("title")
            if source == "Google News RSS" and title and publisher:
                title = title.removesuffix(f" - {publisher}")
            item = self._article(symbol, source, title, entry.get("link"),
                                 timegm(entry.published_parsed) if entry.get("published_parsed") else None, received)
            if item is not None:
                articles.append(item)
        return articles

    def finnhub(self, symbol: str) -> list[EvidenceItem]:
        now = datetime.now(UTC)
        response = self.client.get(
            "https://finnhub.io/api/v1/company-news",
            headers={"X-Finnhub-Token": self.finnhub_key},
            params={"symbol": symbol, "from": (now - timedelta(days=3)).date().isoformat(), "to": now.date().isoformat()},
        )
        response.raise_for_status()
        received = datetime.now(UTC)
        records = response.json()
        if not isinstance(records, list):
            raise ValueError("Invalid Finnhub company news response")
        return [item for record in records if isinstance(record, dict)
                if (item := self._article(symbol, "Finnhub", record.get("headline"), record.get("url"),
                                          record.get("datetime"), received)) is not None]

    @staticmethod
    def _article(symbol: str, source: str, title: str | None, url: str | None,
                 published_epoch: float | None, received: datetime) -> EvidenceItem | None:
        if not isinstance(title, str) or not title.strip() or not isinstance(url, str) or not isinstance(published_epoch, (int, float)):
            return None
        url = canonical_url(url)
        try:
            published = datetime.fromtimestamp(published_epoch, UTC)
        except (ValueError, OverflowError, OSError):
            return None
        if not url or not received - timedelta(days=3) <= published <= received:
            return None
        return EvidenceItem(symbol, utc_text(received), source, "news", " ".join(title.split())[:500], 0.0,
                            url, utc_text(published))


@dataclass(slots=True)
class CollectionResult:
    market: dict[str, dict[str, float | None]] = field(default_factory=dict)
    added_news: int = 0
    errors: list[str] = field(default_factory=list)


def collect_now(store: ForecastStore, symbols: Sequence[str], benchmark: str, market: YahooMarket,
                news: CompanyNews, clock: Callable[[], datetime] = lambda: datetime.now(UTC),
                extra_market_symbols: Sequence[str] = ()) -> CollectionResult:
    result = CollectionResult()
    market_symbols = dict.fromkeys([*symbols, benchmark, *extra_market_symbols])

    def fetch_market(symbol: str) -> tuple[list[MarketBar], str, list[tuple[str, str]]]:
        retries: list[tuple[str, str]] = []
        try:
            bars = market.history(symbol, clock(), store=store, retries=retries)
            return bars, "", retries
        except Exception as error:
            return [], type(error).__name__, retries

    feeds = [("Yahoo RSS", news.yahoo), ("Google News RSS", news.google)]
    if news.finnhub_key:
        feeds.append(("Finnhub", news.finnhub))

    def fetch_news(task: tuple) -> tuple[list[EvidenceItem], str]:
        symbol, name, fetch = task
        try:
            return fetch(symbol), ""
        except (httpx.HTTPError, ValueError) as error:
            issue = f"{symbol} {name}: {type(error).__name__}"
        if name != "Yahoo RSS":
            return [], issue
        try:
            alternative = news.yahoo_finance(symbol)
        except Exception as error:
            return [], f"{issue} · Yahoo Finance News: {type(error).__name__}"
        return alternative, f"{issue} · Yahoo Finance News: {len(alternative):,} articles available"

    tasks = [(symbol, name, fetch) for symbol in dict.fromkeys(symbols) for name, fetch in feeds]
    with ThreadPoolExecutor(max_workers=3) as pool:
        collected = dict(zip(market_symbols, pool.map(fetch_market, market_symbols), strict=True))
    store.save_market_collection(
        [bar for bars, _, _ in collected.values() for bar in bars],
        {symbol: retries for symbol, (bars, issue, retries) in collected.items() if not issue or retries},
    )
    for symbol, (bars, issue, retries) in collected.items():
        if not bars:
            result.errors.append(f"{symbol} Yahoo Market: {issue or 'no completed regular-session bars'}")
            continue
        if retries:
            result.errors.append(f"{symbol} Yahoo Market: {len(retries)} history window(s) will retry")
        available = store.bars(symbol, utc_text(clock()), limit=HISTORY_BARS)
        if available:
            result.market[symbol] = market_metrics(available, market.calendar)
    with ThreadPoolExecutor(max_workers=6) as pool:
        articles = []
        for items, issue in pool.map(fetch_news, tasks):
            if issue:
                result.errors.append(issue)
            articles.extend(items)
        result.added_news = store.save_news(sorted(articles, key=lambda item: item.captured_at_utc))
    return result
