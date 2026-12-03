from __future__ import annotations

from datetime import datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.collectors import CompanyNews, YahooMarket, backfill_windows, collect_now, market_metrics
from alphapulse.forecasting import forecast_now, offline_models
from alphapulse.market_time import UTC, MarketCalendar, utc_text
from alphapulse.models import ForecastDetails, HourlyForecast, MarketBar, WatchlistItem
from alphapulse.reporting import grade_due
from alphapulse.storage import ForecastStore


class CollectorTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = ForecastStore(Path(tmp.name) / "alpha.db")
        self.calendar = MarketCalendar()

    def test_yahoo_completed_bars_and_early_close(self) -> None:
        frame = pd.DataFrame(
            [(100, 102, 99, 101, 30), (101, 105, 100, 104, 60)],
            columns=["Open", "High", "Low", "Close", "Volume"],
            index=pd.to_datetime(["2026-11-27T17:30Z", "2026-11-30T14:30Z"]),
        )
        with httpx.Client() as client, patch("alphapulse.collectors.yfinance.Ticker") as ticker:
            market = YahooMarket(self.calendar, client)
            ticker.return_value.history.return_value = frame
            bars = market.history("NVDA", datetime(2026, 11, 30, 15, tzinfo=UTC))
        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].closed_at_utc, "2026-11-27T18:00:00.000000Z")
        self.store.save_bars(bars)
        self.store.save_bars(bars)
        self.assertEqual(self.store.bars("NVDA", bars[0].captured_at_utc), bars)
        self.assertEqual(self.store.bars("NVDA", bars[0].closed_at_utc), [])
        self.assertEqual(market_metrics(bars)["price"], 101)

    def test_rss_deduplication_and_first_seen_cutoff(self) -> None:
        published = datetime.now(UTC) - timedelta(hours=1)

        def reply(request: httpx.Request) -> httpx.Response:
            if request.url.host == "finnhub.io":
                self.assertEqual(request.headers["X-Finnhub-Token"], "test")
                return httpx.Response(200, json=[{
                    "headline": "Another event", "url": "https://other.example/story", "datetime": published.timestamp(),
                }, {"headline": "Future", "url": "https://other.example/future", "datetime": published.timestamp() + 10000}])
            google = request.url.host == "news.google.com"
            title = "Market update - Example News" if google else "Market update"
            link = "https://news.google.com/rss/articles/example" if google else "https://example.com/article?utm_source=feed"
            return httpx.Response(200, text=f"""<rss version='2.0'><channel><title>Example</title><item>
                  <title>{title}</title><pubDate>{format_datetime(published)}</pubDate><link>{link}</link>
                  <source url='https://example.com'>Example News</source></item></channel></rss>""")

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            news = CompanyNews(client, "test")
            articles = news.yahoo("NVDA") + news.google("NVDA") + news.finnhub("NVDA")
        self.assertEqual(self.store.save_news(articles), 2)
        self.assertEqual(self.store.save_news(articles), 0)
        since = utc_text(published - timedelta(days=1))
        self.assertEqual(self.store.news("NVDA", utc_text(published + timedelta(minutes=1)), since), [])
        visible = self.store.news("NVDA", utc_text(datetime.now(UTC)), since)
        self.assertEqual({article.url for article in visible}, {"https://example.com/article", "https://other.example/story"})

    def test_source_failure_keeps_other_feeds_available(self) -> None:
        published = datetime.now(UTC) - timedelta(hours=1)
        backup = [{"content": {"title": "Backup story", "pubDate": utc_text(published),
                               "canonicalUrl": {"url": "https://finance.yahoo.com/news/example?utm_source=abc"}}},
                  {"content": {"title": "Future story", "pubDate": utc_text(published + timedelta(days=1)),
                               "canonicalUrl": {"url": "https://finance.yahoo.com/news/future"}}}]
        with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client:
            market = YahooMarket(self.calendar, client)
            with patch.object(market, "history", return_value=[]), patch("alphapulse.collectors.yfinance.Ticker") as ticker:
                ticker.return_value.get_news.return_value = backup
                result = collect_now(self.store, ["NVDA"], "SPY", market, CompanyNews(client))
        self.assertEqual(len(result.errors), 4)
        self.assertTrue(any("Google News RSS" in warning for warning in result.errors))
        self.assertEqual(result.added_news, 1)
        visible = self.store.news("NVDA", utc_text(datetime.now(UTC)), "0000")
        self.assertEqual(visible[0].source, "Yahoo Finance News")
        self.assertEqual(visible[0].url, "https://finance.yahoo.com/news/example")

    def test_yahoo_chart_keeps_completed_prices_on_market_timeout(self) -> None:
        opened = datetime(2026, 11, 30, 14, 30, tzinfo=UTC)

        def reply(request):
            self.assertEqual(request.url.host, "query1.finance.yahoo.com")
            self.assertEqual(request.url.params["interval"], "1h")
            data = {"timestamp": [opened.timestamp(), (opened + timedelta(hours=1)).timestamp()],
                    "indicators": {"quote": [{
                        "open": [100, 110], "high": [104, 115], "low": [99, 100],
                        "close": [103, 105], "volume": [500, None],
                    }]}}
            return httpx.Response(200, json={"chart": {"result": [data]}})

        with httpx.Client(transport=httpx.MockTransport(reply)) as client, patch("alphapulse.collectors.yfinance.Ticker") as ticker:
            ticker.return_value.history.side_effect = TimeoutError()
            bars = YahooMarket(self.calendar, client).history("NVDA", opened + timedelta(hours=1, minutes=5))
        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].close, 103)

    def test_gap_windows_cover_the_retention_period_without_holes(self) -> None:
        now = datetime(2026, 11, 30, 18, 35, tzinfo=UTC)
        self.assertEqual(backfill_windows(now, None), [])
        self.assertEqual(backfill_windows(now, now - timedelta(days=30)), [])
        gap = backfill_windows(now, now - timedelta(days=800))
        self.assertEqual((gap[0][0], gap[-1][1]), (now - timedelta(days=730), now))
        self.assertEqual(len(gap), 13)
        self.assertTrue(all(end - start <= timedelta(days=60) for start, end in gap))
        self.assertEqual([end for _, end in gap[:-1]], [start for start, _ in gap[1:]])

    def test_chart_fallback_preserves_an_explicit_backfill_range(self) -> None:
        opened = datetime(2026, 11, 30, 14, 30, tzinfo=UTC)
        window = opened - timedelta(days=45), opened + timedelta(days=1)

        def reply(request):
            params = request.url.params
            self.assertEqual(params["period1"], str(int(window[0].timestamp())))
            self.assertEqual(params["period2"], str(int(window[1].timestamp())))
            self.assertNotIn("range", params)
            data = {"timestamp": [int(opened.timestamp())], "indicators": {"quote": [
                {"open": [100], "high": [103], "low": [99], "close": [102], "volume": [100]},
            ]}}
            return httpx.Response(200, json={"chart": {"result": [data]}})

        with httpx.Client(transport=httpx.MockTransport(reply)) as client, \
                patch("alphapulse.collectors.yfinance.Ticker") as ticker, \
                patch("alphapulse.collectors.datetime", wraps=datetime) as clock:
            clock.now.return_value = opened + timedelta(days=2)
            ticker.return_value.history.side_effect = TimeoutError()
            rows = YahooMarket(self.calendar, client)._price_rows("ABC", window)
            self.assertEqual(rows, [(opened, (100, 103, 99, 102, 100))])
            self.assertEqual(ticker.return_value.history.call_args.kwargs["start"], window[0])
            self.assertEqual(ticker.return_value.history.call_args.kwargs["end"], window[1])

    def test_failed_history_chunk_retries_even_after_new_prices_advance(self) -> None:
        now = datetime(2026, 11, 30, 18, 35, tzinfo=UTC)
        anchor = self.calendar.latest_bar_close(now - timedelta(days=123))
        self.store.save_bars([MarketBar("ABC", utc_text(anchor - timedelta(hours=1)), utc_text(anchor),
                                      utc_text(anchor), 100, 100, 100, 100, 100)])
        windows = backfill_windows(now, anchor)
        failed = windows[0]
        recent = self.calendar.latest_bar_close(now) - timedelta(hours=1)

        def reply(_symbol, window):
            if window == failed:
                raise OSError("Temporary outage")
            opened = recent if window is None else list(self.calendar.bars_between(*window))[-1][0]
            return [(opened, (100, 100, 100, 100, 100))]

        with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client, \
                patch("alphapulse.collectors.datetime", wraps=datetime) as clock:
            clock.now.return_value = now
            market = YahooMarket(self.calendar, client)
            pending = []
            with patch.object(market, "_price_rows", side_effect=reply):
                bars = market.history("ABC", now, store=self.store, retries=pending)
            self.assertEqual(pending, [tuple(map(utc_text, failed))])
            self.store.save_market_collection(bars, {"ABC": pending})
            self.assertEqual(self.store.latest_bar_close("ABC", utc_text(now)), utc_text(recent + timedelta(hours=1)))
            self.assertFalse(bars[-1].history_only)
            self.assertTrue(bars[0].history_only)
            opened, _ = next(self.calendar.bars_between(*failed))
            recovered = []
            with patch.object(market, "_price_rows", side_effect=[
                [(opened, (100, 100, 100, 100, 100))], [(recent, (100, 100, 100, 100, 100))],
            ]) as prices:
                retried = market.history("ABC", now, store=self.store, retries=recovered)
            self.assertEqual([args.args[1] for args in prices.call_args_list], [failed, None])
            self.store.save_market_collection(retried, {"ABC": recovered})
            self.assertEqual(self.store.market_retries("ABC"), [])

    def test_old_exact_targets_grade_without_replaying_missed_forecasts(self) -> None:
        now = datetime(2026, 12, 1, 8, tzinfo=UTC)
        reference = datetime(2026, 9, 28, 15, 30, tzinfo=UTC)
        issued = utc_text(reference + timedelta(minutes=5))
        targets = self.calendar.horizons(reference)
        hours = {"1h": 1, "1d": 24, "5d": 120}
        forecasts = [HourlyForecast("ABC", issued, hours[horizon], 100, 0.5, 0.25, 0.25, 0, "HOLD_CASH", 0, "Test",
                      details=ForecastDetails("rules", horizon, utc_text(reference), issued, utc_text(target), 0.35, -1, 1))
                     for horizon, target in targets.items()]
        self.store.save_forecast_tick(forecasts)
        recent_close = self.calendar.latest_bar_close(now)
        self.store.save_bars([MarketBar("ABC", utc_text(recent_close - timedelta(minutes=30)), utc_text(recent_close),
                                       utc_text(now - timedelta(hours=1)), 100, 100, 100, 100, 100)])
        available = []
        for due in targets.values():
            session = self.calendar.session(due)
            opening = next(opened for opened, close in self.calendar.bars_between(session[0], due) if close == due)
            available.append((opening, (100, 105, 100, 105, 100)))
        with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client, \
                patch("alphapulse.collectors.datetime", wraps=datetime) as clock:
            clock.now.return_value = now
            market = YahooMarket(self.calendar, client)
            with patch.object(market, "_price_rows", side_effect=lambda _, window: available if window else []):
                recovered = market.history("ABC", now, store=self.store)
        self.assertEqual({bar.closed_at_utc for bar in recovered}, set(map(utc_text, targets.values())))
        self.assertTrue(all(bar.history_only and bar.captured_at_utc == utc_text(now) for bar in recovered))
        self.store.save_bars(recovered)
        self.assertEqual(grade_due(self.store, utc_text(now - timedelta(seconds=1))), 0)
        self.assertEqual(grade_due(self.store, utc_text(now)), 3)
        watchlist = [WatchlistItem("ABC", "Example", "Test")]
        self.assertEqual(forecast_now(self.store, watchlist, self.calendar, offline_models(), lambda: now), ([], []))
        self.assertEqual(len(self.store.score_rows()), 3)
