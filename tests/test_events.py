from dataclasses import replace
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.events import (
    CorporateEvent, SecEdgar, SecRateLimiter, collect_earnings_calendar, parse_sec_filings, price_move_since_publish,
    scheduled_earnings,
)
from alphapulse.market_time import utc_text
from alphapulse.models import EvidenceItem, MarketBar
from alphapulse.replay_events import HISTORICAL_SEC, visible_replay_events
from alphapulse.storage import ForecastStore, read_only_snapshot


def stamp(value):
    return utc_text(datetime.fromisoformat(value))


def sec_data():
    return {"form": ["8-K", "NT 10-Q", "10-K", "4"],
            "accessionNumber": [f"0001045810-26-{i:06}" for i in range(4)],
            "filingDate": ["2026-12-03", "2026-12-04", "2026-12-04", "2026-12-04"],
            "reportDate": ["2026-12-02", "", "", ""],
            "acceptanceDateTime": ["2026-12-03T11:00:01-05:00", "2026-12-04T16:45:13", "", ""],
            "items": ["2.02,5.02,8.01", "", "", ""]}


class SecEventTests(unittest.TestCase):
    def test_sec_acceptance_seconds_items_and_conservative_date_precision(self):
        at = datetime.fromisoformat("2026-12-05T08:00Z")
        early, late, date_only = parse_sec_filings("NVDA", 1045810, sec_data(), at)
        self.assertEqual(early.published_at_utc, stamp("2026-12-03T16:00:01Z"))
        self.assertEqual(early.occurred_at_utc, stamp("2026-12-02T05:00Z"))
        self.assertEqual(early.metadata["items"], ["2.02", "5.02", "8.01"])
        self.assertIn("Earnings release", early.title)
        self.assertEqual(early.status, "reported")
        self.assertEqual(late.published_at_utc, stamp("2026-12-04T21:45:13Z"))
        self.assertEqual(late.captured_at_utc, utc_text(at))
        self.assertEqual(late.url, "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000001/0001045810-26-000001-index.htm")
        self.assertEqual(date_only.metadata["published_precision"], "date")
        self.assertEqual(date_only.published_at_utc, stamp("2026-12-05T04:59:59.999999Z"))
        self.assertEqual([e.form_type for e in parse_sec_filings("NVDA", 1045810, sec_data(),
                         datetime.fromisoformat("2026-12-04T22:00Z"))], ["8-K", "NT 10-Q"])

    def test_sec_mock_limits_requests_uses_cache_and_survives_a_timeout(self):
        at = datetime.fromisoformat("2026-12-05T08:00Z")
        elapsed = 0.0
        requests = []

        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds

        def response(request):
            requests.append((elapsed, request.url.path, request.headers["User-Agent"]))
            if request.url.path.endswith("company_tickers.json"):
                return httpx.Response(200, json={"0": {"ticker": "NVDA", "cik_str": 1045810},
                                                "1": {"ticker": "AAPL", "cik_str": 320193}})
            if "320193" in request.url.path:
                raise httpx.ReadTimeout("Fixture timeout")
            if "-submissions-" in request.url.path:
                return httpx.Response(200, json=sec_data())
            return httpx.Response(200, json={"filings": {"recent": sec_data(), "files": [
                {"name": "CIK0001045810-submissions-001.json", "filingFrom": "2025-01-01", "filingTo": "2026-12-15"},
                {"name": "CIK0001045810-submissions-002.json", "filingFrom": "2000-01-01", "filingTo": "2000-03-12"},
            ]}})

        with TemporaryDirectory() as tmp, httpx.Client(transport=httpx.MockTransport(response)) as client:
            cache = Path(tmp) / "sec.json"
            limiter = SecRateLimiter(lambda: elapsed, advance)
            with patch.dict("os.environ", {"ALPHAPULSE_SEC_USER_AGENT": "Fixture analyst analyst@example.test"}):
                sec = SecEdgar(client, cache, clock=lambda: at, limiter=limiter)
            records, failures = sec.collect(["NVDA", "AAPL"], date(2026, 12, 1), date(2026, 12, 10), include_archives=True)
            self.assertEqual(len(records["NVDA"]), 3)
            self.assertEqual(failures, {"AAPL": "SEC EDGAR: ReadTimeout"})
            self.assertEqual(sec.ticker_map()["NVDA"], 1045810)
            self.assertEqual(json.loads(cache.read_text())["NVDA"], 1045810)
        self.assertEqual(len(requests), 4)
        self.assertTrue(all(b[0] - a[0] >= 0.2 for a, b in zip(requests, requests[1:])))
        self.assertTrue(all(row[2] == "Fixture analyst analyst@example.test" for row in requests))

    def test_rate_limit_rejection_defers_further_requests(self):
        responder = Mock(return_value=httpx.Response(429, headers={"Retry-After": "120"}))
        with httpx.Client(transport=httpx.MockTransport(responder)) as client:
            limiter = SecRateLimiter(lambda: 0.0, lambda _: None)
            self.assertEqual(limiter.get(client, "https://data.sec.gov", {}).status_code, 429)
            with self.assertRaisesRegex(ValueError, "fair-access cooldown"):
                limiter.get(client, "https://www.sec.gov", {})
        responder.assert_called_once()

    def test_nvda_december_3_and_4_point_in_time_boundaries(self):
        early, official, _ = parse_sec_filings("NVDA", 1045810, sec_data(), datetime.fromisoformat("2026-12-05T08:00Z"))

        def media(key, published, captured):
            return CorporateEvent("NVDA", key, "media_news", "", key, key, "Fixture Media", "",
                                  stamp(published), stamp(published), stamp(captured), "reported", "{}")

        hearing = media("December 3 hearing", "2026-12-03T14:00-05:00", "2026-12-03T14:10-05:00")
        delay = media("December 4 media story", "2026-12-03T16:00-05:00", "2026-12-04T10:35-05:00")
        records = [(early, HISTORICAL_SEC), (hearing, "live_capture"), (delay, "live_capture"), (official, HISTORICAL_SEC)]
        for cutoff, expected in (
            ("2026-12-03T16:05-05:00", [early, hearing]),
            ("2026-12-04T10:35-05:00", [early, hearing, delay]),
            ("2026-12-04T16:45:12-05:00", [early, hearing, delay]),
            ("2026-12-04T16:45:13-05:00", [early, hearing, delay, official]),
        ):
            self.assertEqual(visible_replay_events(records, "NVDA", stamp("2026-12-01T00:00Z"), stamp(cutoff)), expected)
        self.assertEqual(visible_replay_events([(early, "live_capture")], "NVDA", "", stamp("2026-12-03T16:05-05:00")), [])

    def test_calendar_history_preserves_the_schedule_known_at_each_cutoff(self):
        at = datetime.fromisoformat("2026-12-04T11:00-05:00")
        ticker = Mock()
        ticker.calendar = {"Earnings Date": [date(2026, 12, 1), date(2026, 12, 15), date(2026, 12, 16)]}
        with patch("yfinance.Ticker", return_value=ticker):
            first = collect_earnings_calendar("NVDA", lambda: at)
        self.assertEqual(first.metadata["first_et_date"], "2026-12-15")
        self.assertEqual(first.metadata["last_et_date"], "2026-12-16")
        day = date(2026, 12, 20)
        latest = scheduled_earnings("NVDA", day, day, at + timedelta(hours=2))
        with TemporaryDirectory() as tmp:
            store = ForecastStore(Path(tmp) / "live.db")
            self.assertEqual(store.save_events([first, latest]), 2)
            self.assertEqual(store.save_events([first, latest]), 0)
            self.assertIsNone(store.upcoming_earnings("NVDA", utc_text(at - timedelta(seconds=1))))
            self.assertEqual(store.upcoming_earnings("NVDA", utc_text(at)), first)
            self.assertEqual(store.upcoming_earnings("NVDA", utc_text(at + timedelta(hours=2))), latest)
            store.save_news([EvidenceItem("NVDA", utc_text(at), "Media", "news", "Test headline", 0,
                                          "https://example.test/1", utc_text(at))])
            with read_only_snapshot(store.db_path) as conn:
                kinds = {row[0] for row in conn.execute("SELECT DISTINCT event_kind FROM corporate_event_timeline")}
            self.assertEqual(kinds, {"scheduled_earnings", "media_news"})

    def test_price_reaction_uses_only_completed_and_visible_bars(self):
        def bar(before, end, close, received=None):
            return MarketBar("NVDA", stamp(before), stamp(end), stamp(received or end), close, close, close, close, 10)

        published, captured, reference = "2026-12-03T13:00Z", "2026-12-03T13:11Z", "2026-12-03T14:00Z"
        bars = [bar("2026-12-03T11:00Z", "2026-12-03T12:00Z", 100),
                bar("2026-12-03T12:00Z", "2026-12-03T13:00Z", 102),
                bar("2026-12-03T13:00Z", "2026-12-03T14:00Z", 112, "2026-12-03T14:01Z"),
                bar("2026-12-03T14:00Z", "2026-12-03T15:00Z", 120)]
        result = price_move_since_publish(published, captured, reference, bars)
        self.assertEqual(result["ingest_delay_minutes"], 11)
        self.assertAlmostEqual(result["move_since_publish_pct"], 2)
        self.assertEqual(result["freshness_tag"], "partially_priced_in")
        priced = price_move_since_publish(published, captured, reference, bars, bars_visible_at_utc="2026-12-03T14:05Z")
        self.assertAlmostEqual(priced["move_since_publish_pct"], 12)
        little = price_move_since_publish(published, captured, reference, [bars[0], replace(bars[1], close=100.2)])
        self.assertEqual(little["freshness_tag"], "fresh_pre_move")
        after = "2026-12-03T14:01Z"
        for release in (published, after):
            delayed = price_move_since_publish(release, after, reference, bars, bars_visible_at_utc="2026-12-03T14:05Z")
            self.assertTrue(delayed["post_cutoff"])
            self.assertIsNone(delayed["move_since_publish_pct"])
            self.assertEqual(delayed["freshness_tag"], "post_cutoff_next_cycle")
        self.assertIsNone(price_move_since_publish(published, captured, reference, bars, published_precision="date")
                          ["ingest_delay_minutes"])
