from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.dashboard import WatchlistConfig, create_app
from alphapulse.events import parse_sec_filings
from alphapulse.market_time import utc_text
from alphapulse.models import ForecastDetails, HourlyForecast, MarketBar
from alphapulse.observation import CycleResult
from alphapulse.replay import ADAPTIVE_CONTRACT, FIXED_CONTRACT
from alphapulse.replay_store import freeze_backfill, save_stage3_experiment
from alphapulse.stage5 import record_event_briefs
from alphapulse.storage import ForecastStore


HEADERS = {"X-AlphaPulse-Local": "1"}


class DashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        base = root / "base.json"
        base.write_text('{"watchlist": [{"symbol": "ABC", "name": "Example", "sector": "Test"}]}', encoding="utf-8")
        self.settings = WatchlistConfig(base, root / "local.json")
        self.store = ForecastStore(root / "data.db")

    def test_sample_dashboard_has_populated_chart_and_evidence(self) -> None:
        self.store.protect_dataset(sample=True)
        startup = Mock(available=True)
        with TestClient(create_app(self.store, self.settings, sample=True, schedule=False, startup=startup),
                        base_url="http://127.0.0.1") as client:
            page = client.get("/")
            self.assertIn("Market Observatory", page.text)
            self.assertIn("Live Trade Blotter", page.text)
            self.assertIn('<html lang="en">', page.text)
            self.assertNotRegex(page.text, r"[\u4e00-\u9fff]")
            self.assertIn("frame-ancestors 'none'", page.headers["content-security-policy"])
            health = client.get("/health").json()
            self.assertTrue(health["paper_only"])
            self.assertTrue(health["sample"])
            self.assertIn("drawEquity", client.get("/assets/app.js").text)
            clock = client.get("/api/market-clock")
            self.assertEqual(clock.status_code, 200)
            self.assertIn(clock.json()["phase"], {"PRE_MARKET", "OPEN", "AFTER_HOURS", "CLOSED"})
            self.assertIsNone(clock.json()["next_run"])
            overview = client.get("/api/overview").json()
            self.assertIsNone(overview["next_run"])
            self.assertEqual(overview["symbols"][0]["symbol"], "ABC")
            self.assertEqual(overview["models"], ["rules", "climatology", "persistence"])
            self.assertNotIn("(0)", overview["symbols"][0]["headline"]["headline"])
            timeline = client.get("/api/timeline/ABC?horizon=1d").json()
            self.assertGreater(len(timeline), 1)
            self.assertEqual(len(timeline[-1]["opinions"]), 3)
            self.assertEqual(timeline[-1]["details"]["interval_coverage"], 0.8)
            self.assertEqual(timeline[-1]["details"]["evidence"][0]["source"], "Offline Sample")
            self.assertNotRegex(str(timeline), r"[\u4e00-\u9fff]")
            self.assertEqual(timeline[-1]["details"]["evidence"][0]["url"], "")
            risk = client.get("/api/risk-card/ABC").json()
            self.assertTrue(risk["sample"])
            self.assertIsNotNone(risk["interval_80"])
            self.assertEqual(risk["live_forward"]["samples"], 0)
            self.assertEqual(risk["forward_post_close"]["settled_days"], 0)
            self.assertEqual(risk["event_brief"]["source_mode"], "deterministic")
            self.assertIn("filed financial results", risk["event_brief"]["plain_english_summary"])
            for label in ("T+1 Settlement", "Good Faith Violation", "Slippage", "Market on Open",
                          "Limit Order", "80% Move Range", "Brier Score"):
                self.assertRegex(page.text, rf'class="glossary[^"]*" tabindex="0"[^>]+>{re.escape(label)}')
            self.assertIn('<option value="outside">Outside 80% Range</option>', page.text)
            self.assertTrue(any(row["inside_range_80"] is False for row in timeline))
            self.assertTrue(any(row["inside_range_80"] is True for row in timeline))
            self.assertTrue(any(row["inside_range_80"] is None for row in timeline))
            response = client.get("/api/scoreboard?model=rules&horizon=1h")
            self.assertEqual(response.status_code, 200)
            report = response.json()
            self.assertGreater(len(report["equity"]["points"]), 10)
            rules, = report["calibration"]
            self.assertGreater(rules["settled"], 0)
            self.assertEqual(rules["interval"]["samples"], rules["settled"])
            self.assertEqual(rules["vs_climatology"]["samples"], rules["settled"])
            self.assertEqual(len(rules["vs_climatology"]["bss_ci"]), 2)
            self.assertEqual([row["model"] for row in report["comparison"]], ["rules", "climatology", "persistence"])
            self.assertEqual({row["horizon"] for row in report["comparison"]}, {"1h"})
            self.assertEqual(len(client.get("/api/scoreboard").json()["calibration"]), 3)
            portfolio = client.get("/api/portfolio").json()
            self.assertTrue(portfolio["trades"])
            self.assertEqual(portfolio["arena"][0]["model"], "rules")
            fill = portfolio["trades"][0]
            trace = client.get(f"/api/portfolio/trades/{fill['forecast_id']}/trace").json()
            self.assertEqual(trace["symbol"], fill["symbol"])
            self.assertEqual(len(trace["opinions"]), 3)
            self.assertTrue(trace["details"]["evidence"])
            timeline = client.get(f"/api/timeline/{fill['symbol']}").json()
            cited_news = [row["details"]["evidence"][i] for row in timeline for role in row["opinions"]
                          for i in role["cited_ids"] if row["details"]["evidence"][i]["category"] == "news"]
            self.assertTrue(cited_news)
            self.assertTrue(all(item["ingest_delay_minutes"] == 11 for item in cited_news))
            self.assertTrue(any(item["move_since_publish_pct"] is not None for item in cited_news))
            scripts = client.get("/assets/app.js").text
            for label in ("Published", "Captured", "Move since publish"):
                self.assertIn(label, scripts)
            self.assertEqual(client.get("/api/portfolio/trades/999999/trace").status_code, 404)
            self.assertFalse(client.get("/api/startup", headers=HEADERS).json()["available"])
            self.assertEqual(client.put("/api/startup", json={"enabled": True}, headers=HEADERS).status_code, 409)
            startup.set_enabled.assert_not_called()
        with self.assertRaises(ValueError):
            self.store.protect_dataset(sample=False)

    def test_next_day_risk_card_reads_independent_ledgers_and_degrades_gracefully(self) -> None:
        now = datetime.fromisoformat("2026-12-10T22:00Z")
        replay = self.store.db_path.with_name("research.db")
        self.store.protect_dataset(sample=False)

        def stamp(days, minutes=0):
            return utc_text(now + timedelta(days=days, hours=-1, minutes=minutes))

        def forecast(days, probabilities):
            return self.store.save_forecast(HourlyForecast(
                "ABC", stamp(days, 5), 24, 100, *probabilities, 0, "HOLD_CASH", 0, "Fixture",
                details=ForecastDetails("rules", "1d", stamp(days), stamp(days, 5), stamp(days + 1),
                                        0.8, -1.0, 2.0, interval_coverage=0.8)))

        graded = forecast(-1, (0.7, 0.2, 0.1))
        self.store.settle([(102, "UP", 0.14, graded)], stamp(0, 5))
        forecast(0, (0.34, 0.33, 0.33))
        forecast(1, (0.8, 0.1, 0.1))  # Excluded because publication is in the future.
        filings = {"form": ["NT 10-Q", "8-K"], "filingDate": ["2026-12-10", "2026-12-10"],
                   "accessionNumber": ["0001045810-26-000001", "0001045810-26-000002"],
                   "acceptanceDateTime": ["2026-12-10T21:45:13Z", "2026-12-10T22:00:01Z"]}
        self.store.save_events(parse_sec_filings("ABC", 1045810, filings, now))
        self.store.save_events(parse_sec_filings("ABC", 1045810, filings, now + timedelta(minutes=1)))
        record_event_briefs(self.store, ["ABC"], now, clock=lambda: now)
        app = create_app(self.store, self.settings, schedule=False, broker_clock=lambda: now, broker_poll=False,
                         replay_path=replay)

        def fingerprint(path):
            return sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns

        with TestClient(app, base_url="http://127.0.0.1") as client:
            before = fingerprint(self.store.db_path)
            page = client.get("/")
            self.assertIn('aria-labelledby="next-day-risk-title"', page.text)
            self.assertIn("Next-Day Risk Card", page.text)
            self.assertIn("default-src 'self'", page.headers["content-security-policy"])
            self.assertIn("Weak directional signal", client.get("/assets/trading.js").text)
            response = client.get("/api/risk-card/abc")
            self.assertEqual(response.status_code, 200)
            card = response.json()
            self.assertEqual(card["horizon"], "1d")
            self.assertEqual(card["target_close"]["et"], "2026-12-11T16:00:00-05:00")
            self.assertEqual(card["target_close"]["beijing"], "2026-12-12T05:00:00+08:00")
            self.assertEqual((card["interval_80"]["low_usd"], card["interval_80"]["high_usd"]), (99, 102))
            self.assertEqual((card["live_forward"]["samples"], card["live_forward"]["hits"]), (1, 1))
            self.assertEqual(card["forward_post_close"], {"settled_days": 1, "checkpoint_days": 40, "remaining_days": 39})
            brief = card["event_brief"]
            self.assertEqual((brief["event_type"], brief["uncertainty_level"]), ("filing_delay", "high"))
            self.assertIn("www.sec.gov/Archives/edgar/data", brief["citations"][0]["url"])
            first = client.get("/api/timeline/ABC?horizon=1d").json()[0]
            self.assertAlmostEqual(first["settled_return_pct"], 2.0)
            self.assertTrue(first["inside_range_80"])
            self.assertEqual(card["live_forward"]["status"], "insufficient_sample")
            self.assertEqual(card["direction"]["status"], "weak")
            self.assertIn("close together", card["direction"]["message"])
            self.assertIsNone(card["historical_replay"])
            event, = card["event_watch"]["recent_sec"]
            self.assertEqual(event["form_type"], "NT 10-Q")
            self.assertIn("www.sec.gov/Archives/edgar/data", event["url"])
            self.assertEqual(card["event_watch"]["upcoming_earnings"], None)
            self.assertEqual(client.get("/api/risk-card/OTHER").json()["event_watch"],
                             {"recent_sec": [], "upcoming_earnings": None})
            self.assertFalse(replay.exists())
            self.assertIsNone(client.get("/api/risk-card/ABC?model=other").json()["interval_80"])
            self.assertEqual(client.get("/api/risk-card/ABC?horizon=5d").status_code, 422)

            inventory = freeze_backfill(replay, [], [], None, {"symbols": [], "target_symbols": [],
                                        "as_of_utc": utc_text(now), "intraday_variance_multipliers": [1.5, 1.2]})
            stats = {"samples": 40, "hits": 35, "coverage_80": 0.875,
                     "first_et_date": "2026-09-11", "last_et_date": "2026-11-05"}
            results = {"locked_test": {"experiment_a": {"existing_t4_unscaled": {"by_symbol": {"ABC": stats}}}}}
            save_stage3_experiment(replay, {"experiment_id": "fixture", "replay_run_id": inventory["run_id"],
                                   "contracts_and_folds_sha256": inventory["contracts_and_folds_sha256"],
                                   "contracts": {ADAPTIVE_CONTRACT: results, FIXED_CONTRACT: results}})
            before_replay = fingerprint(replay)
            benchmark = client.get("/api/risk-card/ABC").json()["historical_replay"]
            self.assertEqual((benchmark["contract"], benchmark["hits"], benchmark["samples"]), (ADAPTIVE_CONTRACT, 35, 40))
            self.assertEqual(benchmark["label"], "Historical replay benchmark")
            self.assertEqual(fingerprint(replay), before_replay)
            self.assertEqual(fingerprint(self.store.db_path), before)

    def test_manual_sample_market_chart_orders_and_authentication(self) -> None:
        now = datetime.fromisoformat("2026-12-10T15:45:00+00:00")
        self.store.protect_dataset(sample=True)
        app = create_app(self.store, self.settings, sample=True, schedule=False, broker_clock=lambda: now, broker_poll=False)
        foreign = {**HEADERS, "Origin": "http://example.com"}
        local = {**HEADERS, "Origin": "http://127.0.0.1"}
        with TestClient(app, base_url="http://127.0.0.1") as client:
            self.assertIn("My Trading Desk", client.get("/").text)
            self.assertIn("default-src 'self'", client.get("/assets/trading.js").headers["content-security-policy"])
            self.assertNotRegex(client.get("/assets/trading.js").text, r"[\u4e00-\u9fff]")
            account_url = "/api/sim/account"
            account = client.get(account_url).json()
            payload = {"account_id": account["id"], "symbol": "ABC", "side": "BUY", "kind": "MARKET",
                       "unit": "shares", "size": "1.25", "client_order_id": "example-buy"}
            for url, body in (("/api/sim/orders", payload), ("/api/sim/preview", payload),
                              ("/api/sim/reset", {"account_id": account["id"], "initial_cash": "1500"})):
                self.assertEqual(client.post(url, json=body).status_code, 403)
                self.assertEqual(client.post(url, json=body, headers=foreign).status_code, 403)
            quote = client.post("/api/sim/preview", json=payload, headers=local).json()
            self.assertEqual(quote["source"], "Synthetic sample quote")
            self.assertEqual(quote["trade"]["shares"], 1.25)
            placed = client.post("/api/sim/orders", json=payload, headers=local)
            self.assertEqual(placed.status_code, 201, placed.text)
            self.assertEqual(placed.json()["status"], "FILLED")
            sale = {**payload, "side": "SELL", "size": "0.125", "client_order_id": "example-sell"}
            self.assertEqual(client.post("/api/sim/orders", json=sale, headers=local).status_code, 201)
            limit = {**payload, "kind": "LIMIT", "limit_price": "1", "client_order_id": "example-limit", "tif": "GTC"}
            order = client.post("/api/sim/orders", json=limit, headers=local).json()
            endpoint = f"/api/sim/orders/{order['id']}?account_id={account['id']}"
            self.assertGreater(client.get(account_url).json()["reserved_cash"], 0)
            self.assertEqual(client.delete(endpoint).status_code, 403)
            self.assertEqual(client.delete(endpoint, headers=foreign).status_code, 403)
            self.assertEqual(client.delete(endpoint, headers=local).json()["status"], "CANCELED")
            now += timedelta(hours=1)
            hourly = client.get("/api/chart/ABC?interval=1h&range=1m").json()
            self.assertTrue(hourly["sample"])
            self.assertGreater(len(hourly["candles"]), 100)
            self.assertTrue(all(hourly["candles"][-1][key] is not None for key in ("ma5", "ma20", "vwap")))
            self.assertEqual({row["side"] for row in hourly["markers"]}, {"BUY", "SELL"})
            self.assertTrue(all(row["candle_at_utc"] for row in hourly["markers"]))
            self.assertGreater(hourly["avg_cost"], 0)
            self.assertIsNotNone(hourly["forecast_band"])
            release, = hourly["events"]
            self.assertEqual((release["form_type"], release["marker"], release["source"]), ("8-K", "8K", "Offline Sample"))
            self.assertIn(release["candle_at_utc"], {row["opened_at_utc"] for row in hourly["candles"]})
            self.assertIn('id="sim-events"', client.get("/").text)
            self.assertEqual(client.get("/api/risk-card/ABC").json()["event_watch"]["upcoming_earnings"]["status"],
                             "scheduled")
            daily = client.get("/api/chart/ABC?interval=1d&range=1y").json()
            self.assertGreater(len(daily["candles"]), 240)
            self.assertIsNotNone(daily["candles"][-1]["ma20"])
            self.assertIsNone(daily["candles"][-1]["vwap"])
            self.assertTrue(all(row["candle_at_utc"] for row in daily["markers"]))
            self.assertIn(daily["events"][0]["candle_at_utc"], {row["opened_at_utc"] for row in daily["candles"]})
            self.assertEqual(client.get("/api/chart/ABC?interval=5m").status_code, 422)
            self.assertEqual(client.get("/api/portfolio").json()["arena"][0]["model"], "rules")
            self.assertEqual(client.get(account_url).json()["reserved_cash"], 0)
            opening = {**payload, "kind": "MOO", "unit": "usd", "size": "50", "client_order_id": "next-open"}
            now = datetime.fromisoformat("2026-12-10T22:00:00+00:00")
            closed = client.post("/api/sim/orders", json={**payload, "client_order_id": "after-hours"}, headers=local)
            self.assertEqual(closed.status_code, 422)
            self.assertIn("Beijing", closed.json()["detail"])
            order = client.post("/api/sim/orders", json=opening, headers=local).json()
            self.assertEqual(order["status"], "OPEN")
            now = datetime.fromisoformat("2026-12-11T15:30:00+00:00")
            opened = client.get(account_url).json()
            self.assertEqual(opened["orders"][0]["status"], "FILLED")
            self.assertEqual(opened["fills"][0]["executed_at_utc"], "2026-12-11T14:30:00.000000Z")
            self.assertEqual(opened["reserved_cash"], 0)

    def test_live_chart_daily_cache_and_complete_early_close_aggregation(self) -> None:
        now = datetime.fromisoformat("2026-12-24T19:00:00+00:00")
        opened = datetime.fromisoformat("2026-12-24T14:30:00+00:00")
        closes = [opened + timedelta(hours=hours) for hours in (1, 2, 3, 3.5)]
        hours = [MarketBar("ABC", utc_text(start), utc_text(end), utc_text(end + timedelta(minutes=3)),
                           100 + index, 104 + index, 98 + index, 101 + index, 10 + index)
                 for index, (start, end) in enumerate(zip([opened, *closes[:-1]], closes))]
        self.store.save_bars(hours)
        prior = datetime.fromisoformat("2026-12-23T14:30:00+00:00")
        yahoo = {"timestamp": [prior.timestamp(), opened.timestamp()],
                 "indicators": {"quote": [{"open": [96, 101], "high": [99, 109], "low": [94, 99],
                                           "close": [98, 106], "volume": [100, 120]}]}}
        app = create_app(self.store, self.settings, schedule=False, broker_clock=lambda: now, broker_poll=False)
        with patch("alphapulse.broker_market.BrokerMarket._yahoo", return_value=yahoo) as source, \
                TestClient(app, base_url="http://127.0.0.1") as client:
            path = "/api/chart/ABC?interval=1d&range=6m"
            response = client.get(path)
            self.assertEqual(response.status_code, 200, response.text)
            previous, today = response.json()["candles"]
            self.assertEqual(previous["source"], "daily_cache")
            self.assertEqual(today["source"], "hourly_aggregate")
            self.assertEqual((today["open"], today["high"], today["low"], today["close"], today["volume"]),
                             (100, 107, 98, 104, 46))
            self.assertTrue(today["complete"])
            self.assertEqual(today["closed_at_utc"], utc_text(closes[-1]))
            self.assertEqual(client.get(path).json()["candles"], [previous, today])
            source.assert_called_once_with("ABC", "1d", "1y")

    def test_startup_and_epoch_mutations_require_local_origin_and_valid_payloads(self) -> None:
        enabled = False

        def set_enabled(value):
            nonlocal enabled
            enabled = value

        startup = Mock(available=True)
        startup.status.side_effect = lambda: {"available": True, "enabled": enabled, "conflict": False}
        startup.set_enabled.side_effect = set_enabled
        app = create_app(self.store, self.settings, schedule=False, background=True, startup=startup)
        foreign = {**HEADERS, "Origin": "http://example.com"}
        with TestClient(app, base_url="http://127.0.0.1") as client:
            self.assertTrue(client.get("/health").json()["background"])
            self.assertEqual(client.get("/api/startup").status_code, 403)
            self.assertEqual(client.put("/api/startup", json={"enabled": True}, headers=foreign).status_code, 403)
            self.assertEqual(client.put("/api/startup", json={"enabled": "true"}, headers=HEADERS).status_code, 422)
            startup.set_enabled.assert_not_called()
            self.assertTrue(client.put("/api/startup", json={"enabled": True}, headers=HEADERS).json()["enabled"])
            self.assertFalse(client.put("/api/startup", json={"enabled": False}, headers=HEADERS).json()["enabled"])
            previous = client.get("/api/portfolio").json()
            payload = {"epoch_id": previous["epoch_id"], "initial_cash_usd": 25000.25}
            endpoint = "/api/portfolio/reset"
            self.assertEqual(client.post(endpoint, json=payload).status_code, 403)
            self.assertEqual(client.post(endpoint, json=payload, headers=foreign).status_code, 403)
            for invalid in (0, -5, "25000.25", True):
                self.assertEqual(client.post(endpoint, json={**payload, "initial_cash_usd": invalid},
                                             headers=HEADERS).status_code, 422)
            response = client.post(endpoint, json=payload, headers=HEADERS)
            self.assertEqual(response.status_code, 201)
            current = client.get("/api/portfolio").json()
            self.assertEqual(current["summary"]["cash"], 25000.25)
            self.assertGreater(current["epoch_id"], previous["epoch_id"])
            self.assertEqual(client.post(endpoint, json=payload, headers=HEADERS).status_code, 409)
    def test_watchlist_mutations_are_local_and_persist(self) -> None:
        with TestClient(create_app(self.store, self.settings, schedule=False), base_url="http://127.0.0.1") as client:
            route = "/api/watchlist"
            self.assertEqual(client.post(route, json={"symbol": "NVDA"}).status_code, 403)
            self.assertEqual(client.post(route, json={"symbol": "NVDA"},
                                         headers={**HEADERS, "Origin": "http://example.com"}).status_code, 403)
            self.assertEqual(client.get("/health", headers={"Host": "example.com"}).status_code, 400)
            self.assertEqual(client.post(route, json={"symbol": " bad/ticker "}, headers=HEADERS).status_code, 422)
            self.assertEqual(client.post(route, json={"symbol": " nvda "}, headers=HEADERS).json(), {"symbol": "NVDA"})
            self.assertEqual(client.post(route, json={"symbol": "NVDA"}, headers=HEADERS).status_code, 409)
            self.assertEqual(client.delete(route + "/ABC", headers=HEADERS).status_code, 200)
            self.assertEqual([row["symbol"] for row in client.get("/api/overview").json()["symbols"]], ["NVDA"])
        self.assertIn("NVDA", self.settings.local.read_text(encoding="utf-8"))
        self.assertNotIn("NVDA", self.settings.base.read_text(encoding="utf-8"))

    def test_manual_refresh_is_background_and_only_one_runs(self) -> None:
        started, release = Event(), Event()

        def refresh():
            started.set()
            release.wait(3)
            return CycleResult(forecasts=3, models=["rules"])

        with TestClient(create_app(self.store, self.settings, schedule=False, run_refresh=refresh),
                        base_url="http://127.0.0.1") as client:
            try:
                self.assertEqual(client.post("/api/refresh", headers=HEADERS).status_code, 202)
                self.assertTrue(started.wait(2))
                self.assertEqual(client.get("/api/status").json()["phase"], "running")
                self.assertEqual(client.post("/api/refresh", headers=HEADERS).status_code, 409)
            finally:
                release.set()

    def wait_for_cycle(self, client):
        end = monotonic() + 3
        while monotonic() < end:
            state = client.get("/api/status").json()
            if state["phase"] in {"finished", "failed"}:
                return state
            sleep(0.05)
        self.fail("Refresh did not complete")

    def test_offline_refresh_never_collects_or_enables_cloud_models(self) -> None:
        app = create_app(self.store, self.settings, schedule=False)
        with (
            TestClient(app, base_url="http://127.0.0.1") as client,
            patch("alphapulse.observation.collect_now", side_effect=AssertionError("network forbidden")) as collection,
        ):
            response = client.post("/api/refresh?mode=cached", headers=HEADERS)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()["phase"], "running")
            result = self.wait_for_cycle(client)
            self.assertEqual((result["phase"], result["quality"]), ("finished", "cached"))
            self.assertEqual(result["result"]["models"], ["rules", "climatology", "persistence"])
            collection.assert_not_called()

    def test_bad_config_is_recoverable_and_paper_setting_is_rejected(self) -> None:
        app = create_app(self.store, self.settings, schedule=False)
        config = self.settings.base
        original = config.read_text(encoding="utf-8")
        with TestClient(app, base_url="http://127.0.0.1") as client:
            for invalid in ("{", '{"live_trading_allowed": true}', '{"paper_initial_cash_usd": "cash"}',
                            '{"temperature_scaling": "true"}'):
                config.write_text(invalid, encoding="utf-8")
                self.assertEqual(client.get("/api/overview").status_code, 503)
                self.assertEqual(client.get("/api/scoreboard").status_code, 503)
                self.assertEqual(client.post("/api/watchlist", json={"symbol": "NVDA"}, headers=HEADERS).status_code, 503)
                self.assertEqual(client.get("/health").status_code, 200)
            config.write_text(original, encoding="utf-8")
            self.assertEqual(client.get("/api/overview").status_code, 200)

    def test_empty_live_start_and_outage_status(self) -> None:
        app = create_app(self.store, self.settings, run_refresh=lambda: CycleResult(warnings=["Upstream failed"]))
        with TestClient(app, base_url="http://127.0.0.1") as client:
            state = self.wait_for_cycle(client)
            self.assertEqual((state["phase"], state["quality"]), ("finished", "unavailable"))
            self.assertEqual(client.get("/api/market-clock").json()["next_run"], client.get("/api/overview").json()["next_run"])
            self.assertIsNotNone(client.get("/api/market-clock").json()["next_run"])
