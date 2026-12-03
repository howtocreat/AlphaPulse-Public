from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.dashboard import WatchlistConfig, create_app
from alphapulse.observation import CycleResult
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
            self.assertEqual(client.get("/api/portfolio/trades/999999/trace").status_code, 404)
            self.assertFalse(client.get("/api/startup", headers=HEADERS).json()["available"])
            self.assertEqual(client.put("/api/startup", json={"enabled": True}, headers=HEADERS).status_code, 409)
            startup.set_enabled.assert_not_called()
        with self.assertRaises(ValueError):
            self.store.protect_dataset(sample=False)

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
