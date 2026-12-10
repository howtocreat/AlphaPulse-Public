from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta
from math import log, sqrt
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.collectors import CollectionResult
from alphapulse.evaluation import (
    TIME_BUCKETS, EvaluatedForecast, bootstrap_mean_ci, brier_score, day_block_bootstrap_skill_ci,
    forecast_time_bucket, interval_80_metrics, interval_metrics, log_loss,
    paper_performance, probability_diagnostics, ranked_probability_score, sample_status, skill_scores,
)
from alphapulse.market_time import MarketCalendar, UTC, utc_text
from alphapulse.models import ForecastDetails, HourlyForecast, MarketBar
from alphapulse.observation import run_cycle
from alphapulse.paper_ledger import PaperDesk
from alphapulse.reporting import forecast_evaluation, grade_due
from alphapulse.storage import ForecastStore


class ScoreMathTests(unittest.TestCase):
    def test_ordinal_rps_brier_and_clipped_log_loss(self) -> None:
        probabilities = (0.6, 0.3, 0.1)
        self.assertAlmostEqual(ranked_probability_score(probabilities, "DOWN"), (0.81 + 0.36) / 2)
        self.assertAlmostEqual(ranked_probability_score(probabilities, "FLAT"), (0.01 + 0.36) / 2)
        self.assertAlmostEqual(ranked_probability_score(probabilities, "UP"), (0.01 + 0.16) / 2)
        self.assertEqual(ranked_probability_score((0, 0, 1), "UP"), 1)
        self.assertEqual(ranked_probability_score((0, 1, 0), "UP"), 0.5)
        self.assertAlmostEqual(brier_score(probabilities, "UP"), 0.26)
        self.assertAlmostEqual(log_loss(probabilities, "UP"), -log(0.6))
        self.assertEqual(log_loss((0, 1, 0), "DOWN"), -log(1e-6))

    def test_paired_skill_and_bootstrap_mean_intervals(self) -> None:
        pairs = [(EvaluatedForecast((0.6, 0.2, 0.2), "UP"), EvaluatedForecast((0.2, 0.4, 0.4), "UP")),
                 (EvaluatedForecast((0.125, 0.125, 0.75), "DOWN"), EvaluatedForecast((0.25, 0.25, 0.5), "DOWN"))]
        result = skill_scores(pairs)
        self.assertEqual(result["status"], "insufficient_sample")
        self.assertAlmostEqual(result["bss"], 0.75)
        self.assertAlmostEqual(result["rps_skill"], 0.75)
        self.assertAlmostEqual(result["bss_ci"][0], 0.75)
        self.assertAlmostEqual(result["bss_ci"][1], 0.75)
        perfect = EvaluatedForecast((1, 0, 0), "UP")
        undefined = skill_scores([(perfect, perfect)])
        self.assertIsNone(undefined["bss"])
        self.assertIsNone(undefined["rps_skill"])
        self.assertIsNone(undefined["bss_ci"])
        self.assertIsNone(bootstrap_mean_ci([]))
        self.assertEqual(bootstrap_mean_ci([0, 1]), (0, 1))
        self.assertEqual(bootstrap_mean_ci([2]), (2, 2))

    def test_murphy_terms_and_within_bin_residual(self) -> None:
        rows = [EvaluatedForecast((up, (1 - up) / 2, (1 - up) / 2), actual)
                for up, actual in ((0.21, "DOWN"), (0.29, "DOWN"), (0.71, "UP"), (0.79, "UP"))]
        report = probability_diagnostics(rows)
        up = report["murphy"]["UP"]
        self.assertAlmostEqual(up["reliability"], 0.0625)
        self.assertAlmostEqual(up["resolution"], 0.25)
        self.assertAlmostEqual(up["uncertainty"], 0.25)
        self.assertAlmostEqual(up["binned_brier"], 0.0625)
        self.assertAlmostEqual(up["brier"], 0.0641)
        self.assertAlmostEqual(up["binning_residual"], 0.0016)
        self.assertEqual([(b["samples"], b["observed_rate"]) for b in report["bins"] if b["outcome"] == "UP"],
                         [(2, 0.0), (2, 1.0)])
        self.assertEqual(set(report["murphy"]), {"UP", "FLAT", "DOWN"})

    def test_coverage_is_inclusive_and_pinball_scores_both_tails(self) -> None:
        rows = [EvaluatedForecast((0.3, 0.4, 0.3), "FLAT", actual, (-1, 1)) for actual in (-1, 2, -2)]
        rows.append(EvaluatedForecast((0.3, 0.4, 0.3), "FLAT", 0))
        report = interval_metrics(rows)
        self.assertEqual(report["samples"], 3)
        self.assertAlmostEqual(report["coverage"], 1 / 3)
        self.assertAlmostEqual(report["mean_pinball_low"], 0.4)
        self.assertAlmostEqual(report["mean_pinball_high"], 1.4 / 3)
        self.assertEqual(sample_status(29), "insufficient_sample")
        self.assertEqual(sample_status(30), "ok")

    def test_moving_block_skill_preserves_pairs_and_skips_zero_baseline_draws(self) -> None:
        first, second = date(2026, 12, 8), date(2026, 12, 9)
        pairs = [(first, 0.0, 0.0), (second, 1.0, 2.0), (second, 2.0, 4.0)]
        # Each nonzero-baseline draw has exactly the same 2:1 loss ratio.
        self.assertEqual(day_block_bootstrap_skill_ci(pairs), (0.5, 0.5))
        self.assertEqual(day_block_bootstrap_skill_ci(reversed(pairs)), (0.5, 0.5))
        self.assertIsNone(day_block_bootstrap_skill_ci([(first, 1, 0), (second, 2, 0)]))
        self.assertIsNone(day_block_bootstrap_skill_ci(pairs[:1]))
        # With seed 1 and a one-day block, the first draw selects the first day twice.
        self.assertIsNone(day_block_bootstrap_skill_ci(pairs, block_days=1, seed=1, resamples=1))

    def test_research_interval_metrics_add_width_hits_and_mean_pinball(self) -> None:
        report = interval_80_metrics([(-1, -1, 1), (2, -1, 1), (-2, -1, 1)])
        self.assertEqual((report["samples"], report["hits"], report["mean_width_pct"]), (3, 1, 2))
        self.assertAlmostEqual(report["coverage_80"], 1 / 3)
        self.assertAlmostEqual(report["mean_pinball_total"], (0.4 + 1.4 / 3) / 2)
        self.assertIsNone(interval_80_metrics([])["mean_pinball_total"])

    def test_time_buckets_use_early_close_and_final_partial_bar(self) -> None:
        calendar = MarketCalendar()
        for date in ("2026-11-27", "2026-11-30"):
            opened, closed = calendar.bounds(date)
            closes = calendar.session_bar_closes(opened, closed)
            scopes = [forecast_time_bucket(reference, opened, closes) for reference in
                      (closes[0], closes[1], closes[-2], closes[-1])]
            self.assertEqual(tuple(scopes), TIME_BUCKETS)
        self.assertEqual(forecast_time_bucket(opened, None, ()), "post_close_overnight")

    def test_paper_performance_uses_unrounded_bar_and_trade_returns(self) -> None:
        performance = paper_performance([0.10, -0.05], [0.2, -0.1], 0.8)
        self.assertAlmostEqual(performance["sharpe"], sqrt(1638) * 0.025 / (0.15 / sqrt(2)))
        self.assertAlmostEqual(performance["max_drawdown"], 0.05)
        self.assertEqual(performance["turnover"], 0.8)
        self.assertEqual(performance["hit_rate"], 0.5)
        self.assertIsNone(paper_performance([0, 0], [], 0)["sharpe"])


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = ForecastStore(Path(tmp.name) / "test.db")
        self.start = datetime(2026, 11, 30, 15, 30, tzinfo=UTC)
        self.next_bar = self.start + timedelta(hours=1)
        self.issued = self.start + timedelta(minutes=5)
        self.forecast = HourlyForecast(
            "ABC", utc_text(self.issued), 1, 100, 0.7, 0.2, 0.1, 1, "PAPER_LONG", 0.25, "Test",
            details=ForecastDetails("rules", "1h", utc_text(self.start), utc_text(self.issued),
                                    utc_text(self.next_bar), 0.35, 0, 2),
        )
        self.store.save_forecast_tick([self.forecast])

    def bar(self, symbol, hours, open_price, close_price):
        opened = self.start + timedelta(hours=hours)
        closed = opened + timedelta(hours=1)
        return MarketBar(symbol, utc_text(opened), utc_text(closed), utc_text(closed + timedelta(minutes=1)),
                         open_price, max(open_price, close_price), min(open_price, close_price), close_price, 100)

    def paper_report(self, as_of):
        epoch = self.store.open_paper_epoch(utc_text(self.start), 100000, "SPY", ["ABC"])
        return PaperDesk(self.store, MarketCalendar()).view(epoch, as_of, "rules")

    def test_grades_exact_completed_price_only_once(self) -> None:
        adjacent = self.bar("ABC", 1, 102, 110)
        self.store.save_bars([adjacent])
        self.assertEqual(grade_due(self.store, adjacent.captured_at_utc), 0)
        correct = self.bar("ABC", 0, 100, 102)
        self.store.save_bars([correct])
        self.assertEqual(grade_due(self.store, correct.closed_at_utc), 0)
        self.assertEqual(grade_due(self.store, correct.captured_at_utc), 1)
        self.assertEqual(grade_due(self.store, adjacent.captured_at_utc), 0)
        settled = self.store.list_recent()[0]
        self.assertEqual((settled.realized_price, settled.realized_outcome, settled.brier_score), (102, "UP", 0.14))
        report = forecast_evaluation(self.store, model="rules", horizon="1h")["calibration"][0]
        self.assertEqual((report["settled"], report["pending"], report["accuracy"]), (1, 0, 1))
        self.assertEqual(report["bins"][0]["observed_rate"], 1)
        self.assertEqual(report["interval"]["samples"], 0)

    def test_model_comparison_pairs_identical_contracts_and_tracks_unmatched_cloud_forecasts(self) -> None:
        details = replace(self.forecast.details, interval_coverage=0.8, return_high_pct=3)
        for model in ("gemini:test", "climatology", "persistence"):
            probabilities = (1 / 3,) * 3 if model == "climatology" else (0.7, 0.2, 0.1)
            forecast = replace(self.forecast, prob_up=probabilities[0], prob_flat=probabilities[1],
                               prob_down=probabilities[2], details=replace(details, model=model))
            self.store.save_forecast(forecast)
            self.store.save_forecast(replace(forecast, symbol="XYZ", details=replace(
                forecast.details, flat_band_pct=0.8 if model == "climatology" else details.flat_band_pct)))
        self.store.save_forecast(replace(self.forecast, symbol="PENDING", details=replace(details, model="gemini:pending")))
        bars = [self.bar(symbol, 0, 100, 102) for symbol in ("ABC", "XYZ")]
        self.store.save_bars(bars)
        self.assertEqual(grade_due(self.store, bars[-1].captured_at_utc), 7)
        report = forecast_evaluation(self.store, model="gemini:test", horizon="1h")
        cloud, = report["calibration"]
        self.assertEqual([row["model"] for row in report["comparison"]],
                         ["rules", "climatology", "persistence", "gemini:pending", "gemini:test"])
        self.assertEqual(cloud["settled"], 2)
        self.assertEqual(cloud["vs_climatology"]["samples"], 1)
        self.assertAlmostEqual(cloud["vs_climatology"]["bss"], 0.79)
        self.assertAlmostEqual(cloud["vs_climatology"]["rps_skill"], 0.82)
        self.assertEqual(cloud["vs_persistence"]["samples"], 2)
        self.assertEqual(cloud["interval"]["coverage"], 1.0)
        self.assertEqual([row["symbol"] for row in cloud["breakdowns"]["symbol"]], ["ABC", "XYZ"])
        self.assertEqual([row["settled"] for row in cloud["breakdowns"]["time_bucket"]], [2, 0, 0, 0])
        pending = report["comparison"][-2]
        self.assertEqual((pending["pending"], pending["status"]), (1, "insufficient_sample"))

    def test_equity_executes_at_first_full_bar_after_issuance(self) -> None:
        end = self.bar("ABC", 1, 120, 132)
        self.store.save_bars([self.bar("ABC", 0, 100, 120), end,
                              self.bar("SPY", 0, 510, 500), self.bar("SPY", 1, 500, 510)])
        equity = self.paper_report(end.captured_at_utc)
        self.assertEqual(equity["basket"], ["ABC"])
        self.assertEqual(equity["points"][0]["at"], utc_text(self.start))
        fill, = equity["trades"]
        self.assertEqual(fill["at"], utc_text(self.next_bar))
        self.assertAlmostEqual(equity["points"][-1]["basket"], 132000)
        self.assertAlmostEqual(equity["points"][-1]["benchmark"], 100000)
        self.assertAlmostEqual(equity["points"][-1]["paper"], 102487.50, places=2)
        performance = equity["performance"]
        self.assertEqual((performance["bars"], performance["trades"], performance["hit_rate"]), (2, 1, None))
        self.assertAlmostEqual(performance["turnover"], 0.25 * 1.0005)

    def test_old_trim_weights_are_zero_on_read_and_do_not_trade(self) -> None:
        with closing(sqlite3.connect(self.store.db_path)) as connection, connection:
            connection.execute("UPDATE forecasts SET paper_action = 'PAPER_TRIM', target_weight = 0.062")
        self.assertEqual(self.store.list_recent()[0].target_weight, 0)
        end = self.bar("ABC", 1, 120, 132)
        self.store.save_bars([end, self.bar("SPY", 1, 500, 510)])
        equity = self.paper_report(end.captured_at_utc)
        self.assertEqual(equity["points"][-1]["paper"], 100000)
        self.assertEqual(equity["performance"]["trades"], 0)
        self.assertEqual(equity["performance"]["turnover"], 0)

    def test_climatology_filters_by_settlement_time_and_deduplicates_models(self) -> None:
        self.store.save_forecast_tick([replace(self.forecast, details=replace(self.forecast.details, model="persistence"))])
        target = self.bar("ABC", 0, 100, 99)
        self.store.save_bars([target])
        settled_at = utc_text(self.next_bar + timedelta(minutes=10))
        self.assertEqual(grade_due(self.store, settled_at), 2)
        self.assertEqual(self.store.settled_outcomes("ABC", "1h", target.captured_at_utc), [])
        self.assertEqual(self.store.settled_outcomes("ABC", "1d", settled_at), [])
        self.assertEqual(self.store.settled_outcomes("ABC", "1h", settled_at), ["DOWN"])

    def test_scheduler_cycle_grades_removed_symbols(self) -> None:
        due = self.bar("ABC", 0, 100, 99)
        config = self.store.db_path.with_suffix(".json")
        config.write_text('{"watchlist": []}', encoding="utf-8")

        def collection(store, symbols, benchmark, market, news, extra_market_symbols):
            self.assertIn("ABC", extra_market_symbols)
            store.save_bars([due])
            return CollectionResult()

        with patch("alphapulse.observation.collect_now", side_effect=collection):
            result = run_cycle(config, self.store)
        self.assertEqual(result.graded, 1)
        self.assertEqual(self.store.list_recent()[0].realized_outcome, "DOWN")

    def test_missing_benchmark_bar_does_not_stop_asset_execution_or_equity(self) -> None:
        later = self.bar("SPY", 2, 505, 510)
        self.store.save_bars([self.bar("ABC", 1, 100, 110), self.bar("SPY", 0, 499, 500), later])
        result = self.paper_report(later.captured_at_utc)
        self.assertGreater(result["gaps"], 0)
        self.assertEqual(result["trades"][0]["at"], utc_text(self.next_bar))
        self.assertEqual(result["points"][-1]["at"], later.closed_at_utc)
