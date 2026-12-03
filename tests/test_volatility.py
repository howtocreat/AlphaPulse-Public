from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from math import exp, log, sqrt
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.collectors import market_metrics
from alphapulse.market_time import UTC, MarketCalendar, utc_text
from alphapulse.models import MarketBar
from alphapulse.volatility import (
    Volatility, climatology_probabilities, estimate_volatility, flat_band_pct, horizon_sigma,
    hourly_intraday_returns, intraday_sigma, persistence_probabilities, return_distribution, role_signals,
    signal_confidence, student_t4_cdf, wilder_rsi,
)


def bar(opened, closed, open_price, close_price):
    return MarketBar("ABC", utc_text(opened), utc_text(closed), utc_text(closed + timedelta(minutes=1)),
                     open_price, max(open_price, close_price) + 1, min(open_price, close_price) - 1, close_price, 100)


class VolatilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.calendar = MarketCalendar()

    def test_post_close_horizon_contains_one_overnight_and_next_opening_hour(self) -> None:
        _, friday_close = self.calendar.bounds("2026-11-27")
        monday_open, _ = self.calendar.bounds("2026-11-30")
        maturity = self.calendar.horizons(friday_close)["1h"]
        self.assertEqual(maturity, monday_open + timedelta(hours=1))
        actual = horizon_sigma(Volatility(0.01, 0.02), self.calendar, friday_close, maturity)
        self.assertAlmostEqual(actual, sqrt(1.5 * 0.01 ** 2 + 0.02 ** 2))

    def test_half_hour_uses_half_variance_and_last_bar_multiplier(self) -> None:
        for date in ("2026-11-27", "2026-11-30"):
            with self.subTest(date=date):
                _, closed = self.calendar.bounds(date)
                reference = closed - timedelta(minutes=30)
                self.assertEqual(self.calendar.horizons(reference)["1h"], closed)
                self.assertAlmostEqual(horizon_sigma(Volatility(0.01, 0.02), self.calendar, reference, closed),
                                       0.01 * sqrt(0.5 * 1.2))
                self.assertAlmostEqual(horizon_sigma(Volatility(0.01, 0.02), self.calendar, reference, closed, (1, 2)),
                                       0.01)

    def test_intraday_ewma_normalizes_half_hour_and_separates_gap(self) -> None:
        _, friday_close = self.calendar.bounds("2026-11-27")
        monday_open, _ = self.calendar.bounds("2026-11-30")
        friday = bar(friday_close - timedelta(minutes=30), friday_close, 100, 100 * exp(0.01))
        monday = bar(monday_open, monday_open + timedelta(hours=1), friday.close * exp(0.2), friday.close * exp(0.23))
        first, second = hourly_intraday_returns([friday, monday])
        self.assertAlmostEqual(first, 0.01 * sqrt(2))
        self.assertAlmostEqual(second, 0.03)
        result = estimate_volatility([friday, monday], monday_open + timedelta(hours=2), self.calendar)
        self.assertAlmostEqual(result.sigma_bar, sqrt(0.94 * first ** 2 + 0.06 * second ** 2))
        self.assertAlmostEqual(result.sigma_overnight, 0.2)
        fallback = sqrt(2 * (0.5 * log(friday.high / friday.low) ** 2 - (2 * log(2) - 1) * 0.01 ** 2))
        self.assertAlmostEqual(intraday_sigma([friday]), fallback)

    def test_volatility_excludes_bars_closed_or_captured_after_cutoff(self) -> None:
        opened, _ = self.calendar.bounds("2026-11-30")
        cutoff = opened + timedelta(hours=2, minutes=5)
        known = bar(opened, opened + timedelta(hours=1), 100, 101)
        late = bar(opened + timedelta(hours=1), opened + timedelta(hours=2), 100, 200)
        late = replace(late, captured_at_utc=utc_text(cutoff + timedelta(seconds=1)))
        future = bar(opened + timedelta(hours=2), opened + timedelta(hours=3), 100, 300)
        self.assertEqual(estimate_volatility([future, late, known], cutoff, self.calendar),
                         estimate_volatility([known], cutoff, self.calendar))

    def test_band_clamps_and_fixed_mode(self) -> None:
        self.assertEqual(flat_band_pct(0.01, 0.35), 0.10)
        self.assertEqual(flat_band_pct(2, 0.35), 0.86)
        self.assertEqual(flat_band_pct(50, 0.35), 5.0)
        self.assertEqual(flat_band_pct(50, 0.35, "fixed"), 0.35)

    def test_probabilities_symmetry_and_analytical_quantiles(self) -> None:
        neutral = return_distribution(0, 1, 0.43)
        self.assertEqual(neutral.probabilities[0], neutral.probabilities[2])
        self.assertAlmostEqual(student_t4_cdf(neutral.low_pct), 0.1)
        self.assertAlmostEqual(student_t4_cdf(neutral.high_pct), 0.9)
        positive = return_distribution(1, 2, 0.86)
        negative = return_distribution(-1, 2, 0.86)
        self.assertEqual(positive.mean_pct, 0.5)
        self.assertEqual(positive.probabilities, negative.probabilities[::-1])
        for distribution in (neutral, positive, negative, return_distribution(0.5, 0, 0.1)):
            self.assertAlmostEqual(sum(distribution.probabilities), 1)
            self.assertTrue(all(0 <= probability <= 1 for probability in distribution.probabilities))
        self.assertAlmostEqual(signal_confidence(0, False, 0), 0.2)
        self.assertAlmostEqual(signal_confidence(1, True, 1), 0.9)

    def test_vwap_uses_new_york_date_even_across_utc_midnight(self) -> None:
        midnight = datetime(2026, 12, 1, tzinfo=UTC)
        bars = [bar(midnight - timedelta(hours=1), midnight, 100, 100),
                bar(midnight, midnight + timedelta(hours=1), 120, 120)]
        self.assertAlmostEqual(market_metrics(bars)["vwap_gap_pct"], (120 / 110 - 1) * 100)

    def test_atr_excludes_overnight_move_and_gap_only_appears_at_open(self) -> None:
        bars = []
        for date, price in (("2026-11-30", 100), ("2026-12-01", 100), ("2026-12-02", 200)):
            opened, closed = self.calendar.bounds(date)
            for end in self.calendar.session_bar_closes(opened, closed):
                bars.append(bar(opened, end, price, price))
                opened = end
        first = market_metrics(bars[:15], self.calendar)
        self.assertEqual(first["atr14"], 2)
        self.assertEqual(first["gap_pct"], 100)
        self.assertEqual(first["change_pct"], 0)
        self.assertIsNone(market_metrics(bars[:16], self.calendar)["gap_pct"])

    def test_wilder_rsi_updates_the_seed_instead_of_rolling_simple_average(self) -> None:
        closes = list(range(100, 115)) + [112]
        self.assertIsNone(wilder_rsi(closes[:14]))
        self.assertEqual(wilder_rsi(closes[:-1]), 100)
        self.assertAlmostEqual(wilder_rsi(closes), 100 * 13 / 15)

    def test_roles_have_distinct_inputs_and_baselines_use_empirical_counts(self) -> None:
        bull, bear, quant = role_signals({}, 0, 0)
        self.assertEqual(role_signals({"change_pct": 5}, 0, 0)[:2], (bull, bear))
        self.assertEqual(role_signals({"intraday_volatility_pct": 4}, 0, 2)[::2], (bull, quant))
        self.assertEqual(role_signals({"relative_strength_pct": 5}, 2, 0)[1:], (bear, quant))
        self.assertEqual(climatology_probabilities(["UP"] * 29), (1 / 3,) * 3)
        self.assertEqual(climatology_probabilities(["UP"] * 10 + ["DOWN"] * 20), (1 / 3, 0, 2 / 3))
        self.assertEqual(climatology_probabilities(["FLAT"] + ["UP"] * 100), (1, 0, 0))
        self.assertEqual(persistence_probabilities("DOWN"), (0.25, 0.25, 0.5))
