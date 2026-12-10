from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphapulse.experiments import (
    Row, _predict_intervals, fit_intervals, fit_ordered, fold_rows, point_in_time_features,
)
from alphapulse.market_time import MarketCalendar, utc_text
from alphapulse.events import parse_sec_filings
from alphapulse.replay import AVAILABILITY_LAG, PriceHistory, ReplayPrice
from alphapulse.replay_events import HISTORICAL_SEC
from alphapulse.stage3_models import HARInterval, OrderedLogit, _ordered_objective, empirical_interval, t4_intervals
from alphapulse.stage4 import EventRow, _fit_probabilities, fit_log_har, log_har_features, sec_features
from alphapulse.volatility import return_distribution


class Stage3ModelTests(unittest.TestCase):
    def test_ordered_logit_converges_on_synthetic_ordered_data(self):
        rng = np.random.default_rng(71)
        features = rng.normal(size=(1600, 3))
        latent = features @ np.array([2.0, -1.2, 0.5]) + rng.logistic(size=len(features))
        labels = np.searchsorted((-0.7, 0.9), latent)
        model = OrderedLogit.fit(features, labels, 1.0)
        predicted = model.predict(np.array([[-4.0, 0, 0], [0, 0, 0], [4.0, 0, 0], [1e6, 1, 0]]))
        self.assertTrue(np.all(predicted >= 0))
        np.testing.assert_allclose(predicted.sum(axis=1), 1)
        self.assertGreater(predicted[0, 0], 0.9)
        self.assertGreater(predicted[2, 2], 0.9)
        self.assertGreater(model.report()["alpha2"], model.report()["alpha1"])
        self.assertLessEqual(model.gradient_inf_norm, 1e-8)
        np.testing.assert_allclose(model.standardization.mean, features.mean(axis=0))
        np.testing.assert_allclose(model.standardization.scale, features.std(axis=0))
        trial = np.array([1.0, -0.3, 0.25, 0.17, -0.2])
        _, gradient = _ordered_objective(trial, features, labels, 1.0)
        step = 1e-5 * np.eye(len(trial))
        numerical = [(_ordered_objective(trial + unit, features, labels, 1.0)[0]
                      - _ordered_objective(trial - unit, features, labels, 1.0)[0]) / 2e-5 for unit in step]
        np.testing.assert_allclose(gradient, numerical, atol=1e-9)

    def test_four_interval_algorithms(self):
        existing, matched = t4_intervals(np.array([1.0, 2.5]))
        live = return_distribution(0, 2.5, 0.8)
        np.testing.assert_allclose(existing[1], [live.low_pct, live.high_pct])
        np.testing.assert_allclose(np.diff(matched), np.diff(existing) / np.sqrt(2))
        np.testing.assert_allclose(empirical_interval(np.arange(11)), [1, 9])

        z = np.linspace(-2, 2, 801)
        signs = np.where(np.arange(len(z)) % 2 == 0, -1, 1)
        actual = signs * np.exp(0.9 * z)
        fit = HARInterval.fit(z[:, None], actual)
        bands = fit.predict(z[:, None])
        self.assertAlmostEqual(np.mean((bands[:, 0] <= actual) & (actual <= bands[:, 1])), 0.8, delta=0.01)
        self.assertGreater(np.diff(bands[-1]).item(), 20 * np.diff(bands[0]).item())
        self.assertLess(fit.quantiles[0], 0)
        self.assertGreater(fit.quantiles[1], 0)


class Stage3PointInTimeTests(unittest.TestCase):
    def test_changing_prices_only_in_locked_dates_preserves_training_parameters(self):
        calendar = MarketCalendar()
        calendar_rows = calendar.sessions_between(datetime.fromisoformat("2026-07-01T20:00Z"),
                                                 datetime.fromisoformat("2026-09-15T20:00Z"))
        session_at = {end: calendar_rows[max(0, i - 23):i + 1] for i, (_, end) in enumerate(calendar_rows)}
        prices = []
        for i, (opened, closed) in enumerate(calendar_rows):
            level = (100 + 3 * np.sin(i * 0.71)) / (2 if i >= 26 else 1)
            for symbol in ("NVDA", "SPY", "SMH"):
                prices.append(ReplayPrice(symbol, "1d", "Fixture", "historical_backfill", opened, closed,
                                          closed + AVAILABILITY_LAG, calendar_rows[-1][1], None,
                                          level * 0.99, level * 1.02, level * 0.985, level, 100 + i,
                                          split_factor=2 if i == 26 else 1))
        train_until = 38
        locked_from = calendar_rows[train_until][1]
        changed = [replace(row, close=row.close * 1.2) if row.reference_at_utc >= locked_from else row
                   for row in prices]
        # An earlier reference revision received only during the lock is also invisible to training.
        changed.append(replace(prices[3], close=1000, revision=2, backfilled_at_utc=locked_from))
        days = [close.date().isoformat() for _, close in calendar_rows[1:]]
        fold = {"train_due_et_dates": days[:train_until - 1], "evaluation_due_et_dates": days[train_until - 1:],
                "split_cutoff_utc": utc_text(calendar_rows[train_until - 1][1] + AVAILABILITY_LAG)}

        def read_input(vintages, locked_returns):
            history = PriceHistory(vintages)
            index = {}
            for i, (day, (_, reference), (_, due)) in enumerate(
                    zip(days, calendar_rows, calendar_rows[1:])):
                row = {"reference_at_utc": utc_text(reference),
                       "evidence_cutoff_utc": utc_text(reference + AVAILABILITY_LAG),
                       "due_at_utc": utc_text(due), "label_available_at_utc": utc_text(due + AVAILABILITY_LAG),
                       "flat_band_pct": 0.8}
                equity, har, sigma, fallback = point_in_time_features(
                    history, "NVDA", row, session_at, calendar, (1.5, 1.2))
                if i == 26:
                    self.assertLess(abs(equity[0]), 10)  # 2:1 share split should not create a large daily return.
                    self.assertLess(abs(equity[-4]), 10)  # Same share basis for the overnight open.
                outcomes = ("DOWN", "FLAT", "UP")
                observed = 1.2 * (i % 3 - 1) if day in fold["train_due_et_dates"] else locked_returns
                sample = Row(due.date(), "NVDA", observed, outcomes[i % 3], (), equity, har, sigma, fallback)
                index[day, "NVDA"] = (sample, row)
            return fold_rows(fold, index, ("NVDA",))

        train_a, locked_a = read_input(prices, 3.0)
        train_b, locked_b = read_input(changed, 20.0)
        group = "b3_plus_overnight_intraday"
        self.assertEqual(fit_ordered(train_a, group, 10).report(), fit_ordered(train_b, group, 10).report())
        har_a, pooled_a = fit_intervals(train_a)
        har_b, pooled_b = fit_intervals(train_b)
        self.assertEqual(har_a.report(), har_b.report())
        np.testing.assert_array_equal(pooled_a, pooled_b)
        self.assertNotEqual(locked_a[-1].equity, locked_b[-1].equity)
        prediction = _predict_intervals((har_a, pooled_a), locked_a)
        np.testing.assert_array_equal(prediction["rolling_empirical_quantile"],
                                      np.broadcast_to(pooled_a, (len(locked_a), 2)))
        self.assertTrue(all(row.daily_fallback for row in locked_a))
        bad = {**fold, "split_cutoff_utc": utc_text(calendar_rows[0][1] - timedelta(days=1))}
        with self.assertRaisesRegex(ValueError, "missing a paired contract"):
            fold_rows(bad, {}, ("NVDA",))


class Stage4ExperimentTests(unittest.TestCase):
    def rows(self, features=(0, 0, 0)):
        return [EventRow(date(2026, 12, 3), "NVDA", observed, label, (), (ret, 0, 1, 2, volume, 0.8),
                         (abs(ret), 0.5, 1.4, 0.5, 1, max(-ret, 0)), 1.2, False, features, any(features))
                for ret, observed, label, volume in [(0.5, 0.5, "FLAT", 1), (1.2, 2, "UP", 3),
                                                     (-1.3, -2, "DOWN", 2), (4.3, 2.5, "UP", 4),
                                                     (-3.9, -3.8, "DOWN", 5), (0.1, -0.2, "FLAT", 7)]]

    def test_log_volatility_floor_and_outlier_prediction_scale(self):
        training = self.rows() * 20
        model = fit_log_har(training)
        neutral = replace(training[0], har=(0, 0.5, 1.4, 0.5, 1, 0))
        crash = replace(neutral, har=(99.9, 44.6, 22.3, 99.9, 99.9, 99.9))
        logs = log_har_features([neutral, crash])
        self.assertAlmostEqual(logs[0, 0], np.log(0.05))
        self.assertAlmostEqual(logs[1, -1], np.log(99.9))
        self.assertLess(np.diff(model.predict(logs)[1]).item(), 25)
        self.assertTrue(np.isfinite(model.predict(logs)).all())

    def test_future_edgar_filings_do_not_change_models_or_event_features(self):
        at = datetime.fromisoformat
        stamps = tuple(utc_text(at(value)) for value in ("2026-12-02T21:05Z", "2026-11-30T21:05Z", "2026-11-25T21:05Z"))
        contents = {"form": ["10-Q", "NT 10-Q", "8-K"],
                    "accessionNumber": [f"0001045810-26-{i:06}" for i in range(3)],
                    "filingDate": ["2026-12-03", "2026-12-04", "2026-12-03"],
                    "acceptanceDateTime": ["2026-12-03T20:45:00Z", "2026-12-04T21:45:13Z", "2026-12-03T21:05:01Z"],
                    "items": ["", "", "8.01"]}
        filings = [(event, HISTORICAL_SEC) for event in parse_sec_filings("NVDA", 1045810, contents,
                                                                         at("2026-12-07T00:00Z"))]
        cutoff = utc_text(at("2026-12-03T21:05Z"))
        before, event_day = sec_features(filings, "NVDA", cutoff, stamps)
        self.assertEqual((before, event_day), ((1, 0, 1), True))
        after, event_day = sec_features(filings, "NVDA", utc_text(at("2026-12-04T21:45:13Z")), stamps)
        self.assertEqual((after, event_day), ((1, 1, 3), True))
        rows = self.rows(before) + self.rows()
        model = fit_log_har(rows, with_events=True)
        clean, _ = sec_features(filings[:1], "NVDA", cutoff, stamps)
        evaluation = self.rows(clean)
        np.testing.assert_array_equal(model.predict(log_har_features(evaluation, with_events=True)),
                                      model.predict(log_har_features(self.rows(before), with_events=True)))
        first, _ = _fit_probabilities(rows, evaluation, 1.0, with_events=True)
        second, _ = _fit_probabilities(rows, self.rows(before), 1.0, with_events=True)
        np.testing.assert_array_equal(first, second)
