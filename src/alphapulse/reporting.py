from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from functools import cache
from sqlite3 import Row

from .engine import assert_paper_only, classify_realized_return, multiclass_brier_score
from .evaluation import (
    TIME_BUCKETS, EvaluatedForecast, forecast_time_bucket, probability_diagnostics,
    score_forecasts, skill_scores,
)
from .forecasting import BASELINE_NAMES, HORIZONS
from .market_time import MarketCalendar
from .storage import ForecastStore


def grade_due(store: ForecastStore, as_of: str) -> int:
    assert_paper_only()
    grades = []
    for row in store.grade_candidates(as_of):
        actual = (row["close"] / row["reference_price"] - 1) * 100
        outcome = classify_realized_return(actual, row["flat_band_pct"])
        brier = multiclass_brier_score(row["prob_up"], row["prob_flat"], row["prob_down"], outcome)
        grades.append((row["close"], outcome, brier, row["id"]))
    return store.settle(grades, as_of)


def _settled_cases(rows: Sequence[Row]) -> dict[tuple, EvaluatedForecast]:
    settled = {}
    for row in rows:
        outcome = row["realized_outcome"]
        if outcome is None:
            continue
        # Matching pairs also need the same target and class definition to support a fair skill score.
        contract = (row["symbol"], row["reference_at_utc"], row["due_at_utc"], row["flat_band_pct"],
                    row["reference_price"], outcome)
        interval = (row["return_low_pct"], row["return_high_pct"]) if row["interval_coverage"] == 0.8 else None
        actual = None
        if row["realized_price"] is not None:
            actual = (row["realized_price"] / row["reference_price"] - 1) * 100
        settled[contract] = EvaluatedForecast((row["prob_up"], row["prob_flat"], row["prob_down"]),
                                              outcome, actual, interval)
    return settled


def _summarize(rows: Sequence[Row], settled: dict[tuple, EvaluatedForecast],
               baselines: dict[str, dict[tuple, EvaluatedForecast]]) -> dict:
    scores = score_forecasts(list(settled.values()))
    scores["pending"] = len(rows) - len(settled)
    for name, baseline in baselines.items():
        pairs = [(sample, baseline[key]) for key, sample in settled.items() if key in baseline]
        scores[f"vs_{name}"] = skill_scores(pairs, include_bss_ci=name == "climatology")
    return scores


def forecast_evaluation(store: ForecastStore, *, model: str | None = None, horizon: str | None = None,
                         calendar: MarketCalendar | None = None) -> dict:
    """Build model comparisons and the requested model's detailed evaluation from one ledger read."""
    calendar = calendar or MarketCalendar()
    groups = defaultdict(list)
    rows = store.score_rows()
    models = list(dict.fromkeys(("rules", *BASELINE_NAMES, *sorted({row["model"] for row in rows}))))
    for row in rows:
        groups[row["model"], row["horizon"]].append(row)

    @cache
    def bucket_at(reference_at: str) -> str:
        reference = datetime.fromisoformat(reference_at)
        bounds = calendar.session(reference)
        return forecast_time_bucket(reference, bounds[0], calendar.session_bar_closes(*bounds)) if bounds else TIME_BUCKETS[-1]

    calibration, comparison = [], []
    for scope in (horizon,) if horizon else HORIZONS:
        baselines = {name: _settled_cases(groups[name, scope]) for name in BASELINE_NAMES}
        for name in models:
            model_rows = groups[name, scope]
            settled = baselines[name] if name in baselines else _settled_cases(model_rows)
            summary = {"model": name, "horizon": scope, **_summarize(model_rows, settled, baselines)}
            comparison.append(summary)
            if model is not None and name != model:
                continue
            symbols = defaultdict(list)
            time_buckets = {bucket: [] for bucket in TIME_BUCKETS}
            for row in model_rows:
                symbols[row["symbol"]].append(row)
                time_buckets[bucket_at(row["reference_at_utc"])].append(row)
            calibration.append({
                **summary,
                **probability_diagnostics(list(settled.values())),
                "breakdowns": {
                    "symbol": [{"symbol": symbol, **_summarize(group, _settled_cases(group), baselines)}
                               for symbol, group in sorted(symbols.items())],
                    "time_bucket": [{"time_bucket": bucket, **_summarize(group, _settled_cases(group), baselines)}
                                    for bucket, group in time_buckets.items()],
                },
            })
    return {"calibration": calibration, "comparison": comparison}
