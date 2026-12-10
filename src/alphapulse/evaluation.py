from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from math import log, sqrt
from random import Random
from statistics import fmean, quantiles, stdev

from .market_time import NEW_YORK
from .models import OutcomeBucket, ProbabilityVector


OUTCOMES: tuple[OutcomeBucket, ...] = ("UP", "FLAT", "DOWN")
OUTCOME_INDEX = {outcome: index for index, outcome in enumerate(OUTCOMES)}
TIME_BUCKETS = ("open_hour", "midday", "last_bar", "post_close_overnight")
LOG_LOSS_EPSILON = 1e-6
MIN_GROUP_SAMPLES = 30
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
BARS_PER_YEAR = 1638


@dataclass(frozen=True, slots=True)
class EvaluatedForecast:
    probabilities: ProbabilityVector  # Ledger order: Up, Flat, Down.
    outcome: OutcomeBucket
    realized_return_pct: float | None = None
    interval_80: tuple[float, float] | None = None

    @property
    def brier(self) -> float:
        return brier_score(self.probabilities, self.outcome)

    @property
    def rps(self) -> float:
        return ranked_probability_score(self.probabilities, self.outcome)


def brier_score(probabilities: ProbabilityVector, outcome: OutcomeBucket) -> float:
    target = OUTCOME_INDEX[outcome]
    return sum((probability - (index == target)) ** 2 for index, probability in enumerate(probabilities))


def ranked_probability_score(probabilities: ProbabilityVector, outcome: OutcomeBucket) -> float:
    """Average the squared cumulative errors at the Down and Flat thresholds."""
    _, flat, down = probabilities
    return ((down - (outcome == "DOWN")) ** 2 + (down + flat - (outcome != "UP")) ** 2) / 2


def log_loss(probabilities: ProbabilityVector, outcome: OutcomeBucket) -> float:
    return -log(max(LOG_LOSS_EPSILON, probabilities[OUTCOME_INDEX[outcome]]))


def pinball_loss(prediction: float, observed: float, quantile: float) -> float:
    error = observed - prediction
    return max(quantile * error, (quantile - 1) * error)


def interval_metrics(samples: Sequence[EvaluatedForecast]) -> dict:
    intervals = [(sample.realized_return_pct, *sample.interval_80) for sample in samples
                 if sample.realized_return_pct is not None and sample.interval_80 is not None]
    return {
        "samples": len(intervals),
        "status": sample_status(len(intervals)),
        "coverage": fmean(low <= actual <= high for actual, low, high in intervals) if intervals else None,
        "mean_pinball_low": fmean(pinball_loss(low, actual, 0.1) for actual, low, _ in intervals) if intervals else None,
        "mean_pinball_high": fmean(pinball_loss(high, actual, 0.9) for actual, _, high in intervals) if intervals else None,
    }


def interval_80_metrics(intervals: Sequence[tuple[float, float, float]]) -> dict:
    """Summarize (observed, lower, upper) percentage returns across paired contracts."""
    samples = len(intervals)
    hits = sum(low <= actual <= high for actual, low, high in intervals)
    low = fmean(pinball_loss(lower, actual, 0.1) for actual, lower, _ in intervals) if samples else None
    high = fmean(pinball_loss(upper, actual, 0.9) for actual, _, upper in intervals) if samples else None
    return {"samples": samples, "hits": hits, "coverage_80": hits / samples if samples else None,
            "mean_width_pct": fmean(upper - lower for _, lower, upper in intervals) if samples else None,
            "mean_pinball_low": low, "mean_pinball_high": high,
            "mean_pinball_total": (low + high) / 2 if samples else None}


def sample_status(count: int) -> str:
    return "insufficient_sample" if count < MIN_GROUP_SAMPLES else "ok"


def _bootstrap_means(columns: Sequence[Sequence[float]]):
    rng = Random(BOOTSTRAP_SEED)
    indices = range(len(columns[0]))
    for _ in range(BOOTSTRAP_RESAMPLES):
        draw = rng.choices(indices, k=len(indices))
        yield [fmean(column[index] for index in draw) for column in columns]


def _percentile_ci(estimates: Sequence[float]) -> tuple[float, float] | None:
    if not estimates:
        return None
    percentiles = quantiles(estimates, n=40, method="inclusive")
    return percentiles[0], percentiles[-1]


def bootstrap_mean_ci(values: Sequence[float]) -> tuple[float, float] | None:
    return _percentile_ci([mean for (mean,) in _bootstrap_means([values])]) if values else None


def paired_day_errors(pairs: Iterable[tuple[date | datetime, float, float]]) -> dict[date, float]:
    """Average model-minus-baseline paired losses within each Eastern due trading day."""
    grouped = defaultdict(list)
    for due_day, model_loss, baseline_loss in pairs:
        if isinstance(due_day, datetime):
            if due_day.utcoffset() is None:
                raise ValueError("An aware due timestamp is required.")
            due_day = due_day.astimezone(NEW_YORK).date()
        grouped[due_day].append(model_loss - baseline_loss)
    return {day: fmean(grouped[day]) for day in sorted(grouped)}


def day_block_bootstrap_ci(day_errors: Mapping[date, float], *, block_days: int = 5,
                           resamples: int = 1000, seed: int = 160) -> tuple[float, float] | None:
    """Resample moving blocks of consecutive ordered trading-day means with replacement."""
    days = sorted(day_errors)
    return _percentile_ci([fmean(day_errors[days[index]] for index in draw)
                           for draw in _day_block_draws(len(days), block_days, resamples, seed)])


def _day_block_draws(count: int, block_days: int, resamples: int, seed: int):
    if block_days < 1 or resamples < 1:
        raise ValueError("Block length and resample count must be positive.")
    if count < 2:
        return
    length = min(block_days, count - 1)
    rng = Random(seed)
    for _ in range(resamples):
        sample = []
        while len(sample) < count:
            start = rng.randrange(count - length + 1)
            sample.extend(range(start, start + length))
        yield sample[:count]


def day_block_bootstrap_skill_ci(pairs: Iterable[tuple[date | datetime, float, float]], *, block_days: int = 5,
                                 resamples: int = 1000, seed: int = 160) -> tuple[float, float] | None:
    """Resample paired day means and form skill after aggregating each draw."""
    grouped = defaultdict(list)
    for due_day, model_loss, baseline_loss in pairs:
        if isinstance(due_day, datetime):
            if due_day.utcoffset() is None:
                raise ValueError("An aware due timestamp is required.")
            due_day = due_day.astimezone(NEW_YORK).date()
        grouped[due_day].append((model_loss, baseline_loss))
    losses = [tuple(map(fmean, zip(*grouped[day]))) for day in sorted(grouped)]
    estimates = []
    for draw in _day_block_draws(len(losses), block_days, resamples, seed):
        baseline = fmean(losses[index][1] for index in draw)
        if baseline != 0:
            estimates.append(1 - fmean(losses[index][0] for index in draw) / baseline)
    return _percentile_ci(estimates)


def _relative_skill(model_mean: float, baseline_mean: float) -> float | None:
    return 1 - model_mean / baseline_mean if baseline_mean else None


def skill_scores(pairs: Sequence[tuple[EvaluatedForecast, EvaluatedForecast]], *, include_bss_ci: bool = True) -> dict:
    """Each pair contains the model and baseline on the same settled contract."""
    report = {"samples": len(pairs), "status": sample_status(len(pairs)),
              "bss": None, "bss_ci": None, "rps_skill": None}
    if not pairs:
        return report
    brier, baseline_brier = zip(*((model.brier, baseline.brier) for model, baseline in pairs), strict=True)
    report["bss"] = _relative_skill(fmean(brier), fmean(baseline_brier))
    report["rps_skill"] = _relative_skill(fmean(model.rps for model, _ in pairs), fmean(base.rps for _, base in pairs))
    if include_bss_ci and report["bss"] is not None:
        estimates = [1 - model / base for model, base in _bootstrap_means([brier, baseline_brier]) if base]
        report["bss_ci"] = _percentile_ci(estimates)
    return report


def score_forecasts(samples: Sequence[EvaluatedForecast]) -> dict:
    brier = [sample.brier for sample in samples]
    rps = [sample.rps for sample in samples]
    accuracy = [OUTCOMES[max(range(3), key=sample.probabilities.__getitem__)] == sample.outcome for sample in samples]
    return {
        "settled": len(samples),
        "status": sample_status(len(samples)),
        "mean_brier": fmean(brier) if samples else None,
        "brier_ci": bootstrap_mean_ci(brier),
        "mean_rps": fmean(rps) if samples else None,
        "rps_ci": bootstrap_mean_ci(rps),
        "mean_log_loss": fmean(log_loss(sample.probabilities, sample.outcome) for sample in samples) if samples else None,
        "accuracy": fmean(accuracy) if samples else None,
        "interval": interval_metrics(samples),
    }


def murphy_decomposition(bins: Sequence[dict]) -> dict:
    """Decompose the binary Brier score of the bin-mean forecasts."""
    count = sum(group["samples"] for group in bins)
    if not count:
        return dict.fromkeys(("reliability", "resolution", "uncertainty", "binned_brier"))
    base_rate = fmean((group["observed_rate"] for group in bins), weights=(group["samples"] for group in bins))
    reliability = sum(group["samples"] * (group["mean_probability"] - group["observed_rate"]) ** 2
                      for group in bins) / count
    resolution = sum(group["samples"] * (group["observed_rate"] - base_rate) ** 2 for group in bins) / count
    uncertainty = base_rate * (1 - base_rate)
    return {
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "binned_brier": reliability - resolution + uncertainty,
    }


def probability_diagnostics(samples: Sequence[EvaluatedForecast]) -> dict:
    bins, murphy = [], {}
    for index, outcome in enumerate(OUTCOMES):
        values = [(sample.probabilities[index], sample.outcome == outcome) for sample in samples]
        by_bin = defaultdict(list)
        for probability, observed in values:
            by_bin[min(9, int(probability * 10))].append((probability, observed))
        outcome_bins = [
            {"outcome": outcome, "bin": bin_index, "samples": len(group),
             "mean_probability": fmean(probability for probability, _ in group),
             "observed_rate": fmean(observed for _, observed in group)}
            for bin_index, group in sorted(by_bin.items())
        ]
        bins.extend(outcome_bins)
        decomposition = murphy_decomposition(outcome_bins)
        raw_brier = fmean((probability - observed) ** 2 for probability, observed in values) if values else None
        murphy[outcome] = {
            **decomposition,
            "brier": raw_brier,
            "binning_residual": raw_brier - decomposition["binned_brier"] if values else None,
        }
    return {"bins": bins, "murphy": murphy}


def forecast_time_bucket(reference: datetime, session_open: datetime | None, closes: Sequence[datetime]) -> str:
    if session_open is None or not closes or reference < session_open or reference >= closes[-1]:
        return "post_close_overnight"
    if reference <= closes[0]:
        return "open_hour"
    if reference >= closes[-2]:
        return "last_bar"
    return "midday"


def paper_performance(bar_returns: Sequence[float], trade_returns: Sequence[float], turnover: float) -> dict:
    equity = peak = 1.0
    drawdown = 0.0
    for bar_return in bar_returns:
        equity *= 1 + bar_return
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
    volatility = stdev(bar_returns) if len(bar_returns) >= 2 else 0.0
    return {
        "bars": len(bar_returns),
        "trades": len(trade_returns),
        "sharpe": sqrt(BARS_PER_YEAR) * fmean(bar_returns) / volatility if volatility else None,
        "max_drawdown": drawdown if bar_returns else None,
        "turnover": turnover,
        "hit_rate": fmean(trade_return > 0 for trade_return in trade_returns) if trade_returns else None,
    }
