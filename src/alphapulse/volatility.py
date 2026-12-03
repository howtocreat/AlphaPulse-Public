from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from math import hypot, log, sqrt, tanh
from statistics import fmean

from .engine import synthesize_consensus
from .market_time import NEW_YORK, MarketCalendar
from .models import AgentOpinion, AgentRole, MarketBar, OutcomeBucket, ProbabilityVector

EWMA_LAMBDA = 0.94
DEFAULT_INTRADAY_MULTIPLIERS = (1.5, 1.2)
HISTORY_BARS = 160  # Up to 21 full sessions for 20 close-to-open gaps.
T4_90TH_PERCENTILE = 1.5332062740589432


@dataclass(frozen=True, slots=True)
class Volatility:
    sigma_bar: float
    sigma_overnight: float


@dataclass(frozen=True, slots=True)
class Distribution:
    probabilities: ProbabilityVector
    mean_pct: float
    low_pct: float
    high_pct: float


def session_date(bar: MarketBar) -> date:
    return datetime.fromisoformat(bar.opened_at_utc).astimezone(NEW_YORK).date()


def intraday_reference(bar: MarketBar, prior: MarketBar | None) -> float:
    if prior is not None and datetime.fromisoformat(prior.closed_at_utc) == datetime.fromisoformat(bar.opened_at_utc):
        if session_date(bar) == session_date(prior):
            return prior.close
    return bar.open


def wilder_rsi(closes: Sequence[float], period: int = 14) -> float | None:
    changes = [new - old for old, new in zip(closes, closes[1:])]
    if len(changes) < period:
        return None
    gain = fmean(max(0, change) for change in changes[:period])
    loss = fmean(max(0, -change) for change in changes[:period])
    for change in changes[period:]:
        gain = ((period - 1) * gain + max(0, change)) / period
        loss = ((period - 1) * loss + max(0, -change)) / period
    return 100 * gain / (gain + loss) if gain + loss else 50.0


def hourly_intraday_returns(bars: Sequence[MarketBar]) -> list[float]:
    returns = []
    prior = None
    for bar in bars:
        hours = (datetime.fromisoformat(bar.closed_at_utc) - datetime.fromisoformat(bar.opened_at_utc)).total_seconds() / 3600
        returns.append(log(bar.close / intraday_reference(bar, prior)) / sqrt(hours))
        prior = bar
    return returns


def _ewma_variance(returns: Sequence[float]) -> float:
    if not returns:
        return 0.0
    variance = returns[0] ** 2
    for value in returns[1:]:
        variance = EWMA_LAMBDA * variance + (1 - EWMA_LAMBDA) * value ** 2
    return variance


def intraday_sigma(bars: Sequence[MarketBar]) -> float:
    recent = bars[-101:]  # One extra close as the reference for the first return.
    returns = hourly_intraday_returns(recent)[-100:]
    variance = _ewma_variance(returns) if len(returns) >= 2 else 0.0
    if variance or not returns:
        return sqrt(variance)
    # Garman-Klass OHLC variance, scaled by bar duration to a one-hour basis.
    hourly_variances = []
    for bar in recent[-100:]:
        hours = (datetime.fromisoformat(bar.closed_at_utc) - datetime.fromisoformat(bar.opened_at_utc)).total_seconds() / 3600
        estimate = 0.5 * log(bar.high / bar.low) ** 2 - (2 * log(2) - 1) * log(bar.close / bar.open) ** 2
        hourly_variances.append(max(0, estimate) / hours)
    return sqrt(fmean(hourly_variances))


def estimate_volatility(bars: Sequence[MarketBar], cutoff: datetime, calendar: MarketCalendar) -> Volatility:
    visible = sorted((bar for bar in bars if datetime.fromisoformat(bar.closed_at_utc) <= cutoff
                      and datetime.fromisoformat(bar.captured_at_utc) <= cutoff),
                     key=lambda bar: datetime.fromisoformat(bar.closed_at_utc))
    if not visible:
        return Volatility(0.0, 0.0)
    by_open = {datetime.fromisoformat(bar.opened_at_utc): bar.open for bar in visible}
    by_close = {datetime.fromisoformat(bar.closed_at_utc): bar.close for bar in visible}
    sessions = calendar.sessions_between(datetime.fromisoformat(visible[0].opened_at_utc), cutoff)[-21:]
    gaps = [log(by_open[next_open] / by_close[close])
            for (_, close), (next_open, _) in zip(sessions, sessions[1:])
            if close in by_close and next_open in by_open]
    return Volatility(intraday_sigma(visible), sqrt(_ewma_variance(gaps)))


def horizon_sigma(volatility: Volatility, calendar: MarketCalendar, reference: datetime, maturity: datetime,
                  multipliers: tuple[float, float] = DEFAULT_INTRADAY_MULTIPLIERS) -> float:
    """Sum regular-bar hour fractions weighted by their variance multipliers and session-opening gaps."""
    if maturity <= reference:
        return 0.0
    first, last = multipliers
    intraday_hours = overnight = 0.0
    for opened, closed in calendar.sessions_between(reference, maturity):
        overnight += reference < opened <= maturity
        ends = calendar.session_bar_closes(opened, closed)
        for start, end in zip([opened, *ends[:-1]], ends, strict=True):
            overlap = (min(end, maturity) - max(start, reference)).total_seconds() / 3600
            multiplier = first if start == opened else last if end == closed else 1.0
            intraday_hours += max(0.0, overlap) * multiplier
    return sqrt(intraday_hours * volatility.sigma_bar ** 2 + overnight * volatility.sigma_overnight ** 2)


def flat_band_pct(sigma_h_pct: float, fixed_pct: float, mode: str = "adaptive") -> float:
    if mode == "fixed":
        return fixed_pct
    if mode == "adaptive":
        return min(5.0, max(0.10, 0.43 * sigma_h_pct))
    raise ValueError('band_mode must be "fixed" or "adaptive".')


def student_t4_cdf(value: float) -> float:
    # With s = |x| / sqrt(x² + 4), the df=4 upper tail is (1-s)²(2+s)/4.
    magnitude = abs(value)
    s = magnitude / hypot(magnitude, 2) if magnitude != float("inf") else 1.0
    tail = (1 - s) ** 2 * (2 + s) / 4
    return tail if value < 0 else 1 - tail


def return_distribution(z: float, sigma_h_pct: float, band_pct: float) -> Distribution:
    mean = 0.25 * z * sigma_h_pct
    if sigma_h_pct == 0:
        return Distribution((0.0, 1.0, 0.0), mean, mean, mean)
    up = student_t4_cdf((mean - band_pct) / sigma_h_pct)
    down = student_t4_cdf((-band_pct - mean) / sigma_h_pct)
    width = T4_90TH_PERCENTILE * sigma_h_pct
    return Distribution((up, 1 - (up + down), down), mean, mean - width, mean + width)


def consensus_distribution(opinions: Sequence[AgentOpinion], sigma_h_pct: float, band_pct: float,
                           weights: Mapping[AgentRole, float] | None = None) -> Distribution:
    if not opinions:
        return return_distribution(0.0, sigma_h_pct, band_pct)
    drift = fmean((op.drift_signal or 0.0 for op in opinions),
                  weights=(weights[op.role] for op in opinions) if weights is not None else None)
    interval = return_distribution(drift, sigma_h_pct, band_pct)
    return replace(interval, probabilities=synthesize_consensus(opinions, weights))


def signal_confidence(completeness: float, volume_available: bool, z: float) -> float:
    return 0.2 + 0.7 * (0.65 * completeness + 0.15 * volume_available + 0.20 * abs(z))


def role_signals(metrics: dict[str, float | None], positive_hits: int, negative_hits: int) -> tuple[float, float, float]:
    relative = max(0.0, metrics.get("relative_strength_pct") or 0.0)
    hourly_vol = metrics.get("intraday_volatility_pct") or 0.0
    drawdown = max(0.0, -(metrics.get("drawdown_pct") or 0.0))
    change = metrics.get("change_pct") or 0.0
    vwap_gap = metrics.get("vwap_gap_pct") or 0.0
    rsi = metrics.get("rsi14")
    reversion = (50 - rsi) / 50 if rsi is not None else 0.0
    bull = tanh(0.30 * positive_hits + 0.275 * relative)
    bear = -tanh(0.30 * negative_hits + 0.45 * drawdown / max(0.35, hourly_vol) + 0.25 * hourly_vol)
    quant = tanh(0.55 * change + 0.30 * vwap_gap + 0.50 * reversion)
    return bull, bear, quant


def climatology_probabilities(outcomes: Sequence[OutcomeBucket]) -> tuple[float, float, float]:
    recent = outcomes[-100:]
    if len(recent) < 30:
        return (1 / 3, 1 / 3, 1 / 3)
    counts = Counter(recent)
    return (counts["UP"] / len(recent), counts["FLAT"] / len(recent), counts["DOWN"] / len(recent))


def persistence_probabilities(outcome: OutcomeBucket) -> tuple[float, float, float]:
    return (0.5 if outcome == "UP" else 0.25, 0.5 if outcome == "FLAT" else 0.25,
            0.5 if outcome == "DOWN" else 0.25)
