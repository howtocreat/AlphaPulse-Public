"""Point-in-time post-close replay contracts and trading-day walk-forward splits."""

from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import prod

from .engine import classify_realized_return
from .market_time import NEW_YORK, MarketCalendar, utc_text
from .models import EvidenceItem, MarketBar, OutcomeBucket, ProbabilityVector
from .volatility import (
    DEFAULT_INTRADAY_MULTIPLIERS, HISTORY_BARS, climatology_probabilities, estimate_volatility,
    flat_band_pct, horizon_sigma, persistence_probabilities,
)


AVAILABILITY_LAG = timedelta(minutes=5)
FIXED_CONTRACT = "post_close_1d_fixed_080"
ADAPTIVE_CONTRACT = "post_close_1d_adaptive"
CONTRACTS = (FIXED_CONTRACT, ADAPTIVE_CONTRACT)
BASELINE_REVISION = "post_close_same_horizon_v1"
UNIFORM = (1 / 3, 1 / 3, 1 / 3)
ADAPTIVE_HISTORY_SESSIONS = 24  # Covers the 160-bar live window, with an extra short session.


@dataclass(frozen=True, slots=True)
class ReplayPrice:
    symbol: str
    interval: str
    source: str
    data_origin: str
    opened_at_utc: datetime
    reference_at_utc: datetime
    assumed_available_at_utc: datetime
    backfilled_at_utc: datetime | None
    captured_at_utc: datetime | None
    open: float
    high: float
    low: float
    close: float
    volume: float
    adj_close: float | None = None
    split_factor: float = 1.0
    dividend: float = 0.0
    revision: int = 1

    @property
    def available_at_utc(self) -> datetime:
        if self.data_origin == "historical_backfill" and self.revision == 1:
            return self.assumed_available_at_utc
        receipt = self.captured_at_utc if self.data_origin == "live_capture" else self.backfilled_at_utc
        return max(self.assumed_available_at_utc, receipt)


class PriceHistory:
    def __init__(self, prices: Iterable[ReplayPrice]):
        self.versions = defaultdict(list)
        for price in prices:
            self.versions[price.symbol, price.interval, price.reference_at_utc].append(price)

    def visible(self, symbol, interval, reference, cutoff) -> ReplayPrice | None:
        if reference > cutoff:
            return None
        revisions = self.versions.get((symbol, interval, reference), ())
        return max((row for row in revisions if row.available_at_utc <= cutoff),
                   key=lambda row: (row.available_at_utc, row.data_origin == "live_capture", row.revision),
                   default=None)


def visible_evidence(items: Iterable[EvidenceItem], cutoff: datetime) -> list[EvidenceItem]:
    """Require actual receipt and publication for news, filings and each data vintage."""
    def visible(item):
        try:
            captured = datetime.fromisoformat(item.captured_at_utc)
            published = datetime.fromisoformat(item.published_at_utc)
            return published <= cutoff and captured <= cutoff
        except (ValueError, TypeError):
            return False

    return [item for item in items if visible(item)]


def split_consistent_return(first: ReplayPrice, last: ReplayPrice, splits: Iterable[float]) -> float:
    # Share counts change on the ex-date. Keep the historical tape price on its own share basis.
    return round((last.close * prod(splits) / first.close - 1) * 100, 10)


def same_horizon_persistence(history: PriceHistory, symbol: str, horizon: str, session_closes: list[datetime],
                             cutoff: datetime, band_pct: float) -> ProbabilityVector:
    span = {"1d": 1, "5d": 5}[horizon]
    if len(session_closes) <= span:
        return UNIFORM
    rows = [history.visible(symbol, "1d", close, cutoff) for close in session_closes[-(span + 1):]]
    if any(row is None for row in rows):
        return UNIFORM
    change = split_consistent_return(rows[0], rows[-1], (row.split_factor for row in rows[1:]))
    return persistence_probabilities(classify_realized_return(change, band_pct))


@dataclass(frozen=True, slots=True)
class ReplayContract:
    contract: str
    symbol: str
    reference_at_utc: datetime
    evidence_cutoff_utc: datetime
    due_at_utc: datetime
    label_available_at_utc: datetime
    flat_band_pct: float
    reference_close: float
    target_close: float
    realized_return_pct: float
    outcome: OutcomeBucket
    reference_source: str
    reference_origin: str
    reference_revision: int
    target_source: str
    target_origin: str
    target_revision: int
    uniform: ProbabilityVector = UNIFORM
    persistence: ProbabilityVector = UNIFORM
    climatology: ProbabilityVector = UNIFORM
    baseline_revision: str = BASELINE_REVISION

    @property
    def due_et_date(self) -> str:
        return self.due_at_utc.astimezone(NEW_YORK).date().isoformat()


def post_close_climatology(samples: Iterable[ReplayContract], symbol: str, contract: str, cutoff: datetime,
                           session_closes: Collection[datetime]) -> ProbabilityVector:
    dates = {}
    for row in sorted(samples, key=lambda row: (row.reference_at_utc, row.label_available_at_utc)):
        if (row.symbol != symbol or row.contract != contract or row.due_at_utc > cutoff
                or row.label_available_at_utc > cutoff):
            continue
        if row.reference_at_utc in session_closes:
            dates.setdefault(row.due_et_date, row.outcome)
    return climatology_probabilities([dates[day] for day in sorted(dates)])


def replay_hourly_sigma(history, symbol, calendar, sessions, daily, cutoff, maturity, multipliers):
    """Compute the live horizon sigma from a complete, cutoff-visible hourly grid."""
    if len(sessions) != ADAPTIVE_HISTORY_SESSIONS or any(row is None for row in daily):
        return None
    bars = []
    divisor = 1.0
    for (start, finish), day in zip(reversed(sessions), reversed(daily), strict=True):
        ends = calendar.session_bar_closes(start, finish)
        for opened, closed in reversed(list(zip([start, *ends[:-1]], ends, strict=True))):
            price = history.visible(symbol, "1h", closed, cutoff)
            if price is None or price.opened_at_utc != opened:
                return None
            # Convert to the reference share basis using only splits through the reference date.
            bars.append(MarketBar(symbol, utc_text(opened), utc_text(closed), utc_text(price.available_at_utc),
                                  price.open / divisor, price.high / divisor, price.low / divisor,
                                  price.close / divisor, price.volume))
        divisor *= day.split_factor
    volatility = estimate_volatility(list(reversed(bars[:HISTORY_BARS])), cutoff, calendar)
    return 100 * horizon_sigma(volatility, calendar, sessions[-1][1], maturity, multipliers)


def build_contracts(history: PriceHistory, symbols: Iterable[str], sessions: list[tuple[datetime, datetime]],
                    calendar: MarketCalendar, as_of: datetime,
                    multipliers: tuple[float, float] = DEFAULT_INTRADAY_MULTIPLIERS) -> list[ReplayContract]:
    contracts = []
    closes = [closed for _, closed in sessions]
    session_closes = set(closes)
    for symbol in symbols:
        prior = {key: [] for key in CONTRACTS}
        for index, (reference, due) in enumerate(zip(closes, closes[1:])):
            cutoff, label_cutoff = reference + AVAILABILITY_LAG, due + AVAILABILITY_LAG
            if label_cutoff > as_of:
                break
            initial = history.visible(symbol, "1d", reference, cutoff)
            target = history.visible(symbol, "1d", due, label_cutoff)
            if initial is None or target is None:
                continue
            change = split_consistent_return(initial, target, (target.split_factor,))
            first = max(0, index + 1 - ADAPTIVE_HISTORY_SESSIONS)
            daily = [history.visible(symbol, "1d", close, cutoff) for close in closes[first:index + 1]]
            sigma = replay_hourly_sigma(history, symbol, calendar, sessions[first:index + 1], daily, cutoff, due,
                                        multipliers)
            adaptive = flat_band_pct(sigma, 0.80) if sigma is not None else None
            for name, band in ((FIXED_CONTRACT, 0.80), (ADAPTIVE_CONTRACT, adaptive)):
                if band is None:
                    continue
                row = ReplayContract(
                    name, symbol, reference, cutoff, due, target.available_at_utc, band, initial.close, target.close,
                    change, classify_realized_return(change, band), initial.source, initial.data_origin,
                    initial.revision, target.source, target.data_origin, target.revision,
                    persistence=same_horizon_persistence(history, symbol, "1d", closes[max(0, index - 1):index + 1],
                                                         cutoff, band),
                    climatology=post_close_climatology(prior[name][-100:], symbol, name, cutoff, session_closes),
                )
                prior[name].append(row)
                contracts.append(row)
    return contracts


def purged_walk_forward(samples: Iterable[ReplayContract], *, required_symbols: Iterable[str] = ()) -> dict:
    """Split complete Eastern due-day groups and purge whole groups whose labels are unavailable."""
    groups = defaultdict(list)
    for row in samples:
        groups[row.due_et_date].append(row)
    required = set(required_symbols)
    days = sorted(day for day, rows in groups.items() if required <= {row.symbol for row in rows})
    count = len(days)
    if count >= 226:
        test_days, validation_days = 40, 60
    else:
        test_days = min(40, max(1, count // 5)) if count >= 2 else 0
        train_floor = min(126, max(1, count // 2))
        validation_days = min(60, max(0, count - train_floor - test_days))
    validation_start = count - test_days - validation_days

    def split(start, stop):
        evaluation = days[start:stop]
        cutoff = min(row.evidence_cutoff_utc for day in evaluation for row in groups[day])
        train = [day for day in days[:start] if all(row.due_at_utc <= cutoff and row.label_available_at_utc <= cutoff
                                                   for row in groups[day])]
        return {"split_cutoff_utc": utc_text(cutoff), "train_due_et_dates": train,
                "evaluation_due_et_dates": evaluation,
                "purged_due_et_dates": sorted(set(days[:start]) - set(train))}

    validation = [split(start, min(start + 20, count - test_days))
                  for start in range(validation_start, count - test_days, 20)]
    locked = split(count - test_days, count) if test_days else None
    insufficient = count < 226 or any(len(fold["train_due_et_dates"]) < 126 for fold in validation)
    return {"eligible_days": count, "excluded_incomplete_due_et_dates": sorted(set(groups) - set(days)),
            "coverage_warning": f"{count} complete due days or fewer than 126 available training days after purging; "
                                "target is 126 training + 3 x 20 validation + 40 locked test."
                                if insufficient else None,
            "train_only_due_et_dates": days if not validation and not locked else [],
            "validation": validation, "locked_test": locked}
