from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

AgentRole = Literal["bull_researcher", "bear_risk_officer", "quant_technician"]
PaperAction = Literal["HOLD_CASH", "PAPER_LONG", "PAPER_TRIM", "PAPER_EXIT"]
OutcomeBucket = Literal["UP", "FLAT", "DOWN"]
ProbabilityVector = tuple[float, float, float]


@dataclass(slots=True)
class WatchlistItem:
    symbol: str
    name: str
    sector: str
    notes: str = ""


@dataclass(slots=True)
class EvidenceItem:
    symbol: str
    captured_at_utc: str
    source: str
    category: str  # price_volume | news | sec_filing | scheduled_earnings | macro | sentiment
    headline: str
    sentiment_hint: float  # [-1.0, 1.0]
    url: str = ""
    published_at_utc: str = ""
    form_type: str = ""
    published_precision: str = "second"


@dataclass(frozen=True, slots=True)
class MarketBar:
    symbol: str
    opened_at_utc: str
    closed_at_utc: str
    captured_at_utc: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    history_only: bool = False


@dataclass(slots=True)
class AgentOpinion:
    role: AgentRole
    prob_up: float
    prob_flat: float
    prob_down: float
    confidence: float  # [0.0, 1.0]
    thesis: str
    cited_headlines: list[str] = field(default_factory=list)
    cited_ids: list[int] = field(default_factory=list)
    return_low_pct: float | None = None
    return_high_pct: float | None = None
    drift_signal: float | None = None


@dataclass(slots=True)
class ForecastDetails:
    model: str
    horizon: str
    reference_at_utc: str
    evidence_at_utc: str
    due_at_utc: str
    flat_band_pct: float
    return_low_pct: float
    return_high_pct: float
    evidence: list[EvidenceItem] = field(default_factory=list)
    interval_coverage: float | None = None
    role_weights: dict[AgentRole, float] = field(default_factory=dict)
    raw_probabilities: ProbabilityVector | None = None
    temperature: float | None = None
    temperature_fitted_at_utc: str | None = None


@dataclass(slots=True)
class HourlyForecast:
    symbol: str
    forecast_at_utc: str
    horizon_hours: int
    reference_price: float
    prob_up: float
    prob_flat: float
    prob_down: float
    expected_return_pct: float
    paper_action: PaperAction
    target_weight: float  # [0.0, 1.0] virtual portfolio allocation
    summary_rationale: str
    opinions: list[AgentOpinion] = field(default_factory=list)
    realized_price: float | None = None
    realized_outcome: OutcomeBucket | None = None
    brier_score: float | None = None
    details: ForecastDetails | None = None

    def __post_init__(self) -> None:
        if self.paper_action == "PAPER_TRIM":
            self.target_weight = 0.0
