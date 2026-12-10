from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta
import os
import re
from statistics import fmean
from typing import Protocol
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from .collectors import market_metrics
from .engine import (
    ROLE_HISTORY_LIMIT, assert_paper_only, classify_realized_return, decide_paper_action, fit_temperature,
    inverse_rps_weights, scale_temperature,
)
from .market_time import NEW_YORK, UTC, MarketCalendar, utc_text
from .models import AgentOpinion, AgentRole, EvidenceItem, ForecastDetails, HourlyForecast, MarketBar, PaperAction, WatchlistItem
from .prompts import ROLE_MANDATES, PromptContext, render_prompt
from .storage import ForecastStore
from .volatility import (
    DEFAULT_INTRADAY_MULTIPLIERS, HISTORY_BARS, climatology_probabilities, consensus_distribution, estimate_volatility,
    flat_band_pct, horizon_sigma, intraday_reference, persistence_probabilities, return_distribution, role_signals,
    session_date, signal_confidence,
)


HORIZONS = {"1h": (1, 0.35), "1d": (24, 0.8), "5d": (120, 1.8)}
DEBATE_FIELDS = ("next_hour", "next_day", "next_five_days")
BASELINE_NAMES = ("climatology", "persistence")
POSITIVE = re.compile(r"\b(beats?|surges?|upgrades?|raises? guidance|record revenue|wins?)\b", re.I)
NEGATIVE = re.compile(r"\b(misses?|plunges?|downgrades?|cuts? guidance|recalls?|lawsuits?)\b", re.I)


class View(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    z: float = Field(ge=-1, le=1)
    thesis: str
    citations: list[int]


class DebateReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    next_hour: View
    next_day: View
    next_five_days: View


class Model(Protocol):
    name: str

    def role(self, role: AgentRole, metrics: dict[str, float | None], evidence: list[EvidenceItem],
             prior: dict[str, DebateReply]) -> DebateReply: ...


def rule_debate(role: AgentRole, metrics: dict[str, float | None], evidence: list[EvidenceItem],
                prior: dict[str, DebateReply]) -> DebateReply:
    headlines = [(index, item.headline) for index, item in enumerate(evidence) if item.category == "news"]
    positive = [index for index, title in headlines if POSITIVE.search(title)][:3]
    negative = [index for index, title in headlines if NEGATIVE.search(title)][:3]
    bull, bear, quant = role_signals(metrics, len(positive), len(negative))
    if role == "bull_researcher":
        z, citations = bull, [*positive, *(i for i, item in enumerate(evidence) if item.category == "benchmark")]
        relative = metrics.get("relative_strength_pct")
        thesis = f"Bullish keywords appeared in {len(positive)} headlines."
        thesis += " Benchmark history is unavailable." if relative is None else f" Relative return was {relative:+.2f}%."
    elif role == "bear_risk_officer":
        z, citations = bear, negative
        drawdown = metrics.get("drawdown_pct") or 0.0
        hourly_sigma = metrics.get("intraday_volatility_pct") or 0.0
        thesis = f"Risk keywords appeared in {len(negative)} headlines. Session drawdown was {drawdown:.2f}% and hourly volatility was {hourly_sigma:.2f}%."
    else:
        z, citations = quant, []
        change = metrics.get("change_pct") or 0.0
        gap = metrics.get("vwap_gap_pct")
        rsi = metrics.get("rsi14")
        thesis = f"Intraday momentum was {change:+.2f}%."
        if gap is not None:
            thesis += f" The price was {gap:+.2f}% from VWAP."
        if rsi is not None:
            thesis += f" Wilder RSI was {rsi:.1f}."
    view = View(z=z, thesis=thesis, citations=[0, *citations])
    return DebateReply(next_hour=view, next_day=view.model_copy(), next_five_days=view.model_copy())


class RuleModel:
    name = "rules"
    role = staticmethod(rule_debate)


class BaselineModel:
    def __init__(self, name: str) -> None:
        self.name = name


def offline_models() -> list[Model | BaselineModel]:
    return [RuleModel(), *(BaselineModel(name) for name in BASELINE_NAMES)]


class CloudModel:
    def __init__(self, name: str, generate: Callable[[str], DebateReply]) -> None:
        self.name = name
        self.generate = generate

    def role(self, role: AgentRole, metrics: dict[str, float | None], evidence: list[EvidenceItem],
             prior: dict[str, DebateReply], *, context: PromptContext) -> DebateReply:
        bundle = {
            "metrics": metrics,
            "evidence": [{"id": index, **asdict(item)} for index, item in enumerate(evidence)],
            "preceding_roles": {name: reply.model_dump() for name, reply in prior.items()},
        }
        return self.generate(render_prompt(role, context, bundle))


@contextmanager
def configured_models(cached_only: bool = False):
    with ExitStack() as stack:
        models: list[Model | CloudModel | BaselineModel] = [*offline_models()]
        if not cached_only:
            openai_key, openai_model = os.getenv("OPENAI_API_KEY"), os.getenv("ALPHAPULSE_OPENAI_MODEL")
            if openai_key and openai_model:
                from openai import OpenAI

                client = stack.enter_context(OpenAI(api_key=openai_key, timeout=20, max_retries=0))

                def openai_reply(prompt: str) -> DebateReply:
                    response = client.responses.parse(model=openai_model, input=prompt, text_format=DebateReply, store=False)
                    if response.output_parsed is None:
                        raise ValueError("OpenAI returned no structured forecast")
                    return response.output_parsed

                models.append(CloudModel(f"openai:{openai_model}", openai_reply))

            gemini_key, gemini_model = os.getenv("GEMINI_API_KEY"), os.getenv("ALPHAPULSE_GEMINI_MODEL")
            if gemini_key and gemini_model:
                from google import genai

                gemini = stack.enter_context(genai.Client(api_key=gemini_key, http_options={"timeout": 20000}))

                def gemini_reply(prompt: str) -> DebateReply:
                    response = gemini.models.generate_content(
                        model=gemini_model, contents=prompt,
                        config={"response_mime_type": "application/json", "response_json_schema": DebateReply.model_json_schema()},
                    )
                    return DebateReply.model_validate_json(response.text or "")

                models.append(CloudModel(f"gemini:{gemini_model}", gemini_reply))
        yield models


def _opinion(role: AgentRole, view: View, evidence: list[EvidenceItem], sigma_pct: float, band: float,
             completeness: float, volume_available: bool) -> AgentOpinion:
    if not view.thesis.strip() or len(view.thesis) > 1800 or len(view.thesis.split()) > 60:
        raise ValueError("Invalid structured forecast thesis")
    if not 1 <= len(view.citations) <= 8 or not all(0 <= index < len(evidence) for index in view.citations):
        raise ValueError("Unknown evidence citation")
    indices = list(dict.fromkeys(view.citations))
    distribution = return_distribution(view.z, sigma_pct, band)
    confidence = signal_confidence(completeness, volume_available, view.z)
    return AgentOpinion(role, *distribution.probabilities, confidence, view.thesis,
                        [evidence[index].headline for index in indices], indices,
                        distribution.low_pct, distribution.high_pct, view.z)


def _relative_strength(bars: list[MarketBar], benchmark_bars: list[MarketBar],
                       calendar: MarketCalendar) -> tuple[float | None, list[MarketBar]]:
    if not benchmark_bars:
        return None, []
    current_date = session_date(bars[-1])
    closes = {utc_text(closed) for opened, closed in calendar.sessions_between(
        datetime.fromisoformat(bars[0].opened_at_utc), datetime.fromisoformat(bars[-1].closed_at_utc)
    ) if opened.astimezone(NEW_YORK).date() < current_date}
    prices = {bar.closed_at_utc: bar.close for bar in bars if bar.closed_at_utc in closes}
    aligned = [bar for bar in benchmark_bars if bar.closed_at_utc in prices][-6:]
    if len(aligned) < 2:
        return None, []
    first, last = aligned[0], aligned[-1]
    return 100 * (prices[last.closed_at_utc] / prices[first.closed_at_utc] - last.close / first.close), [first, last]


def forecast_now(store: ForecastStore, watchlist: Sequence[WatchlistItem], calendar: MarketCalendar,
                 models: Sequence[Model | CloudModel | BaselineModel], clock: Callable[[], datetime] = lambda: datetime.now(UTC),
                 *, source: str = "Yahoo Finance", benchmark: str = "SPY", band_mode: str = "adaptive",
                 intraday_multipliers: tuple[float, float] = DEFAULT_INTRADAY_MULTIPLIERS,
                 temperature_scaling: bool = False,
                 paper_allocation: Callable[[float, float], tuple[PaperAction, float]] = decide_paper_action,
                 ) -> tuple[list[HourlyForecast], list[str]]:
    assert_paper_only()
    cutoff = clock()
    reference = calendar.forecast_reference(cutoff)
    if reference is None:
        return [], []
    evidence_at, reference_at = utc_text(cutoff), utc_text(reference)
    maturities = calendar.horizons(reference)
    created, warnings = [], []
    pooling_fits: dict[tuple[str, str], tuple[dict[AgentRole, float], float | None]] = {}
    benchmark_bars = store.bars(benchmark, evidence_at, limit=HISTORY_BARS)
    for item in watchlist:
        bars = store.bars(item.symbol, evidence_at, limit=HISTORY_BARS)
        if not bars or bars[-1].closed_at_utc != reference_at:
            warnings.append(f"{item.symbol}: latest completed market bar unavailable")
            continue
        pending = [model for model in models if not store.has_forecast(item.symbol, model.name, reference_at)]
        if not pending:
            continue
        metrics = market_metrics(bars, calendar)
        volatility = estimate_volatility(bars, cutoff, calendar)
        relative, benchmark_evidence = _relative_strength(bars, benchmark_bars, calendar)
        metrics["relative_strength_pct"] = relative
        inputs = ("change_pct", "vwap_gap_pct", "rsi14", "atr14", "relative_strength_pct", "drawdown_pct")
        completeness = fmean(metrics[key] is not None for key in inputs)
        volume_available = metrics["volume_ratio"] is not None
        sigmas = {horizon: 100 * horizon_sigma(volatility, calendar, reference, maturity, intraday_multipliers)
                  for horizon, maturity in maturities.items()}
        bands = {horizon: flat_band_pct(sigmas[horizon], fixed, band_mode)
                 for horizon, (_, fixed) in HORIZONS.items()}
        needs_rates = any(isinstance(model, CloudModel) or model.name == "climatology" for model in pending)
        outcomes = {horizon: store.settled_outcomes(item.symbol, horizon, evidence_at) for horizon in HORIZONS} if needs_rates else {}
        base_rates = {horizon: climatology_probabilities(history) for horizon, history in outcomes.items()}
        for horizon in HORIZONS:
            metrics[f"{horizon}_sigma_pct"] = sigmas[horizon]
            metrics[f"{horizon}_flat_band_pct"] = bands[horizon]
        summary = " | ".join(f"{key}={value:.3f}" for key, value in metrics.items() if value is not None)
        evidence = [
            EvidenceItem(item.symbol, max(bar.captured_at_utc for bar in bars), source, "price_volume",
                         summary, 0, f"https://finance.yahoo.com/quote/{quote(item.symbol, safe='')}/" if source == "Yahoo Finance" else "",
                         reference_at),
            *store.news(item.symbol, evidence_at, utc_text(cutoff - timedelta(days=3)), limit=16),
        ]
        if benchmark_evidence:
            first, last = benchmark_evidence
            evidence.append(EvidenceItem(
                benchmark, max(first.captured_at_utc, last.captured_at_utc), source, "benchmark",
                f"{benchmark} benchmark closes {first.close:.2f} ({session_date(first)}) to {last.close:.2f} ({session_date(last)})",
                0, f"https://finance.yahoo.com/quote/{quote(benchmark, safe='')}/" if source == "Yahoo Finance" else "",
                last.closed_at_utc,
            ))
        sec = store.official_events(item.symbol, utc_text(cutoff - timedelta(days=7)), evidence_at, limit=6)
        earnings = store.upcoming_earnings(item.symbol, evidence_at)
        events = [*sec, *([earnings] if earnings else [])]
        context = PromptContext(item.symbol, reference, cutoff, maturities, bands, sigmas, base_rates,
                                tuple(enumerate(events, start=len(evidence))))
        evidence.extend(event.evidence() for event in events)
        prior = bars[-2] if len(bars) > 1 else None
        last_reference = prior.close if metrics["gap_pct"] is not None else intraday_reference(bars[-1], prior)
        last_bar_return = (bars[-1].close / last_reference - 1) * 100
        last_class = classify_realized_return(last_bar_return, bands["1h"])
        for model in pending:
            replies: dict[str, DebateReply] = {}
            try:
                if not isinstance(model, BaselineModel):
                    for role in ROLE_MANDATES:
                        if isinstance(model, CloudModel):
                            replies[role] = model.role(role, metrics, evidence, replies, context=context)
                        else:
                            replies[role] = model.role(role, metrics, evidence, replies)
                groups = {
                    horizon: [_opinion(role, getattr(reply, field), evidence, sigmas[horizon], bands[horizon],
                                       completeness, volume_available) for role, reply in replies.items()]
                    for horizon, field in zip(HORIZONS, DEBATE_FIELDS, strict=True)
                }
            except Exception as error:
                if isinstance(model, RuleModel):
                    raise
                warnings.append(f"{item.symbol} {model.name}: {type(error).__name__}; rules remain available")
                continue
            issued = clock()
            if issued < cutoff or issued >= maturities["1h"]:
                warnings.append(f"{item.symbol} {model.name}: result arrived after its forecast window")
                continue
            batch = []
            for horizon, opinions in groups.items():
                weights, temperature = {}, None
                if opinions:
                    scope = (model.name, horizon)
                    if scope not in pooling_fits:
                        history = store.role_history(*scope, evidence_at, ROLE_HISTORY_LIMIT)
                        pooling_fits[scope] = (
                            inverse_rps_weights([op.role for op in opinions], history),
                            fit_temperature(store.temperature_history(*scope, evidence_at)) if temperature_scaling else None,
                        )
                    weights, temperature = pooling_fits[scope]
                distribution = consensus_distribution(opinions, sigmas[horizon], bands[horizon], weights)
                raw_probabilities = distribution.probabilities if opinions else None
                up, flat, down = distribution.probabilities
                rationale = "The judge uses a log-linear pool of the locally computed role probabilities."
                if temperature is not None:
                    up, flat, down = scale_temperature(distribution.probabilities, temperature)
                if model.name == "climatology":
                    up, flat, down = base_rates[horizon]
                    count = len(outcomes[horizon])
                    rationale = f"Climatology uses {count} settled forecasts for this symbol and horizon."
                    if count < 30:
                        rationale += " Probabilities are uniform until 30 outcomes are available."
                elif model.name == "persistence":
                    up, flat, down = persistence_probabilities(last_class)
                    rationale = f"Persistence assigns 50% to the last completed bar's class, {last_class}."
                action, weight = paper_allocation(up, down)
                hours, _ = HORIZONS[horizon]
                batch.append(HourlyForecast(
                    item.symbol, utc_text(issued), hours, bars[-1].close, up, flat, down, distribution.mean_pct,
                    action, weight, rationale,
                    opinions, details=ForecastDetails(model.name, horizon, reference_at, evidence_at,
                                                       utc_text(maturities[horizon]), bands[horizon], distribution.low_pct,
                                                       distribution.high_pct, evidence, interval_coverage=0.8,
                                                       role_weights=weights, raw_probabilities=raw_probabilities,
                                                       temperature=temperature,
                                                       temperature_fitted_at_utc=evidence_at if temperature is not None else None),
                ))
            if store.save_forecast_tick(batch):
                created.extend(batch)
    return created, warnings
