from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import re
from sys import float_info

from .engine import assert_paper_only, decide_paper_action
from .models import AgentOpinion, AgentRole, HourlyForecast, WatchlistItem
from .storage import ForecastStore
from .volatility import (
    DEFAULT_INTRADAY_MULTIPLIERS, consensus_distribution, flat_band_pct, return_distribution, signal_confidence,
)

SYMBOL_PATTERN = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,11}")


class ConfigError(ValueError):
    pass


def load_watchlist(config_path: Path) -> tuple[list[WatchlistItem], dict]:
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ConfigError("Unable to read the watchlist. Check the file path and JSON format.") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("watchlist", []), list):
        raise ConfigError("The configuration must be a JSON object and watchlist must be an array.")
    try:
        assert_paper_only(payload.get("live_trading_allowed", False) is not False)
    except RuntimeError as error:
        raise ConfigError("AlphaPulse is paper trading only. Set live_trading_allowed to false.") from error
    benchmark = payload.get("benchmark_symbol", "SPY")
    if not isinstance(benchmark, str) or not SYMBOL_PATTERN.fullmatch(benchmark.strip().upper()):
        raise ConfigError("benchmark_symbol must be a valid stock symbol.")
    payload["benchmark_symbol"] = benchmark.strip().upper()
    cash = payload.get("paper_initial_cash_usd", 100000)
    if type(cash) not in (int, float) or not 0 < cash <= float_info.max:
        raise ConfigError("paper_initial_cash_usd must be a positive, finite number.")
    band_mode = payload.setdefault("band_mode", "adaptive")
    if band_mode not in ("adaptive", "fixed"):
        raise ConfigError('band_mode must be "adaptive" or "fixed".')
    if type(payload.setdefault("temperature_scaling", False)) is not bool:
        raise ConfigError("temperature_scaling must be true or false.")
    multipliers = payload.setdefault("intraday_variance_multipliers", list(DEFAULT_INTRADAY_MULTIPLIERS))
    if not isinstance(multipliers, list) or len(multipliers) != 2 or not all(
        type(value) in (int, float) and 0 < value <= float_info.max for value in multipliers
    ):
        raise ConfigError("intraday_variance_multipliers must contain two positive, finite numbers for the first and last bar.")

    items, seen = [], set()
    for entry in payload.get("watchlist", []):
        if not isinstance(entry, dict) or not isinstance(entry.get("symbol"), str):
            raise ConfigError("Each watchlist entry must include a stock symbol.")
        symbol = entry["symbol"].strip().upper()
        descriptors = (entry.get("name", symbol), entry.get("sector", ""), entry.get("notes", ""))
        if not SYMBOL_PATTERN.fullmatch(symbol) or symbol in seen or not all(isinstance(value, str) for value in descriptors):
            raise ConfigError("Watchlist symbols must be valid and unique, and descriptions must be text.")
        seen.add(symbol)
        items.append(WatchlistItem(symbol, *descriptors))
    return items, payload


def run_demo_hourly_tick(store: ForecastStore, watchlist: list[WatchlistItem], *,
                         band_mode: str = "adaptive") -> list[HourlyForecast]:
    """Evaluate the forecast distribution with synthetic volatility and drift signals."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    demo_prices = {"NVDA": 142.50, "AAPL": 236.80, "MSFT": 428.10, "TSLA": 345.20, "META": 612.40}
    generated: list[HourlyForecast] = []
    sigma_pct = 0.8
    band = flat_band_pct(sigma_pct, 0.35, band_mode)
    signals: list[tuple[AgentRole, float, str]] = [
        ("bull_researcher", 0.60, "Synthetic bullish headlines and positive relative strength."),
        ("bear_risk_officer", -0.25, "Synthetic session drawdown and volatility risk."),
        ("quant_technician", 0.20, "Synthetic intraday momentum, VWAP gap, and Wilder RSI."),
    ]
    for idx, item in enumerate(watchlist):
        opinions = []
        for role, z, thesis in signals:
            view = return_distribution(z, sigma_pct, band)
            opinions.append(AgentOpinion(role, *view.probabilities, signal_confidence(1, True, z), thesis,
                                         return_low_pct=view.low_pct, return_high_pct=view.high_pct, drift_signal=z))
        consensus = consensus_distribution(opinions, sigma_pct, band)
        up, flat, down = consensus.probabilities
        action, weight = decide_paper_action(up, down)
        forecast = HourlyForecast(
            symbol=item.symbol,
            forecast_at_utc=now_utc,
            horizon_hours=1,
            reference_price=demo_prices.get(item.symbol, 100.0 + idx * 25.0),
            prob_up=up,
            prob_flat=flat,
            prob_down=down,
            expected_return_pct=consensus.mean_pct,
            paper_action=action,
            target_weight=weight,
            summary_rationale=f"Synthetic hourly volatility is {sigma_pct:.2f}% with a flat band of {band:.2f}%.",
            opinions=opinions,
        )
        store.save_forecast(forecast)
        generated.append(forecast)

    return generated
