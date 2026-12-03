from __future__ import annotations

from dataclasses import dataclass, field
from math import floor, isfinite

from .engine import assert_paper_only
from .evaluation import paper_performance
from .models import MarketBar


SLIPPAGE = 0.0005
MIN_WEIGHT_CHANGE = 0.02
SHARE_PRECISION = 100_000_000
REFERENCE_MODELS = ("climatology", "persistence")


@dataclass(frozen=True, slots=True)
class PaperEpoch:
    id: int
    started_at_utc: str
    initial_cash_usd: float
    benchmark: str
    basket: list[str]


@dataclass(frozen=True, slots=True)
class PaperSignal:
    forecast_id: int
    symbol: str
    issued_at_utc: str
    due_at_utc: str
    target_weight: float


@dataclass(frozen=True, slots=True)
class PaperFill:
    forecast_id: int
    symbol: str
    at: str
    price_received_at_utc: str
    action: str
    side: str
    shares: float
    price: float
    amount: float
    slippage_cost: float
    realized_pnl: float | None


@dataclass(slots=True)
class Position:
    shares: float
    avg_cost: float


@dataclass(slots=True)
class Mark:
    price: float
    at: str
    received_at: str


@dataclass(slots=True)
class PaperAccount:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    marks: dict[str, Mark] = field(default_factory=dict)
    realized: dict[str, float] = field(default_factory=dict)
    closed_results: list[float] = field(default_factory=list)
    benchmark_shares: float = 0
    basket_shares: dict[str, float] = field(default_factory=dict)
    points: list[dict] = field(default_factory=list)
    through: str | None = None
    turnover: float = 0
    fills: int = 0
    gaps: int = 0
    missed_signals: int = 0

    @classmethod
    def start(cls, epoch: PaperEpoch) -> PaperAccount:
        cash = epoch.initial_cash_usd
        if not isfinite(cash) or cash <= 0:
            raise ValueError("Initial paper cash must be positive and finite.")
        return cls(cash, points=[{"at": epoch.started_at_utc, "paper": cash, "basket": cash, "benchmark": cash}])

    @classmethod
    def restore(cls, payload: dict) -> PaperAccount:
        return cls(**{**payload,
                      "positions": {symbol: Position(**row) for symbol, row in payload["positions"].items()},
                      "marks": {symbol: Mark(**mark) for symbol, mark in payload["marks"].items()}})


def _fractional_shares(quantity: float) -> float:
    return floor(quantity * SHARE_PRECISION) / SHARE_PRECISION if quantity < SHARE_PRECISION else quantity


def _open_equity(account: PaperAccount, opened: str, prices: dict[str, MarketBar]) -> float:
    equity = account.cash
    for symbol, position in account.positions.items():
        mark = account.marks.get(symbol)
        price = position.avg_cost
        if symbol in prices:
            price = prices[symbol].open
        elif mark is not None and mark.received_at <= opened:
            price = mark.price
        equity += position.shares * price
    return equity


def rebalance(account: PaperAccount, opened: str, bars: dict[str, MarketBar],
              signals: dict[str, PaperSignal]) -> list[PaperFill]:
    """Apply only the selected symbols' target deltas against opening prices."""
    assert_paper_only()
    executable = {symbol: bar for symbol, bar in bars.items() if not bar.history_only}
    targets = {symbol: signal for symbol, signal in sorted(signals.items()) if symbol in executable}
    account.missed_signals += sum(symbol not in targets and (signal.target_weight > 0 or symbol in account.positions)
                                  for symbol, signal in signals.items())
    if not targets:
        return []
    equity = _open_equity(account, opened, executable)
    scale = max(1.0, sum(signal.target_weight for signal in signals.values()))
    fills: list[PaperFill] = []
    purchases = []
    for symbol, signal in targets.items():
        bar = executable[symbol]
        position = account.positions.get(symbol)
        weight = signal.target_weight / scale
        shares = position.shares if position else 0.0
        target = equity * weight
        delta = target - shares * bar.open
        if weight > 0 and abs(delta) + 1e-10 < MIN_WEIGHT_CHANGE * equity:
            continue
        if delta > 0:
            purchases.append((symbol, signal, delta / bar.open, bar))
            continue
        if position is None or delta >= 0:
            continue
        quantity = shares if weight == 0 else min(shares, _fractional_shares(-delta / bar.open))
        if not quantity:
            continue
        price = bar.open * (1 - SLIPPAGE)
        remaining = round(shares - quantity, 8)
        realized = quantity * (price - position.avg_cost)
        if remaining:
            position.shares = remaining
        else:
            del account.positions[symbol]
        account.cash += quantity * price
        account.realized[symbol] = account.realized.get(symbol, 0.0) + realized
        account.closed_results.append(realized)
        fills.append(PaperFill(signal.forecast_id, symbol, opened, bar.captured_at_utc,
                               "TRIM" if remaining else "SELL", "SELL", quantity, price,
                               quantity * price, quantity * (bar.open - price), realized))
    planned_cost = sum(quantity * bar.open * (1 + SLIPPAGE) for _, _, quantity, bar in purchases)
    fraction = min(1.0, account.cash / planned_cost) if planned_cost else 0.0
    for symbol, signal, quantity, bar in purchases:
        price = bar.open * (1 + SLIPPAGE)
        quantity = _fractional_shares(min(quantity * fraction, account.cash / price))
        amount = quantity * price
        if quantity <= 0 or amount > account.cash:
            continue
        position = account.positions.get(symbol)
        shares = round(quantity + (position.shares if position else 0), 8)
        avg_cost = (amount + (position.avg_cost * position.shares if position else 0)) / shares
        account.positions[symbol] = Position(shares, avg_cost)
        account.cash -= amount
        fills.append(PaperFill(signal.forecast_id, symbol, opened, bar.captured_at_utc,
                               "ADD" if position else "BUY", "BUY", quantity, price, amount,
                               quantity * (price - bar.open), None))
    account.turnover += sum(fill.amount for fill in fills) / equity
    account.fills += len(fills)
    return fills


def advance_bar(epoch: PaperEpoch, account: PaperAccount, opened: str, closed: str,
                bars: dict[str, MarketBar], signals: dict[str, PaperSignal]) -> list[PaperFill]:
    fills = rebalance(account, opened, bars, signals)
    account.gaps += bool(({epoch.benchmark, *epoch.basket, *account.positions} - bars.keys()))
    cash = epoch.initial_cash_usd
    if not account.benchmark_shares and epoch.benchmark in bars:
        account.benchmark_shares = cash / bars[epoch.benchmark].open
    sleeve = cash / len(epoch.basket) if epoch.basket else 0
    for symbol in epoch.basket:
        if symbol not in account.basket_shares and symbol in bars:
            account.basket_shares[symbol] = sleeve / bars[symbol].open
    for symbol, bar in bars.items():
        account.marks[symbol] = Mark(bar.close, closed, bar.captured_at_utc)
    benchmark = account.benchmark_shares * account.marks[epoch.benchmark].price if account.benchmark_shares else cash
    basket = cash - sleeve * len(account.basket_shares) + sum(
        shares * account.marks[symbol].price for symbol, shares in account.basket_shares.items())
    equity = account.cash + sum(position.shares * account.marks[symbol].price
                                for symbol, position in account.positions.items())
    account.points.append({"at": closed, "paper": equity, "basket": basket, "benchmark": benchmark})
    account.through = closed
    return fills


def account_summary(epoch: PaperEpoch, account: PaperAccount) -> dict:
    last = account.points[-1]
    equity = last["paper"]
    return_pct = equity / epoch.initial_cash_usd - 1
    performance = paper_performance(
        [end["paper"] / start["paper"] - 1 for start, end in zip(account.points, account.points[1:])],
        account.closed_results, account.turnover,
    )
    performance["closed_trades"] = performance["trades"]
    performance["trades"] = account.fills
    return {
        "equity": equity, "cash": account.cash, "invested": equity - account.cash,
        "pnl": equity - epoch.initial_cash_usd, "return_pct": return_pct,
        "alpha": return_pct - (last["benchmark"] / epoch.initial_cash_usd - 1),
        "as_of": account.through, "performance": performance,
    }


def holdings_and_attribution(account: PaperAccount, equity: float) -> tuple[list[dict], list[dict]]:
    holdings = []
    for symbol, position in sorted(account.positions.items()):
        latest = account.marks[symbol]
        value = position.shares * latest.price
        holdings.append({"symbol": symbol, "shares": position.shares, "avg_cost": position.avg_cost,
                         "price": latest.price, "price_at": latest.at, "market_value": value, "weight": value / equity,
                         "unrealized_pnl": position.shares * (latest.price - position.avg_cost)})
    unrealized = {row["symbol"]: row["unrealized_pnl"] for row in holdings}
    attribution = []
    for symbol in sorted(account.realized.keys() | unrealized.keys()):
        realized_pnl, open_pnl = account.realized.get(symbol, 0.0), unrealized.get(symbol, 0.0)
        attribution.append({"symbol": symbol, "realized_pnl": realized_pnl, "unrealized_pnl": open_pnl,
                            "total_pnl": realized_pnl + open_pnl})
    return holdings, sorted(attribution, key=lambda row: (-row["total_pnl"], row["symbol"]))
