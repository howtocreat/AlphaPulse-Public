from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from .engine import assert_paper_only
from .market_time import MarketCalendar, utc_text
from .models import MarketBar, WatchlistItem
from .portfolio import (
    SLIPPAGE, PaperAccount, PaperEpoch, PaperFill, PaperSignal, account_summary, advance_bar, holdings_and_attribution,
)
from .storage import ForecastStore


class PaperDesk:
    def __init__(self, store: ForecastStore, calendar: MarketCalendar, *, sample: bool = False) -> None:
        assert_paper_only()
        self.store, self.calendar, self.sample = store, calendar, sample

    def open(self, as_of: str, watchlist: list[WatchlistItem], settings: dict) -> PaperEpoch:
        benchmark = settings["benchmark_symbol"]
        sample_open = self.store.first_price_open(benchmark) if self.sample else None
        return self.store.open_paper_epoch(sample_open or as_of, settings.get("paper_initial_cash_usd", 100000),
                                          benchmark, [item.symbol for item in watchlist])

    def reset(self, as_of: str, watchlist: list[WatchlistItem], settings: dict, current: PaperEpoch,
              initial_cash: float, replacing: int) -> PaperEpoch:
        if current.id == replacing:
            self.sync(current, as_of)
        return self.store.open_paper_epoch(as_of, initial_cash, settings["benchmark_symbol"],
                                          [item.symbol for item in watchlist], replacing=replacing)

    def sync(self, epoch: PaperEpoch, as_of: str) -> dict[str, PaperAccount]:
        return self.store.advance_paper_epoch(epoch, as_of, self._advance)

    def _advance(self, epoch: PaperEpoch, account: PaperAccount, bars: list[MarketBar],
                 signals: list[PaperSignal]) -> list[PaperFill]:
        start = account.through or epoch.started_at_utc
        end = max(bar.closed_at_utc for bar in bars)
        if end <= start:
            return []
        by_close = defaultdict(dict)
        for bar in bars:
            if bar.closed_at_utc > start:
                by_close[bar.closed_at_utc][bar.symbol] = bar
        executions = defaultdict(dict)
        for signal in signals:
            opened = utc_text(self.calendar.next_bar_open(datetime.fromisoformat(signal.issued_at_utc)))
            if start <= opened <= signal.due_at_utc:
                executions[opened][signal.symbol] = signal
        fills = []
        for opened, closed in self.calendar.bars_between(datetime.fromisoformat(start), datetime.fromisoformat(end)):
            opened_at, closed_at = utc_text(opened), utc_text(closed)
            aligned = {symbol: bar for symbol, bar in by_close.get(closed_at, {}).items() if bar.opened_at_utc == opened_at}
            fills.extend(advance_bar(epoch, account, opened_at, closed_at, aligned, executions.get(opened_at, {})))
        return fills

    def view(self, epoch: PaperEpoch, as_of: str, model: str, point_limit: int | None = 240) -> dict:
        accounts = self.sync(epoch, as_of)
        if model not in accounts:
            model = "rules"
        account = accounts.get(model) or PaperAccount.start(epoch)
        summaries = {name: account_summary(epoch, state) for name, state in accounts.items()}
        summary = summaries[model] if model in summaries else account_summary(epoch, account)
        holdings, attribution = holdings_and_attribution(account, summary["equity"])
        return {
            "epoch_id": epoch.id, "started_at_utc": epoch.started_at_utc, "model": model, "benchmark": epoch.benchmark,
            "initial_cash": epoch.initial_cash_usd, "basket": epoch.basket, "slippage_bps": SLIPPAGE * 10000,
            "points": account.points[-point_limit:] if point_limit else account.points,
            "gaps": account.gaps, "missed_signals": account.missed_signals, "performance": summary["performance"],
            "summary": summary, "holdings": holdings, "attribution": attribution,
            "trades": self.store.recent_paper_fills(epoch.id, model, before=account.through) if account.through else [],
            "arena": [{"model": name, **summary} for name, summary in summaries.items()],
        }
