"""Loopback dashboard endpoints for the personal paper account and chart."""

from bisect import bisect_left, bisect_right
from contextlib import asynccontextmanager
from datetime import datetime
from decimal import Decimal
from typing import Literal
import asyncio
import logging

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .broker_ledger import SimLedger
from .broker_market import BrokerMarket, quote_payload
from .broker_sim import BEIJING, SimConflict, SimError, Terms, Ticket, closed_reason
from .events import event_payload
from .market_time import utc_text


LOGGER = logging.getLogger(__name__)


def chart_events(store, calendar, symbol, cutoff, now, candles):
    ends = [bar["closed_at_utc"] for bar in candles]
    result = []
    for event in reversed(store.official_events(symbol, cutoff, utc_text(now))):
        released = datetime.fromisoformat(event.published_at_utc)
        session = calendar.session(released)
        trading_at = released if session and session[0] <= released <= session[1] else calendar.next_session_bounds(released)[0]
        stamp = utc_text(trading_at)
        index = bisect_left(ends, stamp)
        candle = candles[index] if index < len(candles) else None
        result.append({**event_payload(event), "marker": "8K" if event.form_type == "8-K" else "SEC",
                       "candle_at_utc": candle["opened_at_utc"] if candle and candle["opened_at_utc"] <= stamp else None})
    return result


class OrderInput(BaseModel):
    account_id: int = Field(gt=0, strict=True)
    symbol: str = Field(min_length=1, max_length=32)
    side: Literal["BUY", "SELL"]
    kind: Literal["MARKET", "MOO", "LIMIT"]
    tif: Literal["DAY", "GTC"] = "DAY"
    unit: Literal["shares", "usd"]
    size: Decimal = Field(gt=0, max_digits=17, decimal_places=8)
    limit_price: Decimal | None = Field(default=None, gt=0, max_digits=12, decimal_places=4)
    client_order_id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9-]+$")


class ResetInput(BaseModel):
    account_id: int = Field(gt=0, strict=True)
    initial_cash: Decimal = Field(gt=0, le=100_000_000, decimal_places=2)
    fee_plan: Literal["us_zero_commission", "ibkr_tiered_style"] = "us_zero_commission"
    slippage_bps: Decimal = Field(default=Decimal(5), ge=0, le=100, decimal_places=4)
    sec_per_million: Decimal = Field(default=Decimal("20.60"), ge=0, le=1000, decimal_places=4)


class BrokerDashboard:
    def __init__(self, store, calendar, clock, sample):
        self.clock = clock
        self.calendar = calendar
        self.ledger = SimLedger(store.db_path, calendar)
        self.market = BrokerMarket(store, calendar, clock, sample=sample)

    def inputs(self, fetch=False, quotes=None):
        openings = {}
        deferred_openings = set()
        pending, held = self.ledger.targets(opening_orders=openings)
        now = self.clock()
        bars, marks = self.market.execution_inputs(pending, held, now, fetch=fetch, opening_orders=openings,
                                                  deferred_openings=deferred_openings)
        if quotes is not None:
            for symbol in held | set(pending):
                if quote := self.market.quote(symbol, now, fetch=False):
                    quotes[symbol] = quote
        return bars, marks, deferred_openings

    def _tick(self):
        batches, marks, deferred = self.inputs(fetch=True)
        if batches or marks:
            self.ledger.synchronize(self.clock(), batches, marks, deferred_openings=deferred)

    @asynccontextmanager
    async def monitor(self, enabled):
        if not enabled:
            yield
            return
        stop = asyncio.Event()

        async def run():
            while not stop.is_set():
                try:
                    await asyncio.to_thread(self._tick)
                except Exception:
                    LOGGER.exception("Manual paper ledger update failed")
                try:
                    await asyncio.wait_for(stop.wait(), 15)
                except TimeoutError:
                    pass

        task = asyncio.create_task(run())
        try:
            yield
        finally:
            stop.set()
            await task

    def bind(self, app, store, normalize, local_write):
        @app.exception_handler(SimError)
        async def sim_error(_request: Request, error: SimError):
            return JSONResponse(status_code=409 if isinstance(error, SimConflict) else 422, content={"detail": str(error)})

        @app.get("/api/sim/account")
        def account(season: int | None = None):
            quotes = {}
            bars, marks, deferred = self.inputs(quotes=quotes)
            now = self.clock()
            view = self.ledger.view(now, bars, marks, season, quotes=quotes, deferred_openings=deferred)
            market = self.calendar.status(now)
            if market["phase"] != "OPEN":
                next_open = datetime.fromisoformat(market["next_session_open"]["utc"])
                market["seconds_to_next_open"] = max(0, int((next_open - now).total_seconds()))
                market["next_session_open"]["beijing"] = next_open.astimezone(BEIJING).isoformat()
                market["closed_reason"] = closed_reason(market, now)
            return {**view, "market": market, "sample": self.market.sample}

        def ticket_inputs(payload):
            ticket = Ticket(normalize(payload.symbol), payload.side, payload.kind, payload.tif, payload.unit,
                            payload.size, payload.limit_price)
            now = self.clock()
            session = self.calendar.session(now)
            regular = session is not None and session[0] <= now < session[1]
            quote = self.market.quote(ticket.symbol, now, fetch=bool(regular and ticket.kind != "LIMIT"))
            fallback = self.market.latest_close(ticket.symbol, self.clock()) if ticket.kind == "MOO" else None
            return ticket, quote, fallback

        @app.post("/api/sim/preview", dependencies=[Depends(local_write)])
        def preview(payload: OrderInput):
            ticket, quote, fallback = ticket_inputs(payload)
            bars, marks, deferred = self.inputs()
            self.ledger.synchronize(self.clock(), bars, marks, deferred_openings=deferred)
            return self.ledger.preview(payload.account_id, ticket, self.clock(), quote, fallback)

        @app.post("/api/sim/orders", status_code=201, dependencies=[Depends(local_write)])
        def place(payload: OrderInput):
            ticket, quote, fallback = ticket_inputs(payload)
            bars, marks, deferred = self.inputs()
            self.ledger.synchronize(self.clock(), bars, marks, deferred_openings=deferred)
            return self.ledger.place(payload.account_id, ticket, self.clock(), quote, fallback, payload.client_order_id)

        @app.delete("/api/sim/orders/{order_id}", dependencies=[Depends(local_write)])
        def cancel(order_id: int, account_id: int):
            bars, marks, deferred = self.inputs()
            return self.ledger.cancel(account_id, order_id, self.clock(), bars, marks, deferred_openings=deferred)

        @app.post("/api/sim/reset", status_code=201, dependencies=[Depends(local_write)])
        def reset(payload: ResetInput):
            terms = Terms(payload.fee_plan, payload.slippage_bps, payload.sec_per_million)
            bars, marks, deferred = self.inputs()
            account_id = self.ledger.reset(payload.account_id, payload.initial_cash, terms, self.clock(), bars, marks,
                                           deferred_openings=deferred)
            return {"id": account_id}

        @app.get("/api/chart/{symbol}")
        def chart(symbol: str, interval: Literal["1h", "1d"] = "1h",
                  range: Literal["1m", "3m", "6m", "1y"] = "1m",
                  model: str = "rules", horizon: Literal["1h", "1d", "5d"] = "1h"):
            symbol = normalize(symbol)
            now = self.clock()
            candles, cutoff = self.market.chart(symbol, interval, range, now)
            session = self.calendar.session(now)
            regular = session is not None and session[0] <= now < session[1]
            quote = self.market.quote(symbol, self.clock(), fetch=regular)
            quote = quote or self.market.latest_close(symbol, self.clock())
            fills, avg_cost = self.ledger.chart_overlay(symbol, cutoff)
            openings = [bar["opened_at_utc"] for bar in candles]
            markers = []
            for fill in fills:
                event = fill["bar_opened_at_utc"] or fill["executed_at_utc"]
                index = bisect_right(openings, event) - 1
                candle = candles[index] if index >= 0 else None
                in_candle = candle is not None and event < candle["closed_at_utc"]
                markers.append({"side": fill["side"], "at_utc": fill["executed_at_utc"], "price": fill["price"],
                                "order_id": fill["order_id"],
                                "candle_at_utc": candle["opened_at_utc"] if in_candle else None})
            recent = store.timeline(symbol, model, horizon, 48)
            forecast = next((row for row in reversed(recent) if row.forecast_at_utc <= utc_text(now)
                             and row.details and row.details.interval_coverage == 0.8), None)
            band = None
            if forecast:
                details = forecast.details
                band = {"model": details.model, "horizon": details.horizon,
                        "reference_at_utc": details.reference_at_utc, "due_at_utc": details.due_at_utc,
                        "low_pct": details.return_low_pct, "high_pct": details.return_high_pct,
                        "low": forecast.reference_price * (1 + details.return_low_pct / 100),
                        "high": forecast.reference_price * (1 + details.return_high_pct / 100)}
            return {"symbol": symbol, "interval": interval, "range": range, "sample": self.market.sample,
                    "candles": candles, "quote": quote_payload(quote), "markers": markers,
                    "events": chart_events(store, self.calendar, symbol, cutoff, now, candles),
                    "avg_cost": avg_cost, "forecast_band": band}
