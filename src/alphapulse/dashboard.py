from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from datetime import datetime, timedelta
from hashlib import sha256
import json
import logging
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import PAPER_TRADING_ONLY, __version__
from .broker_routes import BrokerDashboard
from .collectors import market_metrics
from .engine import assert_paper_only
from .events import price_move_since_publish
from .forecasting import BASELINE_NAMES
from .market_time import UTC, MarketCalendar, utc_text
from .observation import CycleResult, catch_up_needed, run_cycle
from .paper_ledger import PaperDesk
from .pipeline import SYMBOL_PATTERN, ConfigError, load_watchlist
from .reporting import forecast_evaluation
from .risk_card import REPLAY_PATH, risk_card
from .sample import seed_sample
from .scheduler import hourly_scheduler
from .startup import StartupConflict, WindowsStartup
from .storage import ForecastStore, PaperEpochConflict
from .volatility import HISTORY_BARS

Horizon = Literal["1h", "1d", "5d"]
RefreshMode = Literal["full", "cached"]
STATIC = Path(__file__).with_name("web")
LOGGER = logging.getLogger(__name__)


class WatchInput(BaseModel):
    symbol: str = Field(min_length=1, max_length=32)
    name: str = Field(default="", max_length=100)

class StartupInput(BaseModel):
    enabled: StrictBool


class PaperReset(BaseModel):
    epoch_id: int = Field(gt=0, strict=True)
    initial_cash_usd: float = Field(gt=0, allow_inf_nan=False, strict=True)


def normalized_symbol(value: str) -> str:
    symbol = value.strip().upper()
    if SYMBOL_PATTERN.fullmatch(symbol) is None:
        raise HTTPException(422, "Enter a valid U.S. stock symbol, such as NVDA or BRK-B.")
    return symbol


def forecast_traces(store, records):
    traces = [asdict(row) for row in records]
    for trace in traces:
        detail = trace["details"]
        reference, price = trace["reference_price"], trace["realized_price"]
        trace["settled_return_pct"] = None
        trace["inside_range_80"] = None
        if trace["realized_outcome"] is None or price is None or not (isfinite(price) and isfinite(reference)
                                                                    and price > 0 and reference > 0):
            continue
        observed = (price / reference - 1) * 100
        trace["settled_return_pct"] = observed
        if detail and detail["interval_coverage"] == 0.8:
            trace["inside_range_80"] = detail["return_low_pct"] - 1e-10 <= observed <= detail["return_high_pct"] + 1e-10
    evidence = [(trace, item) for trace in traces if trace["details"] for item in trace["details"]["evidence"]
                if item["category"] in ("news", "sec_filing", "scheduled_earnings")]
    if not evidence:
        return traces
    valid_times = []
    for trace, _ in evidence:
        try:
            valid_times.append((utc_text(datetime.fromisoformat(trace["details"]["reference_at_utc"])),
                                utc_text(datetime.fromisoformat(trace["details"]["evidence_at_utc"]))))
        except (TypeError, ValueError):
            continue
    if not valid_times:
        return traces
    start = datetime.fromisoformat(min(pair[0] for pair in valid_times))
    end = max(pair[1] for pair in valid_times)
    # The collection gives forecasts a few minutes to receive the reference close.
    # Releases and citations are still classified against the candle close itself.
    bars = {symbol: store.bars_between(symbol, utc_text(start - timedelta(days=14)), end)
            for symbol in {item["symbol"] for _, item in evidence}}
    for trace, item in evidence:
        details = trace["details"]
        item.update(price_move_since_publish(item["published_at_utc"], item["captured_at_utc"],
                                            details["reference_at_utc"], bars[item["symbol"]],
                                            bars_visible_at_utc=details["evidence_at_utc"],
                                            published_precision=item["published_precision"]))
    return traces


class WatchlistConfig:
    def __init__(self, base: Path, local: Path) -> None:
        self.base = base
        self.local = local
        self.lock = Lock()

    @property
    def path(self) -> Path:
        return self.local if self.local.is_file() else self.base

    def change(self, symbol: str, name: str | None) -> None:
        with self.lock:
            _, payload = load_watchlist(self.path)
            items = payload.setdefault("watchlist", [])
            existing = next((item for item in items if item["symbol"].strip().upper() == symbol), None)
            if name is None:
                if existing is None:
                    raise HTTPException(404, "That symbol is not on the watchlist.")
                items.remove(existing)
            else:
                if existing is not None:
                    raise HTTPException(409, "That symbol is already on the watchlist.")
                items.append({"symbol": symbol, "name": name.strip() or symbol, "sector": "", "notes": ""})
            temporary = None
            try:
                self.local.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile("w", dir=self.local.parent, prefix=".watchlist-", suffix=".tmp",
                                        encoding="utf-8", delete=False) as handle:
                    temporary = Path(handle.name)
                    json.dump(payload, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
                os.replace(temporary, self.local)
            except OSError as error:
                raise ConfigError("Unable to save the watchlist. Check write access to the configuration folder.") from error
            finally:
                if temporary is not None:
                    with suppress(OSError):
                        temporary.unlink(missing_ok=True)


class RefreshController:
    def __init__(self, job: Callable[[RefreshMode], CycleResult]) -> None:
        self.job = job
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="alphapulse-refresh")
        self.lock = Lock()
        self.state = {"phase": "idle", "at": None, "mode": None, "quality": None, "result": None, "error": None}

    def request(self, mode: RefreshMode = "full") -> dict | None:
        with self.lock:
            if self.state["phase"] == "running":
                return None
            self.state = {"phase": "running", "at": utc_text(datetime.now(UTC)), "mode": mode,
                          "quality": None, "result": None, "error": None}
            self.pool.submit(self._run, mode)
            return self.state.copy()

    def _run(self, mode: RefreshMode) -> None:
        try:
            cycle = self.job(mode)
        except Exception as error:
            LOGGER.error("Refresh failed: %s", type(error).__name__)
            with self.lock:
                self.state.update(phase="failed", error=str(error) if isinstance(error, ConfigError)
                                  else f"Refresh failed ({type(error).__name__}).")
        else:
            quality = "cached" if mode == "cached" else "live"
            if mode == "full" and cycle.warnings:
                quality = "partial" if cycle.market or cycle.added_news else "unavailable"
            with self.lock:
                self.state.update(phase="finished", quality=quality, result=asdict(cycle))

    def status(self) -> dict:
        with self.lock:
            return self.state.copy()


def local_write(request: Request) -> None:
    origin = request.headers.get("origin")
    host = request.headers.get("host")
    if request.headers.get("x-alphapulse-local") != "1" or (origin and origin != f"http://{host}"):
        raise HTTPException(403, "This operation accepts requests from the local dashboard only.")


def create_app(store: ForecastStore, settings: WatchlistConfig, *, sample: bool = False,
               schedule: bool = True, background: bool = False, startup: WindowsStartup | None = None,
               run_refresh: Callable[[], CycleResult] | None = None,
               broker_clock: Callable[[], datetime] = lambda: datetime.now(UTC), broker_poll: bool = True,
               replay_path: Path = REPLAY_PATH) -> FastAPI:
    assert_paper_only()
    calendar = MarketCalendar()
    desk = PaperDesk(store, calendar, sample=sample)
    broker = BrokerDashboard(store, calendar, broker_clock, sample)
    if sample:
        startup = None

    def refresh(mode: RefreshMode = "full") -> CycleResult:
        if sample:
            items, meta = load_watchlist(settings.path)
            total = seed_sample(store, items, meta["benchmark_symbol"], meta["band_mode"],
                                tuple(meta["intraday_variance_multipliers"]),
                                temperature_scaling=meta["temperature_scaling"], event_now=broker_clock())
            now = utc_text(datetime.now(UTC))
            desk.sync(desk.open(now, items, meta), now)
            return CycleResult(forecasts=total, models=["rules", *BASELINE_NAMES])
        if mode == "full" and run_refresh is not None:
            return run_refresh()
        return run_cycle(settings.path, store, mode)

    controller = RefreshController(refresh)
    scheduler = hourly_scheduler(
        lambda: controller.request() is not None, calendar,
        needs_prices=lambda at: catch_up_needed(settings.path, store, calendar, at),
    ) if schedule and not sample else None

    def next_run() -> str | None:
        job = scheduler.get_job("hourly-refresh") if scheduler is not None else None
        return utc_text(job.next_run_time) if job and job.next_run_time is not None else None

    @asynccontextmanager
    async def lifespan(_app):
        if sample:
            refresh()
        else:
            items, meta = load_watchlist(settings.path)
            now = utc_text(datetime.now(UTC))
            desk.sync(desk.open(now, items, meta), now)
        if scheduler is not None:
            scheduler.start()
        try:
            async with broker.monitor(broker_poll):
                yield
        finally:
            if scheduler is not None:
                scheduler.shutdown()
            controller.pool.shutdown(wait=True)

    app = FastAPI(title="AlphaPulse", version=__version__, lifespan=lifespan, docs_url=None,
                  redoc_url=None, openapi_url=None)
    paths = (store.db_path, settings.base, settings.local)
    app.state.instance_id = sha256("\0".join(os.path.normcase(str(path.resolve())) for path in paths).encode()).hexdigest()
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
    broker.bind(app, store, normalized_symbol, local_write)

    @app.exception_handler(ConfigError)
    async def configuration_unavailable(_request: Request, error: ConfigError):
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.middleware("http")
    async def local_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        return response

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    @app.get("/health")
    def health():
        return {"status": "ok", "app": "AlphaPulse", "version": __version__,
                "paper_only": PAPER_TRADING_ONLY, "sample": sample,
                "background": background, "scheduler_running": scheduler is not None and scheduler.running,
                "instance_id": app.state.instance_id}

    @app.get("/api/market-clock")
    def market_clock():
        return {**calendar.status(datetime.now(UTC)), "next_run": next_run()}

    @app.get("/api/overview")
    def overview(model: str = "rules", horizon: Horizon = "1h"):
        watchlist, meta = load_watchlist(settings.path)
        now = utc_text(datetime.now(UTC))
        rows = []
        for item in watchlist:
            bars = store.bars(item.symbol, now, limit=HISTORY_BARS)
            recent = store.timeline(item.symbol, model, horizon, 2)
            news = store.news(item.symbol, now, "0000", limit=1)
            rows.append({
                **asdict(item), "market": market_metrics(bars, calendar) if bars else None,
                "price_at": bars[-1].closed_at_utc if bars else None,
                "forecast": asdict(recent[-1]) if recent else None,
                "delta_up": recent[-1].prob_up - recent[-2].prob_up if len(recent) == 2 else None,
                "delta_down": recent[-1].prob_down - recent[-2].prob_down if len(recent) == 2 else None,
                "headline": asdict(news[0]) if news else None,
            })
        return {"version": __version__, "sample": sample, "paper_only": PAPER_TRADING_ONLY, "symbols": rows,
                "models": store.model_names(), "benchmark": meta.get("benchmark_symbol", "SPY"),
                "next_run": next_run(), "refresh": controller.status()}

    @app.get("/api/timeline/{symbol}")
    def timeline(symbol: str, model: str = "rules", horizon: Horizon = "1h"):
        records = store.timeline(normalized_symbol(symbol), model, horizon, 48)
        return forecast_traces(store, records)

    @app.get("/api/risk-card/{symbol}")
    def next_day_risk(symbol: str, model: str = "rules", horizon: Literal["1d"] = "1d"):
        return risk_card(store, replay_path, normalized_symbol(symbol), model, broker_clock(), calendar,
                         sample=sample)

    @app.get("/api/scoreboard")
    def scoreboard(model: str = "rules", horizon: Horizon | None = None):
        equity = portfolio(model)
        report = forecast_evaluation(store, model=model, horizon=horizon, calendar=calendar)
        return {**report, "equity": equity}

    @app.get("/api/portfolio")
    def portfolio(model: str = "rules"):
        items, meta = load_watchlist(settings.path)
        now = utc_text(datetime.now(UTC))
        return desk.view(desk.open(now, items, meta), now, model)

    @app.post("/api/portfolio/reset", status_code=201, dependencies=[Depends(local_write)])
    def reset_portfolio(payload: PaperReset):
        items, meta = load_watchlist(settings.path)
        now = utc_text(datetime.now(UTC))
        try:
            epoch = desk.reset(now, items, meta, desk.open(now, items, meta), payload.initial_cash_usd, payload.epoch_id)
        except PaperEpochConflict as error:
            raise HTTPException(409, str(error)) from error
        desk.sync(epoch, now)
        return asdict(epoch)

    @app.get("/api/portfolio/trades/{forecast_id}/trace")
    def trade_trace(forecast_id: int):
        forecast = store.paper_fill_forecast(forecast_id)
        if forecast is None:
            raise HTTPException(404, "No paper fill is linked to this forecast.")
        return forecast_traces(store, [forecast])[0]

    @app.get("/api/startup", dependencies=[Depends(local_write)])
    def startup_status():
        try:
            status = startup.status() if startup is not None else {"available": False, "enabled": False, "conflict": False}
        except OSError as error:
            raise HTTPException(503, "Windows startup settings are unavailable.") from error
        return {**status, "background": background, "scheduler_running": scheduler is not None and scheduler.running}

    @app.put("/api/startup", dependencies=[Depends(local_write)])
    def change_startup(payload: StartupInput):
        if startup is None or not startup.available:
            raise HTTPException(409, "Windows startup can be changed from the default live dashboard.")
        try:
            startup.set_enabled(payload.enabled)
        except StartupConflict as error:
            raise HTTPException(409, str(error)) from error
        except OSError as error:
            raise HTTPException(503, "Windows startup settings could not be saved.") from error
        return startup_status()

    @app.get("/api/status")
    def refresh_status():
        return controller.status()

    @app.post("/api/refresh", status_code=202, dependencies=[Depends(local_write)])
    def refresh_now(mode: RefreshMode = "full"):
        if sample and mode == "cached":
            raise HTTPException(409, "The sample dashboard uses its own offline refresh.")
        state = controller.request(mode)
        if state is None:
            raise HTTPException(409, "A refresh is already in progress.")
        return state

    @app.post("/api/watchlist", status_code=201, dependencies=[Depends(local_write)])
    def add_watch(payload: WatchInput):
        symbol = normalized_symbol(payload.symbol)
        settings.change(symbol, payload.name)
        return {"symbol": symbol}

    @app.delete("/api/watchlist/{symbol}", dependencies=[Depends(local_write)])
    def remove_watch(symbol: str):
        settings.change(normalized_symbol(symbol), None)
        return {"removed": True}

    return app
