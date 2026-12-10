"""Deterministic execution, fees, and cash-account rules for the manual simulator."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_DOWN, ROUND_HALF_UP
from zoneinfo import ZoneInfo

from .market_time import NEW_YORK, MarketCalendar
from .models import MarketBar


ZERO = Decimal(0)
CENT = Decimal("0.01")
SHARE = Decimal("0.00000001")
DEFAULT_SEC_RATE = Decimal("20.60")  # USD per $1 million, SEC FY 2026 advisory
FEE_PLANS = ("us_zero_commission", "ibkr_tiered_style")
MAX_QUOTE_AGE = timedelta(minutes=20)
QUOTE_CLOCK_SKEW = timedelta(seconds=10)
BAR_GRACE = timedelta(minutes=20)
BEIJING = ZoneInfo("Asia/Shanghai")


class SimError(ValueError):
    pass


class SimConflict(SimError):
    pass


def decimal_value(value) -> Decimal:
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise SimError("Enter a valid number.") from error
    if not result.is_finite():
        raise SimError("Enter a finite number.")
    return result


def cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True, slots=True)
class Terms:
    fee_plan: str = FEE_PLANS[0]
    slippage_bps: Decimal = Decimal(5)
    sec_per_million: Decimal = DEFAULT_SEC_RATE

    def __post_init__(self):
        if self.fee_plan not in FEE_PLANS or not 0 <= self.slippage_bps <= 100 or not 0 <= self.sec_per_million <= 1000:
            raise SimError("Choose a fee plan, 0 to 100 bps of slippage and an SEC rate from 0 to 1000.")


@dataclass(frozen=True, slots=True)
class Quote:
    price: Decimal
    at: datetime
    source: str
    captured_at: datetime


@dataclass(frozen=True, slots=True)
class Ticket:
    symbol: str
    side: str
    kind: str
    tif: str
    unit: str
    size: Decimal
    limit_price: Decimal | None = None

    def __post_init__(self):
        if (self.side not in ("BUY", "SELL") or self.kind not in ("MARKET", "MOO", "LIMIT")
                or self.tif not in ("DAY", "GTC") or self.unit not in ("shares", "usd")):
            raise SimError("Choose a supported side, order type, duration and size unit.")
        step = SHARE if self.unit == "shares" else CENT
        if not step <= self.size <= 100_000_000 or self.size != self.size.quantize(step):
            raise SimError("Use a positive size, with up to eight share decimals or two dollar decimals.")
        if self.kind == "LIMIT":
            limit = self.limit_price
            if limit is None or not Decimal("0.0001") <= limit <= 1_000_000 or limit != limit.quantize(Decimal("0.0001")):
                raise SimError("Enter a positive limit price with up to four decimals.")
        elif self.tif != "DAY" or self.limit_price is not None:
            raise SimError("Only limit orders take a limit price or Good till canceled duration.")


@dataclass(frozen=True, slots=True)
class Trade:
    shares: Decimal
    reference_price: Decimal
    price: Decimal
    gross: Decimal
    slippage: Decimal
    commission: Decimal
    taf: Decimal
    sec: Decimal
    cash: Decimal

    @property
    def fees(self) -> Decimal:
        return self.commission + self.taf + self.sec


def trade_price(ticket: Ticket, reference: Decimal, terms: Terms) -> Decimal:
    direction = 1 if ticket.side == "BUY" else -1
    slipped = reference * (1 + direction * terms.slippage_bps / 10_000)
    if ticket.limit_price is None:
        return slipped
    return min(slipped, ticket.limit_price) if ticket.side == "BUY" else max(slipped, ticket.limit_price)


def price_trade(ticket: Ticket, quantity: Decimal, reference: Decimal, terms: Terms) -> Trade:
    price = trade_price(ticket, reference, terms)
    gross = cents(price * quantity)
    commission = taf = sec = ZERO
    if terms.fee_plan == "ibkr_tiered_style":
        commission = min(cents(max(quantity * Decimal("0.005"), Decimal(1))),
                         (gross * Decimal("0.01")).quantize(CENT, rounding=ROUND_DOWN))
    cash = gross + commission
    if ticket.side == "SELL":
        taf = min(quantity * Decimal("0.000166"), Decimal("8.30")).quantize(CENT, rounding=ROUND_CEILING)
        sec = (gross * terms.sec_per_million / 1_000_000).quantize(CENT, rounding=ROUND_CEILING)
        cash = gross - commission - taf - sec
    return Trade(quantity, reference, price, gross, cents(abs(price - reference) * quantity), commission, taf, sec, cash)


def size_trade(ticket: Ticket, reference: Decimal, terms: Terms, quantity: Decimal | None = None) -> Trade:
    if not reference.is_finite() or not ZERO < reference <= 1_000_000:
        raise SimError("A valid reference price is required.")
    if quantity is None:
        if ticket.unit == "shares":
            quantity = ticket.size
        else:
            price = trade_price(ticket, reference, terms)
            upper = int((ticket.size / price) / SHARE)
            if ticket.side == "BUY":
                # Size to the largest whole share increment within the all-in budget.
                low, high = 0, upper
                while low < high:
                    mid = (low + high + 1) // 2
                    if price_trade(ticket, mid * SHARE, reference, terms).cash <= ticket.size:
                        low = mid
                    else:
                        high = mid - 1
                upper = low
            quantity = upper * SHARE
    result = price_trade(ticket, quantity, reference, terms)
    if quantity <= ZERO or result.gross < CENT or result.cash <= ZERO:
        raise SimError("This order is too small to cover its costs. Increase the order size.")
    return result


def valid_regular_quote(session, now: datetime, quote: Quote | None) -> bool:
    return bool(session and quote and session[0] <= now < session[1]
                and max(session[0], now - MAX_QUOTE_AGE) <= quote.at <= session[1]
                and quote.at <= quote.captured_at + QUOTE_CLOCK_SKEW and quote.captured_at <= now
                and ZERO < quote.price <= 1_000_000)


def market_reference(calendar: MarketCalendar, now: datetime, quote: Quote | None) -> Quote:
    session = calendar.session(now)
    if session is None or not session[0] <= now < session[1]:
        clock = calendar.status(now)
        opening = datetime.fromisoformat(clock["next_session_open"]["utc"])
        reason = closed_reason(clock, now)
        wait = opening - now
        hours, minutes = divmod((int(wait.total_seconds()) + 59) // 60, 60)
        raise SimError(f"Market orders require the regular session ({reason}). Next open in {hours}h {minutes}m, "
                       f"{opening.astimezone(NEW_YORK):%b %d at %I:%M %p} ET "
                       f"({opening.astimezone(BEIJING):%b %d at %H:%M} Beijing). Use Market on Open or Limit.")
    if not valid_regular_quote(session, now, quote):
        raise SimError("A recent regular-session quote is unavailable or more than 20 minutes old. Try again or use a limit order.")
    return quote


def closed_reason(clock: dict, now: datetime) -> str:
    if clock["holiday_name"]:
        return clock["holiday_name"]
    if now.astimezone(NEW_YORK).weekday() >= 5:
        return "closed for the weekend"
    phase = clock["phase"].replace("_", " ").lower()
    if clock["is_early_close"] and now >= datetime.fromisoformat(clock["session_close"]["utc"]):
        return phase + " after an early close"
    return phase


def order_window(calendar: MarketCalendar, ticket: Ticket, now: datetime) -> tuple[datetime, datetime | None]:
    session = calendar.session(now)
    if ticket.kind == "MOO" or session is None or now >= session[1]:
        session = calendar.next_session_bounds(now)
    start, close = session
    return max(start, now), close if ticket.tif == "DAY" else None


def match_bar(calendar: MarketCalendar, ticket: Ticket, bar: MarketBar, eligible: datetime, end: datetime | None,
              now: datetime, *, created: datetime | None = None) -> tuple[Decimal, datetime] | None:
    opened = datetime.fromisoformat(bar.opened_at_utc)
    closed = datetime.fromisoformat(bar.closed_at_utc)
    receipt = datetime.fromisoformat(bar.captured_at_utc)
    if (bar.symbol != ticket.symbol or opened < eligible or (end and closed > end)
            or not closed <= receipt <= now or calendar.bar_close(opened) != closed):
        return None
    timely = not bar.history_only and receipt <= closed + BAR_GRACE
    if ticket.kind == "MOO":
        if (opened == eligible == calendar.session(opened)[0] and (created is None or created < eligible)
                and (timely or created is not None)):
            return decimal_value(bar.open), opened
        return None
    if not timely or ticket.kind != "LIMIT":
        return None
    limit = ticket.limit_price
    buy = ticket.side == "BUY"
    if (buy and decimal_value(bar.low) > limit) or (not buy and decimal_value(bar.high) < limit):
        return None
    opening = decimal_value(bar.open)
    if (buy and opening <= limit) or (not buy and opening >= limit):
        return opening, opened
    # OHLC proves a touch but cannot locate the trade within the interval.
    return limit, closed


def settlement_date(calendar: MarketCalendar, executed: datetime) -> str:
    session = calendar.session(executed)
    assert session is not None
    opened, _ = calendar.next_session_bounds(session[0])
    return opened.astimezone(NEW_YORK).date().isoformat()
