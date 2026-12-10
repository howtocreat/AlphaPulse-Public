"""Point-in-time corporate events and price reaction measurements."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic, sleep
from typing import Literal
from urllib.parse import quote

import httpx

from . import __version__
from .market_time import NEW_YORK, UTC, utc_text
from .models import EvidenceItem, MarketBar


SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/"
SEC_FORMS = frozenset(("8-K", "10-Q", "10-K", "NT 10-Q", "NT 10-K", "6-K"))
SEC_ITEMS = {"2.02": "Earnings release", "5.02": "Executive or director change", "8.01": "Other material events"}
SEC_CACHE_NAME = "alphapulse.sec-tickers.json"
SOURCE_ERRORS = (httpx.HTTPError, OSError, ValueError, TypeError, KeyError)


@dataclass(frozen=True, slots=True)
class CorporateEvent:
    symbol: str
    event_key: str
    event_kind: Literal["scheduled_earnings", "official_sec", "media_news"]
    form_type: str
    title: str
    summary: str
    source: str
    url: str
    occurred_at_utc: str
    published_at_utc: str
    captured_at_utc: str
    status: Literal["scheduled", "confirmed", "reported"]
    raw_meta_json: str

    @property
    def metadata(self) -> dict:
        return json.loads(self.raw_meta_json)

    def evidence(self) -> EvidenceItem:
        return EvidenceItem(self.symbol, self.captured_at_utc, self.source,
                            {"official_sec": "sec_filing", "media_news": "news",
                             "scheduled_earnings": "scheduled_earnings"}[self.event_kind],
                            self.title, 0, self.url, self.published_at_utc,
                            form_type=self.form_type, published_precision=self.metadata.get("published_precision", "second"))


EVENT_FIELDS = tuple(CorporateEvent.__dataclass_fields__)
EVENT_COLUMNS = """symbol TEXT NOT NULL, event_key TEXT NOT NULL, event_kind TEXT NOT NULL
        CHECK (event_kind IN ('scheduled_earnings', 'official_sec', 'media_news')),
    form_type TEXT NOT NULL, title TEXT NOT NULL, summary TEXT NOT NULL, source TEXT NOT NULL,
    url TEXT NOT NULL, occurred_at_utc TEXT NOT NULL, published_at_utc TEXT NOT NULL, captured_at_utc TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('scheduled', 'confirmed', 'reported')), raw_meta_json TEXT NOT NULL"""


def _date_stamp(day: date, when: time = time.min) -> str:
    return utc_text(datetime.combine(day, when, NEW_YORK))


def parse_sec_filings(symbol: str, cik: int, columns: dict, received: datetime) -> list[CorporateEvent]:
    if not isinstance(columns, dict) or not all(isinstance(columns.get(key), list)
                                                for key in ("form", "accessionNumber", "filingDate")):
        raise ValueError("Invalid SEC filings data.")
    if len({len(columns[key]) for key in ("form", "accessionNumber", "filingDate")}) != 1:
        raise ValueError("Mismatched SEC filing columns.")

    def field(name, index):
        values = columns.get(name)
        return values[index] if isinstance(values, list) and index < len(values) else ""

    captured = utc_text(received)
    events = []
    for i, form in enumerate(columns["form"]):
        accession = field("accessionNumber", i)
        if form not in SEC_FORMS or not isinstance(accession, str) or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
            continue
        filing_day = date.fromisoformat(field("filingDate", i))
        acceptance = field("acceptanceDateTime", i)
        if acceptance:
            accepted = datetime.fromisoformat(acceptance)
            if accepted.tzinfo is None:
                accepted = accepted.replace(tzinfo=NEW_YORK)
            published, precision = utc_text(accepted), "second"
        else:
            # With only a filing date, withhold the row until that entire Eastern date has passed.
            published, precision = _date_stamp(filing_day, time.max), "date"
        if published > captured:
            continue
        items = re.findall(r"\b\d\.\d{2}\b", field("items", i) or "")
        detail = "; ".join(SEC_ITEMS[item] for item in items if item in SEC_ITEMS)
        report_day = field("reportDate", i)
        occurred = _date_stamp(date.fromisoformat(report_day)) if report_day and form in ("8-K", "6-K") else published
        metadata = {"accession_number": accession, "cik": cik, "items": items, "filing_date": filing_day.isoformat(),
                    "report_date": report_day, "published_precision": precision, "acceptance_date_time": acceptance}
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}-index.htm"
        events.append(CorporateEvent(symbol, accession, "official_sec", form, f"{symbol} Form {form}" +
                                     (f" · {detail}" if detail else ""), field("primaryDocDescription", i) or form,
                                     "SEC EDGAR", url, occurred, published, captured,
                                     "reported" if "2.02" in items or form in ("10-Q", "10-K") else "confirmed",
                                     json.dumps(metadata, sort_keys=True)))
    return events


class SecRateLimiter:
    def __init__(self, clock=monotonic, pause=sleep):
        self.clock, self.pause = clock, pause
        self.lock = Lock()
        self.next_request = 0.0
        self.blocked_until = 0.0

    def get(self, client, url, headers):
        with self.lock:
            if self.clock() < self.blocked_until:
                raise ValueError("SEC EDGAR is in a temporary fair-access cooldown.")
            self.pause(max(0.0, self.next_request - self.clock()))
            self.next_request = self.clock() + 0.21
            response = client.get(url, headers=headers, timeout=5, follow_redirects=False)
            if response.status_code in (403, 429):
                retry = response.headers.get("Retry-After", "")
                self.blocked_until = self.clock() + (max(60, int(retry)) if retry.isascii() and retry.isdigit() else 60)
            return response


_SEC_LIMITER = SecRateLimiter()


class SecEdgar:
    def __init__(self, client: httpx.Client, cache_path: Path, *, clock=lambda: datetime.now(UTC),
                 limiter=_SEC_LIMITER):
        self.client, self.cache_path, self.clock, self.limiter = client, cache_path, clock, limiter
        self.user_agent = os.getenv("ALPHAPULSE_SEC_USER_AGENT") or f"AlphaPulse/{__version__} (local-research-observatory)"

    def _get(self, url):
        response = self.limiter.get(self.client, url, {"User-Agent": self.user_agent, "Accept": "application/json"})
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("SEC returned an invalid JSON object.")
        return payload

    def ticker_map(self) -> dict[str, int]:
        cached = {}
        try:
            cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if not isinstance(cached, dict) or not all(isinstance(cik, int) and cik > 0 for cik in cached.values()):
                cached = {}
            age = self.clock().timestamp() - self.cache_path.stat().st_mtime
            if cached and age < 86400:
                return cached
        except (OSError, ValueError):
            pass
        try:
            payload = self._get(SEC_TICKERS_URL)
            mapping = {entry["ticker"].upper(): int(entry["cik_str"]) for entry in payload.values()}
            if not mapping:
                raise ValueError("SEC returned an empty ticker map.")
        except SOURCE_ERRORS:
            if cached:
                return cached
            raise
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.cache_path.parent, delete=False) as file:
                temporary = Path(file.name)
                json.dump(mapping, file, sort_keys=True)
            temporary.replace(self.cache_path)
        except OSError:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return mapping

    def filings(self, symbol: str, cik: int, start: date, end: date, *, include_archives=False):
        root = self._get(f"{SEC_SUBMISSIONS_URL}CIK{cik:010d}.json")["filings"]
        events = parse_sec_filings(symbol, cik, root["recent"], self.clock())
        if include_archives:
            for archive in root.get("files", []):
                # filingDate may roll over to the next business day after acceptance.
                if date.fromisoformat(archive["filingTo"]) < start or date.fromisoformat(archive["filingFrom"]) > end + timedelta(days=7):
                    continue
                name = archive["name"]
                if not re.fullmatch(fr"CIK{cik:010d}-submissions-\d+\.json", name):
                    raise ValueError("Invalid SEC submissions archive name.")
                old = self._get(SEC_SUBMISSIONS_URL + name)
                events.extend(parse_sec_filings(symbol, cik, old, self.clock()))
        return sorted({event.event_key: event for event in reversed(events)
                       if start <= datetime.fromisoformat(event.published_at_utc).astimezone(NEW_YORK).date() <= end
                       }.values(), key=lambda event: (event.published_at_utc, event.event_key))

    def collect(self, symbols, start, end, *, include_archives=False):
        records, errors = {}, {}
        try:
            mapping = self.ticker_map()
        except SOURCE_ERRORS as error:
            return records, {symbol: f"SEC ticker mapping: {_source_error(error)}" for symbol in symbols}
        for symbol in symbols:
            try:
                cik = mapping[symbol.replace(".", "-")]
                records[symbol] = self.filings(symbol, cik, start, end, include_archives=include_archives)
            except SOURCE_ERRORS as error:
                errors[symbol] = f"SEC EDGAR: {_source_error(error)}"
                if isinstance(error, httpx.HTTPStatusError) and error.response.status_code in (403, 429):
                    errors.update({pending: errors[symbol] for pending in symbols if pending not in records and pending not in errors})
                    break
        return records, errors


def _source_error(error):
    return f"HTTP {error.response.status_code}" if isinstance(error, httpx.HTTPStatusError) else type(error).__name__


def scheduled_earnings(symbol, first, last, received, *, source="Yahoo Finance Calendar", url=None):
    stamp = utc_text(received)
    days = f"{first.isoformat()}" if first == last else f"{first.isoformat()}–{last.isoformat()}"
    return CorporateEvent(symbol, f"earnings:{days}", "scheduled_earnings", "", f"{symbol} earnings scheduled for {days}",
                          "Estimated reporting date from the earnings calendar.", source,
                          url if url is not None else f"https://finance.yahoo.com/quote/{quote(symbol, safe='')}/",
                          _date_stamp(first), stamp, stamp, "scheduled",
                          json.dumps({"first_et_date": first.isoformat(), "last_et_date": last.isoformat(),
                                      "published_precision": "observed"}))


def collect_earnings_calendar(symbol, clock=lambda: datetime.now(UTC)):
    import yfinance

    values = yfinance.Ticker(symbol).calendar.get("Earnings Date") or []
    received = clock()
    today = received.astimezone(NEW_YORK).date()
    days = sorted(day for value in values if isinstance(value, date)
                  if (day := value.date() if isinstance(value, datetime) else value) >= today)
    return scheduled_earnings(symbol, days[0], days[-1], received) if days else None


def available_event(event: CorporateEvent, cutoff: str, *, historical_sec: bool = False) -> bool:
    """Archived SEC acceptance provides a historical proxy; all other sources need actual capture."""
    return event.published_at_utc <= cutoff and (
        historical_sec and event.event_kind == "official_sec" or event.captured_at_utc <= cutoff)


def event_payload(event: CorporateEvent) -> dict:
    metadata = event.metadata
    return {"symbol": event.symbol, "event_kind": event.event_kind, "form_type": event.form_type,
            "title": event.title, "status": event.status, "source": event.source, "url": event.url,
            "occurred_at_utc": event.occurred_at_utc, "published_at_utc": event.published_at_utc,
            "captured_at_utc": event.captured_at_utc, "published_precision": metadata.get("published_precision"),
            "filing_et_date": metadata.get("filing_date"),
            "first_et_date": metadata.get("first_et_date"), "last_et_date": metadata.get("last_et_date")}


def price_move_since_publish(
    published_at_utc: str, captured_at_utc: str, reference_at_utc: str, bars: Sequence[MarketBar],
    *, bars_visible_at_utc: str | None = None, published_precision: str = "second",
) -> dict:
    result = {"ingest_delay_minutes": None, "move_since_publish_pct": None,
              "post_cutoff": False, "freshness_tag": "unavailable"}
    try:
        published, captured, reference, available = map(datetime.fromisoformat, (
            published_at_utc, captured_at_utc, reference_at_utc, bars_visible_at_utc or reference_at_utc))
        if any(value.utcoffset() is None for value in (published, captured, reference, available)) or captured < published:
            return result
    except (ValueError, TypeError):
        return result
    if published_precision == "second":
        result["ingest_delay_minutes"] = (captured - published).total_seconds() / 60
    if max(published, captured) > reference:
        return {**result, "post_cutoff": True, "freshness_tag": "post_cutoff_next_cycle"}
    if published_precision != "second":
        return result
    visible = []
    for bar in bars:
        closed = datetime.fromisoformat(bar.closed_at_utc)
        received = datetime.fromisoformat(bar.captured_at_utc)
        if closed <= reference and received <= available and isfinite(bar.close) and bar.close > 0:
            visible.append((closed, bar.close))
    before = max((pair for pair in visible if pair[0] < published), default=None)
    last = max(visible, default=None)
    if before and last[0] >= published:
        move = 100 * (last[1] / before[1] - 1)
        result.update(move_since_publish_pct=move,
                      freshness_tag="partially_priced_in" if abs(move) >= 1 else "fresh_pre_move")
    return result
