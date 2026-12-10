from __future__ import annotations

from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import asdict, astuple
from datetime import datetime, timedelta
import json
import sqlite3
from pathlib import Path

from .events import EVENT_COLUMNS, EVENT_FIELDS, CorporateEvent
from .market_time import NEW_YORK, utc_text
from .models import AgentOpinion, EvidenceItem, ForecastDetails, HourlyForecast, MarketBar, OutcomeBucket, ProbabilityVector
from .portfolio import REFERENCE_MODELS, PaperAccount, PaperEpoch, PaperFill, PaperSignal
from .stage5 import BriefEvidence, EventBrief, freeze_evidence


@contextmanager
def read_only_snapshot(path: Path):
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database file does not exist: {path}")
    # SQLite may create WAL sidecars even when the main file was opened read-only.
    with path.open("rb") as source:
        header = source.read(20)
    if header.startswith(b"SQLite format 3\0") and 2 in header[18:20]:
        if not all(path.with_name(path.name + suffix).is_file() for suffix in ("-wal", "-shm")):
            raise sqlite3.OperationalError(
                "WAL-mode database is missing its -wal or -shm file. Use a consistent SQLite backup in rollback-journal mode."
            )
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=15)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        conn.execute("BEGIN")
        yield conn


SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    forecast_at_utc TEXT NOT NULL,
    horizon_hours INTEGER NOT NULL,
    reference_price REAL NOT NULL,
    prob_up REAL NOT NULL,
    prob_flat REAL NOT NULL,
    prob_down REAL NOT NULL,
    expected_return_pct REAL NOT NULL,
    paper_action TEXT NOT NULL,
    target_weight REAL NOT NULL,
    summary_rationale TEXT NOT NULL,
    opinions_json TEXT NOT NULL,
    realized_price REAL,
    realized_outcome TEXT,
    brier_score REAL,
    settled_at_utc TEXT
);

CREATE INDEX IF NOT EXISTS idx_forecasts_symbol_time
ON forecasts(symbol, forecast_at_utc DESC);

CREATE TABLE IF NOT EXISTS market_bars (
    symbol TEXT NOT NULL, opened_at_utc TEXT NOT NULL, closed_at_utc TEXT NOT NULL,
    captured_at_utc TEXT NOT NULL, open REAL NOT NULL, high REAL NOT NULL,
    low REAL NOT NULL, close REAL NOT NULL, volume REAL NOT NULL,
    history_only INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (symbol, closed_at_utc), CHECK(closed_at_utc <= captured_at_utc)
);

CREATE TABLE IF NOT EXISTS market_backfill_retry (
    symbol TEXT NOT NULL, from_utc TEXT NOT NULL, until_utc TEXT NOT NULL,
    PRIMARY KEY (symbol, from_utc, until_utc)
);

CREATE TABLE IF NOT EXISTS news (
    symbol TEXT NOT NULL, captured_at_utc TEXT NOT NULL, source TEXT NOT NULL,
    category TEXT NOT NULL, headline TEXT NOT NULL, sentiment_hint REAL NOT NULL,
    url TEXT NOT NULL, published_at_utc TEXT NOT NULL, headline_key TEXT NOT NULL,
    PRIMARY KEY (symbol, url), UNIQUE (symbol, headline_key),
    CHECK(published_at_utc <= captured_at_utc)
);
CREATE INDEX IF NOT EXISTS idx_news_symbol_published ON news(symbol, published_at_utc DESC);

CREATE TABLE IF NOT EXISTS corporate_events (
    {EVENT_COLUMNS},
    PRIMARY KEY(symbol, event_key, captured_at_utc),
    CHECK(published_at_utc <= captured_at_utc)
);
CREATE INDEX IF NOT EXISTS idx_corporate_events_time ON corporate_events(symbol, event_kind, published_at_utc DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_corporate_events_filing ON corporate_events(symbol, event_key)
    WHERE event_kind = 'official_sec';
CREATE VIEW IF NOT EXISTS corporate_event_timeline AS
    SELECT {", ".join(EVENT_FIELDS)} FROM corporate_events
    UNION ALL
    SELECT symbol, url, 'media_news', '', headline, headline, source, url,
           published_at_utc, published_at_utc, captured_at_utc, 'reported', '{{"published_precision":"second"}}' FROM news;

CREATE TABLE IF NOT EXISTS forecast_details (
    forecast_id INTEGER PRIMARY KEY REFERENCES forecasts(id),
    symbol TEXT NOT NULL, model TEXT NOT NULL, horizon TEXT NOT NULL,
    reference_at_utc TEXT NOT NULL, evidence_at_utc TEXT NOT NULL, due_at_utc TEXT NOT NULL,
    flat_band_pct REAL NOT NULL, return_low_pct REAL NOT NULL, return_high_pct REAL NOT NULL,
    evidence_json TEXT NOT NULL,
    interval_coverage REAL,
    role_weights_json TEXT,
    raw_probabilities_json TEXT,
    temperature REAL,
    temperature_fitted_at_utc TEXT,
    UNIQUE (symbol, model, horizon, reference_at_utc)
);
CREATE INDEX IF NOT EXISTS idx_forecast_details_due ON forecast_details(due_at_utc);
CREATE INDEX IF NOT EXISTS idx_forecast_details_model_horizon ON forecast_details(model, horizon);
CREATE TABLE IF NOT EXISTS dataset (mode TEXT PRIMARY KEY CHECK(mode IN ('live', 'sample')));

CREATE TABLE IF NOT EXISTS event_briefs (
    id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, cutoff_at_utc TEXT NOT NULL, generated_at_utc TEXT NOT NULL,
    brief_json TEXT NOT NULL, evidence_json TEXT NOT NULL, CHECK(cutoff_at_utc <= generated_at_utc)
);
CREATE INDEX IF NOT EXISTS idx_event_briefs_latest ON event_briefs(symbol, cutoff_at_utc DESC, id DESC);

CREATE TABLE IF NOT EXISTS paper_epochs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at_utc TEXT NOT NULL,
    initial_cash_usd REAL NOT NULL CHECK(initial_cash_usd > 0),
    benchmark TEXT NOT NULL,
    basket_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_accounts (
    epoch_id INTEGER NOT NULL REFERENCES paper_epochs(id),
    model TEXT NOT NULL,
    account_json TEXT NOT NULL,
    PRIMARY KEY (epoch_id, model)
);
CREATE TABLE IF NOT EXISTS paper_fills (
    epoch_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    forecast_id INTEGER NOT NULL REFERENCES forecasts(id),
    at_utc TEXT NOT NULL,
    fill_json TEXT NOT NULL,
    PRIMARY KEY (epoch_id, model, forecast_id),
    FOREIGN KEY (epoch_id, model) REFERENCES paper_accounts(epoch_id, model)
);
CREATE INDEX IF NOT EXISTS idx_paper_fills_time ON paper_fills(epoch_id, model, at_utc DESC);
"""

FORECAST_SELECT = """SELECT f.*, d.model, d.horizon, d.reference_at_utc, d.evidence_at_utc,
    d.due_at_utc, d.flat_band_pct, d.return_low_pct, d.return_high_pct, d.evidence_json, d.interval_coverage,
    d.role_weights_json, d.raw_probabilities_json, d.temperature, d.temperature_fitted_at_utc
    FROM forecasts f LEFT JOIN forecast_details d ON d.forecast_id = f.id"""

TRAINING_SCOPE = """ FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
    WHERE d.model = ? AND d.horizon = ? AND f.realized_outcome IS NOT NULL
      AND f.settled_at_utc < ? AND d.due_at_utc <= f.settled_at_utc AND f.forecast_at_utc < f.settled_at_utc"""


class PaperEpochConflict(ValueError):
    pass


class ForecastStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn, conn:
            if conn.execute("PRAGMA application_id").fetchone()[0] != 0:
                raise ValueError("The forecast ledger requires its own SQLite file.")
            conn.executescript(SCHEMA_SQL)
            conn.execute("BEGIN IMMEDIATE")
            for table, column, kind in (
                ("forecasts", "settled_at_utc", "TEXT"),
                ("forecast_details", "interval_coverage", "REAL"),
                ("forecast_details", "role_weights_json", "TEXT"),
                ("forecast_details", "raw_probabilities_json", "TEXT"),
                ("forecast_details", "temperature", "REAL"),
                ("forecast_details", "temperature_fitted_at_utc", "TEXT"),
                ("market_bars", "history_only", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if not any(row["name"] == column for row in conn.execute(f"PRAGMA table_info({table})")):
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")

    def protect_dataset(self, sample: bool) -> None:
        mode = "sample" if sample else "live"
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT mode FROM dataset").fetchone()
            if existing is not None and existing["mode"] != mode:
                raise ValueError("Sample and live data require separate SQLite files")
            if existing is None:
                if sample and any(conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                                  for table in ("forecasts", "market_bars", "news", "corporate_events")):
                    raise ValueError("Sample mode requires an empty or an existing sample database")
                conn.execute("INSERT INTO dataset(mode) VALUES (?)", (mode,))

    def save_bars(self, bars: list[MarketBar]) -> None:
        with closing(self._connect()) as conn, conn:
            self._insert_bars(conn, bars)

    @staticmethod
    def _insert_bars(conn: sqlite3.Connection, bars: list[MarketBar]) -> None:
        conn.executemany("""INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                         ON CONFLICT(symbol, closed_at_utc) DO NOTHING""", map(astuple, bars))

    def save_market_collection(self, bars: list[MarketBar], retries: dict[str, list[tuple[str, str]]]) -> None:
        """Publish a single price batch and its outstanding recovery ranges atomically."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._insert_bars(conn, bars)
            for symbol, windows in retries.items():
                conn.execute("DELETE FROM market_backfill_retry WHERE symbol = ?", (symbol,))
                conn.executemany("INSERT INTO market_backfill_retry VALUES (?, ?, ?)",
                                 ((symbol, start, end) for start, end in windows))

    def latest_bar_close(self, symbol: str, as_of: str) -> str | None:
        with closing(self._connect()) as conn:
            return conn.execute("""SELECT MAX(closed_at_utc) FROM market_bars WHERE symbol = ?
                                   AND closed_at_utc <= ? AND captured_at_utc <= ?""", (symbol, as_of, as_of)).fetchone()[0]

    def market_retries(self, symbol: str) -> list[tuple[str, str]]:
        with closing(self._connect()) as conn:
            return [tuple(row) for row in conn.execute(
                "SELECT from_utc, until_utc FROM market_backfill_retry WHERE symbol = ? ORDER BY from_utc", (symbol,))]

    def missing_due_closes(self, symbol: str, since: str, as_of: str) -> list[str]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """SELECT DISTINCT d.due_at_utc FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
                   LEFT JOIN market_bars b ON b.symbol = d.symbol AND b.closed_at_utc = d.due_at_utc
                   WHERE d.symbol = ? AND d.due_at_utc BETWEEN ? AND ? AND f.forecast_at_utc <= ?
                     AND f.realized_outcome IS NULL AND b.symbol IS NULL ORDER BY d.due_at_utc""",
                (symbol, since, as_of, as_of),
            )
            return [row[0] for row in rows]

    def bars(self, symbol: str, as_of: str, limit: int = 200) -> list[MarketBar]:
        with closing(self._connect()) as conn:
            rows = conn.execute("""SELECT * FROM market_bars WHERE symbol = ? AND closed_at_utc <= ?
                                   AND captured_at_utc <= ? ORDER BY closed_at_utc DESC LIMIT ?""",
                                (symbol, as_of, as_of, limit)).fetchall()
        return [MarketBar(**dict(row)) for row in reversed(rows)]

    def bars_between(self, symbol: str, since: str, as_of: str) -> list[MarketBar]:
        with closing(self._connect()) as conn:
            rows = conn.execute("""SELECT * FROM market_bars WHERE symbol = ? AND closed_at_utc BETWEEN ? AND ?
                                   AND captured_at_utc <= ? ORDER BY closed_at_utc""", (symbol, since, as_of, as_of))
            return [MarketBar(**row) for row in rows]

    def save_news(self, articles: list[EvidenceItem]) -> int:
        with closing(self._connect()) as conn, conn:
            insert = conn.executemany("""INSERT INTO news VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                        ON CONFLICT DO NOTHING""",
                                      ((item.symbol, item.captured_at_utc, item.source, item.category, item.headline,
                                        item.sentiment_hint, item.url, item.published_at_utc,
                                        " ".join(item.headline.casefold().split())) for item in articles))
            return insert.rowcount

    def news(self, symbol: str, as_of: str, since: str, limit: int = 20) -> list[EvidenceItem]:
        with closing(self._connect()) as conn:
            rows = conn.execute("""SELECT symbol, captured_at_utc, source, category, headline, sentiment_hint,
                                   url, published_at_utc FROM news WHERE symbol = ? AND captured_at_utc <= ?
                                   AND published_at_utc BETWEEN ? AND ? ORDER BY published_at_utc DESC, url LIMIT ?""",
                                (symbol, as_of, since, as_of, limit)).fetchall()
        return [EvidenceItem(**dict(row)) for row in rows]

    def save_events(self, events: list[CorporateEvent]) -> int:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            added = 0
            for event in sorted(events, key=lambda item: item.captured_at_utc):
                if event.event_kind == "scheduled_earnings":
                    latest = conn.execute("""SELECT event_key FROM corporate_events WHERE symbol = ?
                        AND event_kind = 'scheduled_earnings' AND captured_at_utc <= ?
                        ORDER BY captured_at_utc DESC LIMIT 1""", (event.symbol, event.captured_at_utc)).fetchone()
                    if latest is not None and latest["event_key"] == event.event_key:
                        continue
                added += conn.execute(
                    f"INSERT INTO corporate_events VALUES ({','.join('?' for _ in EVENT_FIELDS)}) ON CONFLICT DO NOTHING",
                    astuple(event)).rowcount
            return added

    def official_events(self, symbol: str, since: str, as_of: str, *, limit: int = -1) -> list[CorporateEvent]:
        with closing(self._connect()) as conn:
            rows = conn.execute("""SELECT * FROM corporate_events WHERE symbol = ? AND event_kind = 'official_sec'
                AND published_at_utc BETWEEN ? AND ? AND captured_at_utc <= ?
                ORDER BY published_at_utc DESC, event_key LIMIT ?""", (symbol, since, as_of, as_of, limit)).fetchall()
        return [CorporateEvent(**row) for row in rows]

    def upcoming_earnings(self, symbol: str, as_of: str, *, days: int = 30) -> CorporateEvent | None:
        with closing(self._connect()) as conn:
            row = conn.execute("""SELECT * FROM corporate_events WHERE symbol = ? AND event_kind = 'scheduled_earnings'
                AND published_at_utc <= ? AND captured_at_utc <= ? ORDER BY captured_at_utc DESC LIMIT 1""",
                               (symbol, as_of, as_of)).fetchone()
        if row is None:
            return None
        event = CorporateEvent(**row)
        today = datetime.fromisoformat(as_of).astimezone(NEW_YORK).date()
        first = datetime.fromisoformat(event.occurred_at_utc).astimezone(NEW_YORK).date()
        last = datetime.fromisoformat(event.metadata["last_et_date"]).date()
        return event if last >= today and first <= today + timedelta(days=days) else None

    def save_event_brief(self, symbol: str, cutoff: str, generated: str, brief: EventBrief,
                         evidence: tuple[BriefEvidence, ...]) -> None:
        frozen = freeze_evidence(evidence, cutoff)
        brief.check_evidence(frozen)
        with closing(self._connect()) as conn, conn:
            conn.execute("""INSERT INTO event_briefs
                            (symbol, cutoff_at_utc, generated_at_utc, brief_json, evidence_json)
                            VALUES (?, ?, ?, ?, ?)""",
                         (symbol, cutoff, generated, brief.model_dump_json(),
                          json.dumps([asdict(item) for item in frozen])))

    def latest_event_brief(self, symbol: str, as_of: str) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute("""SELECT cutoff_at_utc, generated_at_utc, brief_json, evidence_json
                                  FROM event_briefs WHERE symbol = ? AND cutoff_at_utc <= ? AND generated_at_utc <= ?
                                  ORDER BY cutoff_at_utc DESC, generated_at_utc DESC, id DESC LIMIT 1""",
                               (symbol, as_of, as_of)).fetchone()
        if row is None:
            return None
        brief = EventBrief.model_validate_json(row["brief_json"])
        cited = {item["evidence_id"]: item for item in json.loads(row["evidence_json"])}
        return {**brief.model_dump(), "cutoff_at_utc": row["cutoff_at_utc"], "generated_at_utc": row["generated_at_utc"],
                "citations": [cited[evidence_id] for evidence_id in brief.cited_ids]}

    def save_forecast(self, forecast: HourlyForecast) -> int:
        with closing(self._connect()) as conn, conn:
            return self._insert_forecast(conn, forecast)

    @staticmethod
    def _insert_forecast(conn: sqlite3.Connection, forecast: HourlyForecast) -> int:
        cur = conn.execute(
            """INSERT INTO forecasts (
                symbol, forecast_at_utc, horizon_hours, reference_price, prob_up, prob_flat, prob_down,
                expected_return_pct, paper_action, target_weight, summary_rationale, opinions_json,
                realized_price, realized_outcome, brier_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (forecast.symbol, forecast.forecast_at_utc, forecast.horizon_hours, forecast.reference_price,
             forecast.prob_up, forecast.prob_flat, forecast.prob_down, forecast.expected_return_pct,
             forecast.paper_action, 0.0 if forecast.paper_action == "PAPER_TRIM" else forecast.target_weight,
             forecast.summary_rationale,
             json.dumps([asdict(op) for op in forecast.opinions], ensure_ascii=False, allow_nan=False),
             forecast.realized_price, forecast.realized_outcome, forecast.brier_score),
        )
        forecast_id = int(cur.lastrowid or 0)
        details = forecast.details
        if details is not None:
            conn.execute("""INSERT INTO forecast_details (forecast_id, symbol, model, horizon, reference_at_utc,
                          evidence_at_utc, due_at_utc, flat_band_pct, return_low_pct, return_high_pct,
                          evidence_json, interval_coverage, role_weights_json, raw_probabilities_json,
                          temperature, temperature_fitted_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                         (forecast_id, forecast.symbol, details.model, details.horizon, details.reference_at_utc,
                          details.evidence_at_utc, details.due_at_utc, details.flat_band_pct, details.return_low_pct,
                          details.return_high_pct, json.dumps([asdict(item) for item in details.evidence], ensure_ascii=False),
                          details.interval_coverage, json.dumps(details.role_weights, allow_nan=False),
                          json.dumps(details.raw_probabilities, allow_nan=False) if details.raw_probabilities is not None else None,
                          details.temperature, details.temperature_fitted_at_utc))
        return forecast_id

    def has_forecast(self, symbol: str, model: str, reference: str) -> bool:
        with closing(self._connect()) as conn:
            return self._has_forecast(conn, symbol, model, reference)

    @staticmethod
    def _has_forecast(conn: sqlite3.Connection, symbol: str, model: str, reference: str) -> bool:
        return conn.execute(
            """SELECT 1 FROM forecast_details WHERE symbol = ? AND model = ?
               AND reference_at_utc = ? AND horizon = '1h'""", (symbol, model, reference),
        ).fetchone() is not None

    def save_forecast_tick(self, forecasts: list[HourlyForecast]) -> bool:
        first = forecasts[0]
        details = first.details
        if details is None:
            raise ValueError("Forecast details are required")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if self._has_forecast(conn, first.symbol, details.model, details.reference_at_utc):
                return False
            for forecast in forecasts:
                self._insert_forecast(conn, forecast)
        return True

    def list_recent(self, limit: int = 20) -> list[HourlyForecast]:
        with closing(self._connect()) as conn:
            rows = conn.execute(FORECAST_SELECT + " ORDER BY f.id DESC LIMIT ?", (limit,)).fetchall()
        return [self._read_forecast(row) for row in rows]

    def model_names(self) -> list[str]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT DISTINCT model FROM forecast_details ORDER BY model").fetchall()
        return list(dict.fromkeys(["rules", *(row["model"] for row in rows)]))

    def timeline(self, symbol: str, model: str, horizon: str, limit: int) -> list[HourlyForecast]:
        with closing(self._connect()) as conn:
            rows = conn.execute(FORECAST_SELECT + """ WHERE d.symbol = ? AND d.model = ? AND d.horizon = ?
                                ORDER BY d.reference_at_utc DESC LIMIT ?""", (symbol, model, horizon, limit)).fetchall()
        return [self._read_forecast(row) for row in reversed(rows)]

    def pending_symbols(self, as_of: str) -> list[str]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """SELECT DISTINCT d.symbol FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
                   WHERE d.due_at_utc <= ? AND f.realized_outcome IS NULL ORDER BY d.symbol""", (as_of,),
            ).fetchall()
        return [row["symbol"] for row in rows]

    def grade_candidates(self, as_of: str) -> list[sqlite3.Row]:
        with closing(self._connect()) as conn:
            return conn.execute(
                """SELECT f.id, f.reference_price, f.prob_up, f.prob_flat, f.prob_down, d.flat_band_pct, b.close
                   FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
                   JOIN market_bars b ON b.symbol = d.symbol AND b.closed_at_utc = d.due_at_utc
                   WHERE d.due_at_utc <= ? AND b.captured_at_utc <= ? AND f.realized_outcome IS NULL""",
                (as_of, as_of),
            ).fetchall()

    def settle(self, grades: list[tuple[float, str, float, int]], as_of: str) -> int:
        with closing(self._connect()) as conn, conn:
            cursor = conn.executemany(
                """UPDATE forecasts SET realized_price = ?, realized_outcome = ?, brier_score = ?, settled_at_utc = ?
                   WHERE id = ? AND realized_outcome IS NULL""",
                ((price, outcome, score, as_of, forecast_id) for price, outcome, score, forecast_id in grades),
            )
            return cursor.rowcount

    def settled_outcomes(self, symbol: str, horizon: str, cutoff: str) -> list[OutcomeBucket]:
        """Use one graded rules outcome per contract. Older rows use the target bar's first receipt."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """SELECT f.realized_outcome FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
                   JOIN market_bars b ON b.symbol = d.symbol AND b.closed_at_utc = d.due_at_utc
                   WHERE d.symbol = ? AND d.horizon = ? AND d.model = 'rules' AND f.realized_outcome IS NOT NULL
                     AND f.forecast_at_utc <= ? AND b.captured_at_utc <= ?
                     AND COALESCE(f.settled_at_utc, b.captured_at_utc) <= ?
                   ORDER BY d.reference_at_utc DESC LIMIT 100""", (symbol, horizon, cutoff, cutoff, cutoff),
            ).fetchall()
        return [row["realized_outcome"] for row in reversed(rows)]

    def score_rows(self) -> list[sqlite3.Row]:
        with closing(self._connect()) as conn:
            return conn.execute(
                """SELECT d.model, d.horizon, d.symbol, d.reference_at_utc, d.due_at_utc, d.flat_band_pct,
                          d.return_low_pct, d.return_high_pct, d.interval_coverage, f.reference_price, f.realized_price,
                          f.prob_up, f.prob_flat, f.prob_down, f.realized_outcome
                   FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
                   ORDER BY d.reference_at_utc, d.symbol, d.model, d.horizon""",
            ).fetchall()

    def role_history(self, model: str, horizon: str, cutoff: str,
                     limit: int) -> list[tuple[OutcomeBucket, list[AgentOpinion]]]:
        """Use only past grades of locally computed role probabilities."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT f.realized_outcome, f.opinions_json" + TRAINING_SCOPE +
                """ AND EXISTS (SELECT 1 FROM json_each(f.opinions_json) opinion
                                WHERE json_type(opinion.value, '$.drift_signal') IN ('real', 'integer'))
                    ORDER BY f.settled_at_utc DESC, d.reference_at_utc DESC, f.id DESC LIMIT ?""",
                (model, horizon, cutoff, limit),
            ).fetchall()
        return [(row["realized_outcome"], [AgentOpinion(**item) for item in json.loads(row["opinions_json"])])
                for row in reversed(rows)]

    def temperature_history(self, model: str, horizon: str, cutoff: str) -> list[tuple[ProbabilityVector, OutcomeBucket]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT d.raw_probabilities_json, f.realized_outcome" + TRAINING_SCOPE +
                " AND d.raw_probabilities_json IS NOT NULL ORDER BY f.id", (model, horizon, cutoff),
            ).fetchall()
        return [(tuple(json.loads(row["raw_probabilities_json"])), row["realized_outcome"]) for row in rows]

    @staticmethod
    def _paper_epoch(conn: sqlite3.Connection) -> PaperEpoch | None:
        row = conn.execute("SELECT * FROM paper_epochs ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return None
        return PaperEpoch(row["id"], row["started_at_utc"], row["initial_cash_usd"], row["benchmark"],
                          json.loads(row["basket_json"]))

    def open_paper_epoch(self, started_at: str, initial_cash: float, benchmark: str, basket: list[str],
                         *, replacing: int | None = None) -> PaperEpoch:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self._paper_epoch(conn)
            if current is not None and replacing is None:
                return current
            if replacing is not None and (current is None or current.id != replacing):
                raise PaperEpochConflict("The active paper account changed. Reload and try again.")
            cursor = conn.execute(
                "INSERT INTO paper_epochs(started_at_utc, initial_cash_usd, benchmark, basket_json) VALUES (?, ?, ?, ?)",
                (started_at, initial_cash, benchmark, json.dumps(basket)),
            )
            return PaperEpoch(cursor.lastrowid, started_at, initial_cash, benchmark, basket)

    def first_price_open(self, symbol: str) -> str | None:
        with closing(self._connect()) as conn:
            return conn.execute("SELECT MIN(opened_at_utc) FROM market_bars WHERE symbol = ?", (symbol,)).fetchone()[0]

    def paper_market_symbols(self) -> list[str]:
        """Continue valuing the epoch's basket and positions after watchlist changes."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            epoch = self._paper_epoch(conn)
            if epoch is None:
                return []
            symbols = {epoch.benchmark, *epoch.basket}
            for row in conn.execute("SELECT account_json FROM paper_accounts WHERE epoch_id = ?", (epoch.id,)):
                symbols.update(json.loads(row["account_json"])["positions"])
            return sorted(symbols)

    def advance_paper_epoch(self, epoch: PaperEpoch, as_of: str,
                            advance: Callable[[PaperEpoch, PaperAccount, list[MarketBar], list[PaperSignal]], list[PaperFill]],
                            ) -> dict[str, PaperAccount]:
        """Commit every account's bar checkpoint and blotter rows in one SQLite transaction."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            accounts = {row["model"]: PaperAccount.restore(json.loads(row["account_json"])) for row in conn.execute(
                "SELECT model, account_json FROM paper_accounts WHERE epoch_id = ? ORDER BY model", (epoch.id,))}
            current = self._paper_epoch(conn)
            if current is None or current.id != epoch.id:
                return accounts
            available_models = conn.execute(
                """SELECT DISTINCT d.model FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
                   WHERE d.horizon = '1h' AND f.forecast_at_utc <= ? ORDER BY d.model""", (as_of,))
            models = dict.fromkeys(["rules", *accounts, *(row["model"] for row in available_models
                                                         if row["model"] not in REFERENCE_MODELS)])
            new_models = set(models) - accounts.keys()
            for model in models:
                if model in new_models:
                    accounts[model] = PaperAccount.start(epoch)
            since = min(account.through or epoch.started_at_utc for account in accounts.values())
            signals = {model: [] for model in models}
            for row in conn.execute(
                """SELECT d.model, f.id AS forecast_id, f.symbol, f.forecast_at_utc AS issued_at_utc, d.due_at_utc,
                          CASE WHEN f.paper_action = 'PAPER_LONG' THEN f.target_weight ELSE 0.0 END AS target_weight
                   FROM forecast_details d JOIN forecasts f ON f.id = d.forecast_id
                   WHERE d.horizon = '1h' AND f.forecast_at_utc BETWEEN ? AND ? AND d.due_at_utc >= ?
                   ORDER BY f.forecast_at_utc, f.id""", (epoch.started_at_utc, as_of, since),
            ):
                if row["model"] in signals:
                    signals[row["model"]].append(PaperSignal(
                        row["forecast_id"], row["symbol"], row["issued_at_utc"], row["due_at_utc"], row["target_weight"]))
            symbols = {epoch.benchmark, *epoch.basket}
            for model, account in accounts.items():
                symbols.update(account.positions)
                symbols.update(signal.symbol for signal in signals[model])
            bars = []
            for symbol in sorted(symbols):
                bars.extend(MarketBar(**dict(row)) for row in conn.execute(
                    """SELECT * FROM market_bars WHERE symbol = ? AND closed_at_utc > ?
                       AND opened_at_utc >= ? AND closed_at_utc <= ? AND captured_at_utc <= ?""",
                    (symbol, since, epoch.started_at_utc, as_of, as_of),
                ))
            for model, account in accounts.items():
                previous = account.through
                fills = advance(epoch, account, bars, signals[model]) if bars else []
                if model in new_models or account.through != previous:
                    conn.execute("""INSERT INTO paper_accounts VALUES (?, ?, ?)
                                    ON CONFLICT(epoch_id, model) DO UPDATE SET account_json = excluded.account_json""",
                                 (epoch.id, model, json.dumps(asdict(account), allow_nan=False)))
                    conn.executemany("INSERT INTO paper_fills VALUES (?, ?, ?, ?, ?)",
                                     ((epoch.id, model, fill.forecast_id, fill.at, json.dumps(asdict(fill), allow_nan=False))
                                      for fill in fills))
            return {model: accounts[model] for model in models}

    def recent_paper_fills(self, epoch_id: int, model: str, limit: int = 100, *,
                           before: str = "9999") -> list[dict]:
        with closing(self._connect()) as conn:
            return [json.loads(row["fill_json"]) for row in conn.execute(
                """SELECT fill_json FROM paper_fills WHERE epoch_id = ? AND model = ?
                   AND at_utc < ? ORDER BY at_utc DESC, forecast_id DESC LIMIT ?""", (epoch_id, model, before, limit))]

    def paper_fill_forecast(self, forecast_id: int) -> HourlyForecast | None:
        with closing(self._connect()) as conn:
            row = conn.execute(FORECAST_SELECT + """ WHERE f.id = ?
                               AND EXISTS (SELECT 1 FROM paper_fills p WHERE p.forecast_id = f.id)""",
                               (forecast_id,)).fetchone()
            return self._read_forecast(row) if row is not None else None

    @staticmethod
    def _read_forecast(row: sqlite3.Row) -> HourlyForecast:
        details = None
        if row["model"] is not None:
            details = ForecastDetails(
                model=row["model"], horizon=row["horizon"], reference_at_utc=row["reference_at_utc"],
                evidence_at_utc=row["evidence_at_utc"], due_at_utc=row["due_at_utc"], flat_band_pct=row["flat_band_pct"],
                return_low_pct=row["return_low_pct"], return_high_pct=row["return_high_pct"],
                evidence=[EvidenceItem(**item) for item in json.loads(row["evidence_json"])],
                interval_coverage=row["interval_coverage"],
                role_weights=json.loads(row["role_weights_json"]) if row["role_weights_json"] else {},
                raw_probabilities=tuple(json.loads(row["raw_probabilities_json"])) if row["raw_probabilities_json"] else None,
                temperature=row["temperature"],
                temperature_fitted_at_utc=row["temperature_fitted_at_utc"],
            )
        return HourlyForecast(
            symbol=row["symbol"], forecast_at_utc=row["forecast_at_utc"], horizon_hours=row["horizon_hours"],
            reference_price=row["reference_price"], prob_up=row["prob_up"], prob_flat=row["prob_flat"],
            prob_down=row["prob_down"], expected_return_pct=row["expected_return_pct"],
            paper_action=row["paper_action"], target_weight=row["target_weight"], summary_rationale=row["summary_rationale"],
            opinions=[AgentOpinion(**item) for item in json.loads(row["opinions_json"])],
            realized_price=row["realized_price"], realized_outcome=row["realized_outcome"], brier_score=row["brier_score"],
            details=details,
        )
