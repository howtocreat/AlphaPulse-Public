"""Paired SEC event ablations on the frozen post-close contracts."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import __version__
from .engine import assert_paper_only
from .experiments import (
    BLOCK, DEFAULT_RUN, FEATURE_GROUPS, HAR_FEATURES, HAR_RIDGE, LABELS, LAMBDAS, RUN_3_DIGEST, Row,
    _interval_losses, _prepare_rows, _probability_scores, fold_rows,
)
from .market_time import MarketCalendar, utc_text
from .replay import AVAILABILITY_LAG, CONTRACTS
from .replay_events import read_replay_events, replay_event_window, visible_replay_events
from .replay_store import _encoded, replay_experiment_inputs, save_replay_experiment
from .stage3_models import HARInterval, OrderedLogit, empirical_interval, t4_intervals


EVENT_FEATURES = ("sec_earnings_8k_10q", "sec_filing_delay_or_major_8k", "recent_sec_count_5d")
EVENT_FORMS = {"8-K", "10-Q", "10-K", "NT 10-Q", "NT 10-K", "6-K"}
INTERVALS = ("existing_t4_unscaled", "t4_variance_matched", "log_har_conformal",
             "log_har_plus_sec_events", "rolling_empirical_quantile")
DIRECTION = ("b1_equity_only", "b1_plus_sec_events")


@dataclass(frozen=True)
class EventRow(Row):
    sec: tuple
    event_day: bool


def sec_features(records, symbol, cutoff, previous_cutoffs):
    """The 1/3/5-session windows end at the frozen cutoff, including the post-close grace period."""
    one, three, five = previous_cutoffs
    visible = [(event.published_at_utc, event.form_type, event.metadata.get("items", [])) for event in
               visible_replay_events(records, symbol, five, cutoff)
               if event.event_kind == "official_sec" and event.form_type in EVENT_FORMS
               and event.metadata.get("published_precision") == "second"]
    earnings = any(at > one and (form == "10-Q" or form == "8-K" and "2.02" in items)
                   for at, form, items in visible)
    delays = any(at > three and (form in ("NT 10-Q", "NT 10-K") or form == "8-K" and {"5.02", "8.01"}.intersection(items))
                 for at, form, items in visible)
    return (int(earnings), int(delays), len(visible)), any(at > one for at, _, _ in visible)


def _attach_events(index, records):
    by_symbol = defaultdict(list)
    for event, origin in records:
        by_symbol[event.symbol].append((event, origin))
    references = sorted({datetime.fromisoformat(row["reference_at_utc"])
                         for contract in index.values() for _, row in contract.values()})
    sessions = MarketCalendar().sessions_between(references[0] - timedelta(days=20), references[-1])
    closes = [closed for _, closed in sessions]
    windows = {value: tuple(utc_text(closes[i - n] + AVAILABILITY_LAG) for n in (1, 3, 5))
               for i, value in enumerate(closes) if i >= 5}
    cache = {}
    for contract in index.values():
        for key, (sample, row) in contract.items():
            reference, cutoff = row["reference_at_utc"], row["evidence_cutoff_utc"]
            event_key = sample.symbol, reference, cutoff
            if event_key not in cache:
                cache[event_key] = sec_features(by_symbol[sample.symbol], sample.symbol, cutoff,
                                                windows[datetime.fromisoformat(reference)])
            features, event_day = cache[event_key]
            contract[key] = EventRow(**vars(sample), sec=features, event_day=event_day), row


def log_har_features(rows, *, with_events=False):
    # The downside move magnitude uses the same log floor as the realized-volatility columns.
    logs = np.log(np.maximum(np.asarray([row.har for row in rows]), 0.05))
    return np.column_stack((logs, np.asarray([row.sec for row in rows]))) if with_events else logs


def fit_log_har(rows, *, with_events=False):
    returns = np.asarray([row.observed for row in rows])
    # Bound extrapolated scale using only the in-fold training returns, before residual calibration.
    cap = float(np.clip(2 * np.quantile(np.abs(returns), 0.99), 0.05, 100.0))
    return HARInterval.fit(log_har_features(rows, with_events=with_events), returns, ridge=HAR_RIDGE, scale_limit=cap)


def _equity(rows, with_events):
    size = len(FEATURE_GROUPS["b1_equity_only"])
    prices = np.asarray([row.equity[:size] for row in rows])
    return np.column_stack((prices, np.asarray([row.sec for row in rows]))) if with_events else prices


def _fit_probabilities(training, evaluation, penalty, *, with_events):
    model = OrderedLogit.fit(_equity(training, with_events), np.asarray([LABELS[row.outcome] for row in training]), penalty)
    return model.predict(_equity(evaluation, with_events))[:, ::-1], model.report()


def _predict_intervals(training, evaluation):
    baseline, matched = t4_intervals([row.sigma for row in evaluation])
    log_har, with_sec = fit_log_har(training), fit_log_har(training, with_events=True)
    empirical = empirical_interval([row.observed for row in training])
    arrays = (baseline, matched, log_har.predict(log_har_features(evaluation)),
              with_sec.predict(log_har_features(evaluation, with_events=True)),
              np.broadcast_to(empirical, baseline.shape))
    fits = {name: {**model.report(), "training_scale_cap_pct": model.scale_limit}
            for name, model in zip(INTERVALS[2:4], (log_har, with_sec), strict=True)}
    return dict(zip(INTERVALS, arrays, strict=True)), fits


@lru_cache(maxsize=8)
def _bootstrap_days(count):
    rng = np.random.default_rng(BLOCK["seed"])
    size = min(BLOCK["block_days"], count)
    blocks = (count + size - 1) // size
    starts = rng.integers(0, count - size + 1, size=(BLOCK["resamples"], blocks, 1))
    return (starts + np.arange(size)).reshape(BLOCK["resamples"], -1)[:, :count]


def _paired_delta(candidate, baseline, mask, day_ids, total_days):
    gaps = (np.asarray(candidate) - np.asarray(baseline))[mask]
    if not len(gaps):
        return {"mean_difference": None, "difference_ci_95": None}
    days = day_ids[mask]
    interval = None
    if len(set(days)) >= 2:
        counts = np.bincount(days, minlength=total_days)
        sums = np.bincount(days, weights=gaps, minlength=total_days)
        blocks = _bootstrap_days(total_days)
        denominators = counts[blocks].sum(axis=1)
        draws = sums[blocks].sum(axis=1)[denominators > 0] / denominators[denominators > 0]
        if len(draws):
            interval = np.quantile(draws, (0.025, 0.975)).tolist()
    return {"mean_difference": float(gaps.mean()), "difference_ci_95": interval}


def _score_part(losses, comparators, mask, day_ids, dates):
    return {name: {
        "scores": {metric: float(np.mean(np.asarray(series)[mask])) if mask.any() else None
                   for metric, series in values.items()},
        "paired_vs": {baseline: {
            metric: _paired_delta(series, losses[baseline][metric], mask, day_ids, len(dates))
            for metric, series in values.items()}
            for baseline in comparators if name != baseline},
    } for name, values in losses.items()}


def _report(rows, a, b):
    dates = sorted({row.day for row in rows})
    indices = {day: i for i, day in enumerate(dates)}
    day_ids = np.asarray([indices[row.day] for row in rows], dtype=int)
    events = np.asarray([row.event_day for row in rows], dtype=bool)
    losses_a = {name: _interval_losses(rows, prediction) for name, prediction in a.items()}
    losses_b = {name: _probability_scores(rows, prediction) for name, prediction in b.items()}
    event_missing = np.asarray([not np.isfinite(row.sec).all() for row in rows], dtype=bool)
    return {name: {
        "samples": int(mask.sum()), "due_days": len(set(day_ids[mask])),
        "event_coverage": float(events[mask].mean()) if mask.any() else None,
        "sec_feature_missing_rate": float(event_missing[mask].mean()) if mask.any() else None,
        "experiment_a_plus": _score_part(losses_a, (INTERVALS[0], INTERVALS[2]), mask, day_ids, dates),
        "experiment_b_plus": _score_part(losses_b, (DIRECTION[0],), mask, day_ids, dates),
    } for name, mask in (("all", np.ones(len(rows), dtype=bool)), ("event_day", events), ("non_event_day", ~events))}


def _run_contract(index, folds, symbols):
    validation = [fold_rows(fold, index, symbols) for fold in folds["validation"]]
    if not validation or not folds["locked_test"]:
        raise ValueError("Phase 4 requires the frozen validation and locked-test folds.")
    train, locked_rows = fold_rows(folds["locked_test"], index, symbols)
    validation_rows = [row for _, evaluation in validation for row in evaluation]
    baseline_by_penalty = {penalty: [_fit_probabilities(training, evaluation, penalty, with_events=False)
                                    for training, evaluation in validation] for penalty in LAMBDAS}
    scores = {str(penalty): float(np.mean(_probability_scores(
        validation_rows, np.concatenate([values for values, _ in fits]))["mean_brier"]))
        for penalty, fits in baseline_by_penalty.items()}
    penalty = min(LAMBDAS, key=lambda value: scores[str(value)])
    locked_a, locked_har = _predict_intervals(train, locked_rows)
    locked_b, locked_logit = {}, {}
    for name, with_events in zip(DIRECTION, (False, True), strict=True):
        locked_b[name], locked_logit[name] = _fit_probabilities(train, locked_rows, penalty, with_events=with_events)
    validation_a, validation_b = defaultdict(list), defaultdict(list)
    validation_fits = []
    for (training, evaluation), fold, (baseline, fit) in zip(
            validation, folds["validation"], baseline_by_penalty[penalty], strict=True):
        predictions, har = _predict_intervals(training, evaluation)
        with_sec, sec_fit = _fit_probabilities(training, evaluation, penalty, with_events=True)
        for name, values in predictions.items():
            validation_a[name].append(values)
        validation_b[DIRECTION[0]].append(baseline)
        validation_b[DIRECTION[1]].append(with_sec)
        validation_fits.append({"split_cutoff_utc": fold["split_cutoff_utc"], "har": har,
                                "logit": {DIRECTION[0]: fit, DIRECTION[1]: sec_fit}})
    return {
        "shared_b1_lambda": penalty, "b1_validation_brier_by_lambda": scores,
        "validation": _report(validation_rows, {key: np.concatenate(value) for key, value in validation_a.items()},
                              {key: np.concatenate(value) for key, value in validation_b.items()}),
        "locked_test": _report(locked_rows, locked_a, locked_b),
        "validation_fits": validation_fits, "locked_test_fit": {"har": locked_har, "logit": locked_logit},
    }, (locked_rows, locked_a, locked_b)


def _common_locked(locked):
    common = sorted(set.intersection(*({row.day for row in data[0]} for data in locked.values())))
    results, keys = {}, {}
    for contract, (rows, a, b) in locked.items():
        mask = np.asarray([row.day in common for row in rows], dtype=bool)
        selected = [row for row, include in zip(rows, mask) if include]
        keys[contract] = [(row.day, row.symbol, row.observed, row.sec, row.event_day) for row in selected]
        results[contract] = _report(selected, {name: values[mask] for name, values in a.items()},
                                    {name: values[mask] for name, values in b.items()})
    if len(locked) == 2 and keys[CONTRACTS[0]] != keys[CONTRACTS[1]]:
        raise ValueError("The common locked dates do not share the same paired returns and event features.")
    return {"due_et_dates": [day.isoformat() for day in common], "by_contract": results}


def _digest(value):
    return sha256(_encoded(value).encode()).hexdigest()


def run_stage4(path: Path, run_id: int = DEFAULT_RUN):
    assert_paper_only()
    inventory, contracts, history, price_digest, records = replay_experiment_inputs(path, run_id, read_replay_events)
    digest = inventory["contracts_and_folds_sha256"]
    if run_id == DEFAULT_RUN and digest != RUN_3_DIGEST:
        raise ValueError("Replay Run 3 does not match the registered frozen snapshot.")
    indexed = _prepare_rows(inventory, contracts, history)
    _attach_events(indexed, records)
    source = Path(__file__).parent
    files = ("stage4.py", "experiments.py", "stage3_models.py", "replay_store.py", "replay.py",
             "replay_events.py", "events.py", "evaluation.py", "volatility.py", "market_time.py")
    symbols = sorted(inventory["target_symbols"])
    start, end = replay_event_window(inventory)
    receipts = [event.captured_at_utc for event, _ in records]
    manifest = {
        "replay_run_id": run_id, "contracts_and_folds_sha256": digest, "price_vintages_sha256": price_digest,
        "event_vintages_sha256": _digest([(asdict(event), origin) for event, origin in records]),
        "code_version": __version__, "numpy_version": np.__version__,
        "code_sha256": _digest({name: sha256((source / name).read_bytes()).hexdigest() for name in files}),
        "symbols": symbols, "event_features": EVENT_FEATURES, "har_features": HAR_FEATURES, "bootstrap": BLOCK,
        "event_definition": "At least one exact-time SEC filing between the prior and current forecast cutoffs.",
        "event_availability": "EDGAR acceptance is the historical public-time proxy. Date-only filings are excluded.",
        "event_inventory": {"forms": dict(Counter(event.form_type for event, _ in records)),
                            "by_symbol": dict(Counter(event.symbol for event, _ in records)),
                            "from_et_date": start.isoformat(), "through_et_date": end.isoformat(),
                            "first_backfilled_at_utc": min(receipts, default=None),
                            "last_backfilled_at_utc": max(receipts, default=None),
                            "historical_live_ingest_delay_available": False,
                            "total": len(records), "date_precision_excluded": sum(
                                event.metadata.get("published_precision") != "second" for event, _ in records)},
        "direction_regularization": "Both models share the validation-selected equity-only penalty.",
    }
    manifest["experiment_id"] = "stage4-" + _digest(manifest)[:24]
    reports, locked = {}, {}
    for contract in CONTRACTS:
        reports[contract], locked[contract] = _run_contract(indexed[contract], inventory["folds"][contract], symbols)
    manifest["contracts"] = reports
    manifest["common_locked_test"] = _common_locked(locked)
    save_replay_experiment(path, manifest)
    return manifest
