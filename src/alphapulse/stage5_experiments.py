"""Point-in-time financial lexicon ablation on the phase 4 interval contract."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import __version__
from .engine import assert_paper_only
from .experiments import BLOCK, DEFAULT_RUN, HAR_FEATURES, HAR_RIDGE, RUN_3_DIGEST, _interval_losses, _prepare_rows, fold_rows
from .market_time import MarketCalendar, utc_text
from .replay import AVAILABILITY_LAG, CONTRACTS
from .replay_events import read_replay_events, visible_replay_events
from .replay_store import replay_experiment_inputs, save_replay_experiment
from .stage3_models import HARInterval
from .stage4 import EVENT_FEATURES, EVENT_FORMS, EventRow, _digest, _score_part, fit_log_har, log_har_features, sec_features
from .stage5 import BriefEvidence, CORE_WORDS, load_master_dictionary, score_text


MODELS = ("log_har_conformal", "log_har_plus_sec_events", "log_har_plus_lexicon")
LEXICON_FEATURES = ("uncertainty", "negative", "litigious")
RUN_3_PRICES = "2b1cca7f63de62cc0928225f620f048e1d8a07bf75b350e02a42c169ff995ff8"
RUN_3_EVENTS = "45784f71d54de4fab7e213306e9d71be2d1813bf5c5507bf4b406221247953bb"


@dataclass(frozen=True)
class LexiconRow(EventRow):
    lexicon: tuple[float, ...]
    text_available: bool


def lexicon_features(records, symbol, cutoff, after, dictionary=CORE_WORDS):
    # Historical filings use exact EDGAR acceptance. Other capture origins still require actual receipt.
    documents = [BriefEvidence.event(event) for event in visible_replay_events(records, symbol, after, cutoff)
                 if event.event_kind == "official_sec" and event.form_type in EVENT_FORMS
                 and event.metadata.get("published_precision") == "second"]
    score = score_text(" ".join(doc.text() for doc in documents), dictionary)
    return tuple(score.densities[key] for key in LEXICON_FEATURES), bool(score.token_count)


def _attach_features(index, records, dictionary):
    by_symbol = defaultdict(list)
    for event, origin in records:
        by_symbol[event.symbol].append((event, origin))
    references = sorted({datetime.fromisoformat(row["reference_at_utc"])
                         for contract in index.values() for _, row in contract.values()})
    sessions = MarketCalendar().sessions_between(references[0] - timedelta(days=20), references[-1])
    closes = [closed for _, closed in sessions]
    windows = {utc_text(value): tuple(utc_text(closes[i - n] + AVAILABILITY_LAG) for n in (1, 3, 5))
               for i, value in enumerate(closes) if i >= 5}
    cache = {}
    for contract in index.values():
        for key, (sample, row) in contract.items():
            reference, cutoff = row["reference_at_utc"], row["evidence_cutoff_utc"]
            event_key = sample.symbol, reference, cutoff
            if event_key not in cache:
                window = windows[reference]
                sec, event_day = sec_features(by_symbol[sample.symbol], sample.symbol, cutoff, window)
                lexicon, text_available = lexicon_features(by_symbol[sample.symbol], sample.symbol, cutoff,
                                                          window[-1], dictionary)
                cache[event_key] = dict(sec=sec, event_day=event_day, lexicon=lexicon, text_available=text_available)
            contract[key] = LexiconRow(**vars(sample), **cache[event_key]), row


def _lexicon_matrix(rows):
    return np.column_stack((log_har_features(rows), np.asarray([row.lexicon for row in rows])))


def _predict(training, evaluation):
    market = fit_log_har(training)
    sec = fit_log_har(training, with_events=True)
    target = np.asarray([row.observed for row in training])
    cap = market.scale_limit
    lexicon = HARInterval.fit(_lexicon_matrix(training), target, ridge=HAR_RIDGE, scale_limit=cap)
    models = dict(zip(MODELS, (market, sec, lexicon), strict=True))
    features = (log_har_features(evaluation), log_har_features(evaluation, with_events=True), _lexicon_matrix(evaluation))
    predictions = {name: fit.predict(matrix) for (name, fit), matrix in zip(models.items(), features, strict=True)}
    return predictions, {name: {**fit.report(), "training_scale_cap_pct": cap} for name, fit in models.items()}


def _report(rows, intervals):
    dates = sorted({row.day for row in rows})
    by_date = {day: i for i, day in enumerate(dates)}
    day_ids = np.asarray([by_date[row.day] for row in rows], dtype=int)
    events = np.asarray([row.event_day for row in rows], dtype=bool)
    text = np.asarray([row.text_available for row in rows], dtype=bool)
    any_hit = np.asarray([any(row.lexicon) for row in rows], dtype=bool)
    losses = {name: _interval_losses(rows, values) for name, values in intervals.items()}
    return {name: {
        "samples": int(mask.sum()), "due_days": len(set(day_ids[mask])),
        "event_coverage": float(events[mask].mean()) if mask.any() else None,
        "lexicon_text_missing_rate": float((~text[mask]).mean()) if mask.any() else None,
        "lexicon_feature_coverage": float(any_hit[mask].mean()) if mask.any() else None,
        "models": _score_part(losses, MODELS[:2], mask, day_ids, dates),
    } for name, mask in (("all", np.ones(len(rows), dtype=bool)), ("event_day", events),
                         ("non_event_day", ~events), ("text_available", text))}


def _run_contract(index, folds, symbols):
    validation_rows, validation_fits = [], []
    validation_predictions = defaultdict(list)
    for fold in folds["validation"]:
        train, evaluation = fold_rows(fold, index, symbols)
        predictions, fits = _predict(train, evaluation)
        validation_rows.extend(evaluation)
        for name, values in predictions.items():
            validation_predictions[name].append(values)
        validation_fits.append({"split_cutoff_utc": fold["split_cutoff_utc"], "models": fits})
    if not validation_rows or not folds["locked_test"]:
        raise ValueError("Phase 5 requires the frozen validation and locked-test folds.")
    train, locked_rows = fold_rows(folds["locked_test"], index, symbols)
    locked_predictions, locked_fit = _predict(train, locked_rows)
    report = {"validation": _report(validation_rows, {key: np.concatenate(value) for key, value in validation_predictions.items()}),
              "locked_test": _report(locked_rows, locked_predictions), "validation_fits": validation_fits,
              "locked_test_fit": locked_fit}
    return report, (locked_rows, locked_predictions)


def _common_locked(locked):
    common = sorted(set.intersection(*({row.day for row in rows} for rows, _ in locked.values())))
    reports, keys = {}, {}
    for contract, (rows, predictions) in locked.items():
        mask = np.asarray([row.day in common for row in rows])
        selected = [row for row, use in zip(rows, mask, strict=True) if use]
        keys[contract] = [(row.day, row.symbol, row.observed, row.sec, row.lexicon) for row in selected]
        reports[contract] = _report(selected, {name: values[mask] for name, values in predictions.items()})
    if keys[CONTRACTS[0]] != keys[CONTRACTS[1]]:
        raise ValueError("The common locked dates have different returns or text features.")
    return {"due_et_dates": [day.isoformat() for day in common], "by_contract": reports}


def run_stage5(path: Path, run_id: int = DEFAULT_RUN, dictionary_path: Path | None = None) -> dict:
    assert_paper_only()
    inventory, contracts, history, price_digest, records = replay_experiment_inputs(path, run_id, read_replay_events)
    digest = inventory["contracts_and_folds_sha256"]
    event_digest = _digest([(asdict(event), origin) for event, origin in records])
    if run_id == DEFAULT_RUN and (digest, price_digest, event_digest) != (RUN_3_DIGEST, RUN_3_PRICES, RUN_3_EVENTS):
        raise ValueError("Replay Run 3 inputs differ from the registered contracts, prices, or SEC snapshot.")
    dictionary = load_master_dictionary(dictionary_path) if dictionary_path else CORE_WORDS
    indexed = _prepare_rows(inventory, contracts, history)
    _attach_features(indexed, records, dictionary)
    symbols = sorted(inventory["target_symbols"])
    files = ("stage5_experiments.py", "stage5.py", "stage4.py", "experiments.py", "stage3_models.py",
             "replay_store.py", "replay.py", "replay_events.py", "events.py", "evaluation.py", "volatility.py", "market_time.py")
    source = Path(__file__).parent
    manifest = {
        "replay_run_id": run_id, "contracts_and_folds_sha256": digest, "price_vintages_sha256": price_digest,
        "event_vintages_sha256": event_digest, "sec_records": len(records), "symbols": symbols,
        "code_version": __version__, "numpy_version": np.__version__,
        "code_sha256": _digest({name: sha256((source / name).read_bytes()).hexdigest() for name in files}),
        "dictionary": {"kind": "starter_plus_master" if dictionary_path else "starter",
                       "word_sets_sha256": _digest({name: sorted(words) for name, words in dictionary.items()}),
                       "source_csv_sha256": sha256(dictionary_path.read_bytes()).hexdigest() if dictionary_path else None},
        "har_features": HAR_FEATURES, "sec_features": EVENT_FEATURES, "lexicon_features": LEXICON_FEATURES,
        "lexicon_window": "Five XNYS forecast cutoffs. Exact-time SEC titles, submission descriptions and item labels.",
        "event_availability": "Historical EDGAR acceptance is the availability proxy. No headlines or cloud outputs were fitted.",
        "missing_data": "No eligible text gives zero densities within verified SEC coverage. Missing text and nonzero features are reported separately.",
        "bootstrap": BLOCK, "event_definition": "At least one exact-time SEC filing since the previous forecast cutoff.",
    }
    manifest["experiment_id"] = "stage5-" + _digest(manifest)[:24]
    reports, locked = {}, {}
    for contract in CONTRACTS:
        reports[contract], locked[contract] = _run_contract(indexed[contract], inventory["folds"][contract], symbols)
    manifest["contracts"] = reports
    manifest["common_locked_test"] = _common_locked(locked)
    save_replay_experiment(path, manifest)
    return manifest
