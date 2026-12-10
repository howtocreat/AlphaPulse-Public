"""Phase 3 walk-forward experiments on frozen post-close replay contracts."""

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np

from . import __version__
from .engine import assert_paper_only
from .evaluation import (
    brier_score, day_block_bootstrap_ci, day_block_bootstrap_skill_ci, interval_80_metrics, log_loss,
    paired_day_errors, pinball_loss, ranked_probability_score,
)
from .market_time import MarketCalendar
from .replay import ADAPTIVE_CONTRACT, ADAPTIVE_HISTORY_SESSIONS, CONTRACTS, FIXED_CONTRACT, replay_hourly_sigma
from .replay_store import _encoded, save_stage3_experiment, stage3_inputs
from .stage3_models import HARInterval, OrderedLogit, empirical_interval, t4_intervals
from .volatility import _ewma_variance


DEFAULT_RUN = 3
RUN_3_DIGEST = "932c742e604834eac4d1cf8b52856e768cab9ab40d6fa0eb9aef0145b82b90f3"
BASELINES = ("uniform", "same_horizon_persistence", "post_close_climatology")
INTERVAL_MODELS = ("existing_t4_unscaled", "t4_variance_matched", "har_leverage_conformal",
                   "rolling_empirical_quantile")
INTERVAL_BASELINES = (INTERVAL_MODELS[0], INTERVAL_MODELS[3])
SECTORS = {"AAPL": "XLK", "MSFT": "XLK", "NVDA": "SMH", "META": "XLC", "TSLA": "XLY"}
HAR_FEATURES = ("rv_1d", "rv_5d", "rv_20d", "overnight_rv_5d", "intraday_rv_5d", "negative_return_1d")
FEATURE_GROUPS = {
    "b1_equity_only": ("return_1d", "return_5d", "rv_5d", "rv_20d", "volume_ratio_20d", "flat_band_pct"),
    "b2_plus_market_sector": ("spy_return_1d", "spy_return_5d", "excess_spy_1d", "excess_spy_5d",
                              "sector_return_1d", "sector_return_5d", "excess_sector_1d", "excess_sector_5d"),
    "b3_plus_overnight_intraday": ("overnight_gap", "intraday_return", "intraday_range", "volume_change_1d"),
}
LAMBDAS = (0.1, 1.0, 10.0, 50.0)
HAR_RIDGE = 1.0
SIGNAL_LEAD = 0.08
BLOCK = {"block_days": 5, "resamples": 1000, "seed": 160}
LABELS = {"DOWN": 0, "FLAT": 1, "UP": 2}


@dataclass(frozen=True)
class Row:
    day: date
    symbol: str
    observed: float
    outcome: str
    baselines: tuple
    equity: tuple
    har: tuple
    sigma: float
    daily_fallback: bool


def _returns(daily):
    return np.array([100 * (current.close * current.split_factor / previous.close - 1)
                     if current and previous else np.nan for previous, current in zip(daily, daily[1:])])


def _lagged_returns(daily, returns):
    last_five = returns[-5:]
    week = 100 * (np.prod(1 + last_five / 100) - 1) if len(last_five) == 5 else np.nan
    return returns[-1] if len(daily) >= 2 else np.nan, week


def _rms(values):
    available = values[np.isfinite(values)]
    return np.sqrt(np.mean(available ** 2)) if len(available) else np.nan


def point_in_time_features(history, symbol, contract, sessions, calendar, multipliers, *, cache=None):
    """Compute features from the exact reference session and cutoff-visible trailing prices."""
    cutoff = datetime.fromisoformat(contract["evidence_cutoff_utc"])
    reference = datetime.fromisoformat(contract["reference_at_utc"])
    due = datetime.fromisoformat(contract["due_at_utc"])
    index = sessions[reference]
    cache = {} if cache is None else cache
    key = (symbol, reference, cutoff, due)
    if key not in cache:
        equity, market, decomposed, har, sigma, fallback = _price_features(
            history, symbol, index, cutoff, due, calendar, multipliers)
        cache[key] = equity, market, decomposed, har, sigma, fallback
    equity, market, decomposed, har, sigma, fallback = cache[key]
    return (*equity, contract["flat_band_pct"], *market, *decomposed), har, sigma, fallback


def _price_features(history, symbol, sessions, cutoff, due, calendar, multipliers):
    closes = [close for _, close in sessions]

    def daily(ticker, length):
        return [history.visible(ticker, "1d", close, cutoff) for close in closes[-length:]]

    equity = daily(symbol, ADAPTIVE_HISTORY_SESSIONS)
    current = equity[-1]
    if current is None:
        raise ValueError(f"Missing point-in-time reference for {symbol} at {closes[-1]}.")
    returns = _returns(equity)
    ret1, ret5 = _lagged_returns(equity, returns)
    rv5, rv20 = _rms(returns[-5:]), _rms(returns[-20:])
    volumes = []
    split = current.split_factor
    for previous in reversed(equity[-21:-1]):
        volumes.append(previous.volume * split if previous else np.nan)
        if previous:
            split *= previous.split_factor
    valid_volumes = [value for value in volumes if np.isfinite(value)]
    ratio = current.volume / fmean(valid_volumes) if valid_volumes and sum(valid_volumes) > 0 else np.nan
    volume_change = current.volume / volumes[0] - 1 if volumes and volumes[0] > 0 else np.nan
    market_rows, sector_rows = daily("SPY", 6), daily(SECTORS.get(symbol), 6)
    spy1, spy5 = _lagged_returns(market_rows, _returns(market_rows))
    sector1, sector5 = _lagged_returns(sector_rows, _returns(sector_rows))
    previous = equity[-2] if len(equity) >= 2 else None
    gap = 100 * (current.open * current.split_factor / previous.close - 1) if previous else np.nan
    intraday = 100 * (current.close / current.open - 1)
    amplitude = 100 * (current.high - current.low) / current.open
    gap_window = equity[-6:]
    overnight_moves = np.array([100 * (row.open * row.split_factor / prior.close - 1)
                               if row and prior else np.nan for prior, row in zip(gap_window, gap_window[1:])])
    intraday_moves = np.array([100 * (row.close / row.open - 1) if row else np.nan for row in equity[-5:]])
    har = (abs(ret1), rv5, rv20, _rms(overnight_moves), _rms(intraday_moves), np.maximum(-ret1, 0))
    sigma = replay_hourly_sigma(history, symbol, calendar, sessions, equity, cutoff, due, multipliers)
    fallback = sigma is None
    if fallback:
        ratios = [np.log1p(value / 100) for value in returns[-20:] if np.isfinite(value)]
        sigma = 100 * np.sqrt(_ewma_variance(ratios or [np.log(current.close / current.open)]))
    return ((ret1, ret5, rv5, rv20, ratio),
            (spy1, spy5, ret1 - spy1, ret5 - spy5, sector1, sector5, ret1 - sector1, ret5 - sector5),
            (gap, intraday, amplitude, volume_change), har, float(sigma), fallback)


def _prepare_rows(inventory, contracts, history):
    symbols = set(inventory["target_symbols"])
    relevant = [row for row in contracts if row["symbol"] in symbols]
    if not relevant:
        raise ValueError("The replay run has no frozen watchlist contracts.")
    calendar = MarketCalendar()
    closes = sorted({stamp for _, interval, stamp in history.versions if interval == "1d"})
    sessions = calendar.sessions_between(closes[0], closes[-1])
    history_at = {close: sessions[max(0, i + 1 - ADAPTIVE_HISTORY_SESSIONS):i + 1]
                  for i, (_, close) in enumerate(sessions)}
    indexed = {contract: {} for contract in CONTRACTS}
    cache = {}
    for row in relevant:
        symbol, day = row["symbol"], date.fromisoformat(row["due_et_date"])
        features, har, sigma, fallback = point_in_time_features(
            history, symbol, row, history_at, calendar, inventory["intraday_variance_multipliers"], cache=cache)
        if row["contract"] == ADAPTIVE_CONTRACT and fallback:
            raise ValueError("A frozen adaptive contract no longer has its complete hourly price input.")
        sample = Row(day, symbol, row["realized_return_pct"], row["outcome"],
                     (row["uniform"], row["persistence"], row["climatology"]), features, har, sigma, fallback)
        indexed[row["contract"]][day.isoformat(), symbol] = (sample, row)
    return indexed


def fold_rows(fold, index, symbols):
    train_days = fold["train_due_et_dates"]
    eval_days = fold["evaluation_due_et_dates"]
    if not train_days or not eval_days or max(train_days) >= min(eval_days):
        raise ValueError("A phase 3 fold needs nonempty, ordered, disjoint training and evaluation days.")
    try:
        training = [index[day, symbol] for day in train_days for symbol in symbols]
        evaluation = [index[day, symbol] for day in eval_days for symbol in symbols]
    except KeyError as error:
        raise ValueError(f"A frozen fold is missing a paired contract: {error}.") from error
    cutoff = datetime.fromisoformat(fold["split_cutoff_utc"])
    if (any(max(datetime.fromisoformat(row["label_available_at_utc"]), datetime.fromisoformat(row["due_at_utc"]))
            > cutoff for _, row in training)
            or any(datetime.fromisoformat(row["evidence_cutoff_utc"]) < cutoff for _, row in evaluation)):
        raise ValueError("The fold contains an unavailable training label or an invalid evaluation cutoff.")
    return [sample for sample, _ in training], [sample for sample, _ in evaluation]


def fit_intervals(train):
    target = np.array([row.observed for row in train])
    har = HARInterval.fit(np.array([row.har for row in train]), target, ridge=HAR_RIDGE)
    empirical = empirical_interval(target)
    return har, empirical


def _predict_intervals(fitted, evaluation):
    har, empirical = fitted
    existing, matched = t4_intervals([row.sigma for row in evaluation])
    values = (existing, matched, har.predict(np.array([row.har for row in evaluation])),
              np.broadcast_to(empirical, existing.shape))
    return dict(zip(INTERVAL_MODELS, values))


def _feature_count(group):
    names = []
    for key, additions in FEATURE_GROUPS.items():
        names.extend(additions)
        if key == group:
            return len(names)
    raise KeyError(group)


def fit_ordered(train, group, penalty):
    x = np.array([row.equity[:_feature_count(group)] for row in train])
    return OrderedLogit.fit(x, np.array([LABELS[row.outcome] for row in train]), penalty)


def _ordered_predictions(model, evaluation, group):
    x = np.array([row.equity[:_feature_count(group)] for row in evaluation])
    return model.predict(x)[:, ::-1]  # Evaluation uses ledger order Up, Flat, Down.


def _span(rows):
    days = sorted({row.day for row in rows})
    return {"due_days": len(days), "first_et_date": days[0].isoformat() if days else None,
            "last_et_date": days[-1].isoformat() if days else None}


def _paired(rows, candidate, baseline, *, skill=False):
    pairs = [(row.day, float(model), float(reference))
             for row, model, reference in zip(rows, candidate, baseline, strict=True)]
    by_day = paired_day_errors(pairs)
    report = {"mean_difference": fmean(by_day.values()) if by_day else None,
              "difference_ci_95": day_block_bootstrap_ci(by_day, **BLOCK)}
    if skill:
        baseline_mean = fmean(baseline) if len(baseline) else 0
        report.update(skill=1 - fmean(candidate) / baseline_mean if baseline_mean else None,
                      skill_ci_95=day_block_bootstrap_skill_ci(pairs, **BLOCK))
    return report


def _interval_summary(rows, intervals):
    actual = [row.observed for row in rows]

    def summarize(indices):
        paired_rows = [rows[i] for i in indices]
        return {**_span(paired_rows), **interval_80_metrics([(actual[i], *map(float, intervals[i]))
                                                           for i in indices])}

    return {**summarize(range(len(rows))), "daily_ewma_fallback_samples": sum(row.daily_fallback for row in rows),
            "by_symbol": {symbol: summarize([i for i, row in enumerate(rows) if row.symbol == symbol])
                          for symbol in sorted({row.symbol for row in rows})}}


def _interval_losses(rows, intervals):
    columns = {"coverage_80": [], "mean_width_pct": [], "mean_pinball_low": [], "mean_pinball_high": [],
               "mean_pinball_total": []}
    for row, (lower, upper) in zip(rows, intervals, strict=True):
        low = pinball_loss(float(lower), row.observed, 0.1)
        high = pinball_loss(float(upper), row.observed, 0.9)
        values = (float(lower <= row.observed <= upper), float(upper - lower), low, high, (low + high) / 2)
        for column, value in zip(columns.values(), values):
            column.append(value)
    return columns


def _report_a(rows, predictions):
    losses = {name: _interval_losses(rows, values) for name, values in predictions.items()}
    report = {}
    for name, values in predictions.items():
        comparisons = {base: {metric: _paired(rows, series, losses[base][metric])
                              for metric, series in losses[name].items()} for base in INTERVAL_BASELINES}
        report[name] = {**_interval_summary(rows, values), "paired_vs": comparisons}
    return report


SCORES = {"mean_brier": brier_score, "mean_rps": ranked_probability_score, "mean_log_loss": log_loss}


def _probability_scores(rows, probabilities):
    return {metric: [scorer(tuple(map(float, vector)), row.outcome)
                     for row, vector in zip(rows, probabilities, strict=True)] for metric, scorer in SCORES.items()}


def _probability_summary(rows, probabilities, scores):
    if len(rows):
        ordered = np.sort(probabilities, axis=1)
        strong = list(np.flatnonzero(ordered[:, 2] - ordered[:, 1] >= SIGNAL_LEAD - 1e-12))
    else:
        strong = []

    def summary(indices):
        return {**_span([rows[i] for i in indices]), "samples": len(indices),
                **{metric: fmean(values[i] for i in indices) if len(indices) else None
                   for metric, values in scores.items()}}

    def with_signal(indices, flagged):
        return {**summary(indices), "signal_coverage": len(flagged) / len(indices) if len(indices) else None,
                "strong_signal": summary(flagged)}

    by_symbol = {}
    for symbol in sorted({row.symbol for row in rows}):
        indices = [i for i, row in enumerate(rows) if row.symbol == symbol]
        by_symbol[symbol] = with_signal(indices, [i for i in strong if rows[i].symbol == symbol])
    return {**with_signal(range(len(rows)), strong), "by_symbol": by_symbol}, strong


def _report_b(rows, predictions):
    probabilities = {**predictions, **{name: np.asarray([row.baselines[i] for row in rows]).reshape(-1, 3)
                                      for i, name in enumerate(BASELINES)}}
    scores = {name: _probability_scores(rows, vectors) for name, vectors in probabilities.items()}
    report = {}
    for name, vectors in probabilities.items():
        summary, strong = _probability_summary(rows, vectors, scores[name])
        if name in predictions:
            summary["paired_vs"] = {
                base: {metric: _paired(rows, values, scores[base][metric], skill=True)
                       for metric, values in scores[name].items()} for base in BASELINES}
            summary["strong_signal"]["matched_baselines"] = {
                base: {metric: fmean(values[i] for i in strong) if strong else None
                       for metric, values in scores[base].items()} for base in BASELINES}
        report[name] = summary
    return report


def _append_predictions(container, values):
    for name, predictions in values.items():
        container[name].extend(predictions)


def _significant(report_a, report_b):
    a = {}
    for name, summary in report_a.items():
        intervals = [metrics["mean_pinball_total"]["difference_ci_95"] for metrics in summary["paired_vs"].values()]
        a[name] = all(interval is not None and interval[1] < 0 for interval in intervals)
    b = {}
    for name in FEATURE_GROUPS:
        intervals = [metrics["mean_brier"]["skill_ci_95"] for metrics in report_b[name]["paired_vs"].values()]
        b[name] = all(interval is not None and interval[0] > 0 for interval in intervals)
    return {"a_significant_vs_both": a, "b_significant_vs_all_three": b}


def run_contract(index, folds, symbols):
    if not folds["validation"] or not folds["locked_test"]:
        raise ValueError("The replay needs validation and locked-test folds for phase 3.")
    val_rows = []
    val_a = {name: [] for name in INTERVAL_MODELS}
    val_grid = {name: {penalty: [] for penalty in LAMBDAS} for name in FEATURE_GROUPS}
    fits = []
    for fold in folds["validation"]:
        train, validation = fold_rows(fold, index, symbols)
        intervals = fit_intervals(train)
        val_rows.extend(validation)
        _append_predictions(val_a, _predict_intervals(intervals, validation))
        models = {name: {penalty: fit_ordered(train, name, penalty) for penalty in LAMBDAS}
                  for name in FEATURE_GROUPS}
        for name, candidates in models.items():
            for penalty, model in candidates.items():
                val_grid[name][penalty].extend(_ordered_predictions(model, validation, name))
        fits.append((fold, intervals, models))

    grid_scores = {name: {penalty: fmean(_probability_scores(val_rows, values)["mean_brier"])
                          for penalty, values in candidates.items()} for name, candidates in val_grid.items()}
    selected = {name: min(LAMBDAS, key=scores.get) for name, scores in grid_scores.items()}
    val_b = {name: val_grid[name][penalty] for name, penalty in selected.items()}
    validation_a, validation_b = _report_a(val_rows, val_a), _report_b(val_rows, val_b)

    fold = folds["locked_test"]
    train, locked_rows = fold_rows(fold, index, symbols)
    intervals = fit_intervals(train)
    models = {name: fit_ordered(train, name, penalty) for name, penalty in selected.items()}
    locked_a = _predict_intervals(intervals, locked_rows)
    locked_b = {name: _ordered_predictions(model, locked_rows, name) for name, model in models.items()}
    test_a, test_b = _report_a(locked_rows, locked_a), _report_b(locked_rows, locked_b)

    def fit_record(fold, intervals, models):
        har, empirical = intervals
        return {"split_cutoff_utc": fold["split_cutoff_utc"], "training_due_days": len(fold["train_due_et_dates"]),
                "har": har.report(), "empirical_quantiles": empirical.tolist(),
                "ordered_logit": {name: model.report() for name, model in models.items()}}

    report = {
        "selected_lambda": selected, "validation_mean_brier_by_lambda": grid_scores,
        "validation_best_interval_model": min(INTERVAL_MODELS, key=lambda n: validation_a[n]["mean_pinball_total"]),
        "validation_best_feature_group": min(FEATURE_GROUPS, key=lambda n: validation_b[n]["mean_brier"]),
        "validation": {"experiment_a": validation_a, "experiment_b": validation_b},
        "locked_test": {"experiment_a": test_a, "experiment_b": test_b, **_significant(test_a, test_b)},
        "validation_fits": [fit_record(fold, intervals, {name: candidates[selected[name]]
                                                        for name, candidates in models.items()})
                            for fold, intervals, models in fits],
        "locked_test_fit": fit_record(fold, intervals, models),
    }
    return report, (locked_rows, locked_a, locked_b)


def _common_report(locked):
    days = sorted(set.intersection(*({row.day for row in values[0]} for values in locked.values())))
    reports, paired = {}, {}
    for contract, (rows, predictions_a, predictions_b) in locked.items():
        indices = [i for i, row in enumerate(rows) if row.day in days]
        common = [rows[i] for i in indices]
        a = {name: values[indices] for name, values in predictions_a.items()}
        b = {name: values[indices] for name, values in predictions_b.items()}
        report_a, report_b = _report_a(common, a), _report_b(common, b)
        reports[contract] = {"experiment_a": report_a, "experiment_b": report_b, **_significant(report_a, report_b)}
        paired[contract] = common, {name: _interval_losses(common, values) for name, values in a.items()}
    fixed_rows, fixed = paired[FIXED_CONTRACT]
    adaptive_rows, adaptive = paired[ADAPTIVE_CONTRACT]
    if [(row.day, row.symbol, row.observed) for row in fixed_rows] != [
            (row.day, row.symbol, row.observed) for row in adaptive_rows]:
        raise ValueError("Common locked dates do not have identical paired price-return targets.")
    cross = {name: {metric: _paired(fixed_rows, values, fixed[name][metric])
                    for metric, values in adaptive[name].items()} for name in INTERVAL_MODELS}
    return {"due_et_dates": [day.isoformat() for day in days], "by_contract": reports,
            "interval_adaptive_minus_fixed": cross}


def run_stage3(path: Path, run_id: int = DEFAULT_RUN) -> dict:
    assert_paper_only()
    inventory, contracts, history, price_digest = stage3_inputs(path, run_id)
    digest = inventory["contracts_and_folds_sha256"]
    if run_id == DEFAULT_RUN and digest != RUN_3_DIGEST:
        raise ValueError("Replay Run 3 does not match the registered phase 3 snapshot.")
    indexed = _prepare_rows(inventory, contracts, history)
    symbols = sorted(inventory["target_symbols"])
    source = Path(__file__).parent
    code_digest = sha256(_encoded({name: sha256((source / name).read_bytes()).hexdigest() for name in
                         ("experiments.py", "stage3_models.py", "replay_store.py", "replay.py",
                          "evaluation.py", "volatility.py", "market_time.py")}).encode()).hexdigest()
    feature_names = []
    groups = {}
    for name, additions in FEATURE_GROUPS.items():
        feature_names.extend(additions)
        groups[name] = feature_names.copy()
    manifest = {
        "replay_run_id": run_id, "contracts_and_folds_sha256": digest, "price_vintages_sha256": price_digest,
        "code_version": __version__, "code_sha256": code_digest, "numpy_version": np.__version__,
        "symbols": symbols, "feature_groups": groups, "har_features": HAR_FEATURES,
        "har_log_scale_ridge": HAR_RIDGE, "lambda_grid": LAMBDAS, "bootstrap": BLOCK, "strong_signal_lead": SIGNAL_LEAD,
        "selection": {"a": "Lowest pooled validation mean P10/P90 pinball loss.",
                      "b": "Lowest pooled validation Brier per feature group. Ties use the smaller lambda."},
        "locked_test_gate": {"a": "Upper 95% day-block bound of pinball loss difference below zero against both baselines.",
                             "b": "Lower 95% day-block bound of Brier skill above zero against all three frozen baselines.",
                             "promotion": "Separate forward validation and owner approval required."},
    }
    manifest["experiment_id"] = "stage3-" + sha256(_encoded(manifest).encode()).hexdigest()[:24]
    reports, locked = {}, {}
    for contract in CONTRACTS:
        reports[contract], locked[contract] = run_contract(indexed[contract], inventory["folds"][contract], symbols)
    manifest["contracts"] = reports
    manifest["common_locked_test"] = _common_report(locked)
    save_stage3_experiment(path, manifest)
    return manifest
