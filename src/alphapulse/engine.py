from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from statistics import fmean

from . import PAPER_TRADING_ONLY
from .evaluation import LOG_LOSS_EPSILON, OUTCOME_INDEX, brier_score, ranked_probability_score
from .models import AgentOpinion, AgentRole, OutcomeBucket, PaperAction, ProbabilityVector


ROLE_HISTORY_LIMIT = 200
MIN_ROLE_SAMPLES = 50
MIN_TEMPERATURE_SAMPLES = 200


def assert_paper_only(live_trading_flag: bool = False) -> None:
    """Hard safety guard: AlphaPulse never executes real-money brokerage orders."""
    if not PAPER_TRADING_ONLY or live_trading_flag:
        raise RuntimeError(
            "SAFETY VIOLATION: AlphaPulse is strictly an observation and paper-trading lab. "
            "Live brokerage execution is permanently disabled."
        )


def normalize_probabilities(prob_up: float, prob_flat: float, prob_down: float) -> ProbabilityVector:
    values = [float(prob_up), float(prob_flat), float(prob_down)]
    if not all(math.isfinite(value) for value in values):
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    values = [max(0.0, value) for value in values]
    largest = max(values)
    if not largest:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    scaled = [value / largest for value in values]
    total = sum(scaled)
    return (scaled[0] / total, scaled[1] / total, scaled[2] / total)


def _softmax(logits: Sequence[float]) -> ProbabilityVector:
    center = max(logits)
    return normalize_probabilities(*(math.exp(value - center) for value in logits))


def synthesize_consensus(opinions: Iterable[AgentOpinion],
                         weights: Mapping[AgentRole, float] | None = None) -> ProbabilityVector:
    """Geometrically pool the role probabilities with normalized weights."""
    weighted = [(op, 1.0 if weights is None else weights[op.role]) for op in opinions]
    active = [(normalize_probabilities(op.prob_up, op.prob_flat, op.prob_down), weight)
              for op, weight in weighted if weight > 0]
    if not active:
        return normalize_probabilities(0, 0, 0)
    vectors, active_weights = zip(*active, strict=True)
    total = sum(active_weights)
    columns = list(zip(*vectors, strict=True))
    logits = [sum(weight / total * math.log(p) for p, weight in zip(column, active_weights, strict=True))
              if all(column) else -math.inf for column in columns]
    if max(logits) == -math.inf:
        # Disjoint support makes the geometric pool undefined.
        logits = [sum(weight / total * math.log(max(p, LOG_LOSS_EPSILON))
                      for p, weight in zip(column, active_weights, strict=True)) for column in columns]
    return _softmax(logits)


def inverse_rps_weights(roles: Sequence[AgentRole],
                        history: Sequence[tuple[OutcomeBucket, Sequence[AgentOpinion]]]) -> dict[AgentRole, float]:
    """Weight each role by reciprocal mean RPS once every role has enough settled forecasts."""
    scores: dict[AgentRole, list[float]] = {role: [] for role in roles}
    for outcome, opinions in history[-ROLE_HISTORY_LIMIT:]:
        for opinion in opinions:
            if opinion.role in scores and opinion.drift_signal is not None:
                probabilities = (opinion.prob_up, opinion.prob_flat, opinion.prob_down)
                scores[opinion.role].append(ranked_probability_score(probabilities, outcome))
    if any(len(values) < MIN_ROLE_SAMPLES for values in scores.values()):
        return dict.fromkeys(roles, 1 / len(roles))
    inverse = {role: 1 / max(1e-6, fmean(values)) for role, values in scores.items()}
    total = sum(inverse.values())
    return {role: value / total for role, value in inverse.items()}


def scale_temperature(probabilities: ProbabilityVector, temperature: float) -> ProbabilityVector:
    if temperature == 1:
        return probabilities
    return _softmax([math.log(p) / temperature if p else -math.inf for p in probabilities])


def fit_temperature(history: Sequence[tuple[ProbabilityVector, OutcomeBucket]]) -> float | None:
    """Minimize negative log-likelihood in inverse temperature over T in [0.1, 10]."""
    if len(history) < MIN_TEMPERATURE_SAMPLES:
        return None
    # Zero-probability outcomes incur a constant clipped loss at every temperature.
    logits = []
    for probabilities, outcome in history:
        observed = probabilities[OUTCOME_INDEX[outcome]]
        if observed:
            center = math.log(max(probabilities))
            logits.append(([math.log(p) - center for p in probabilities if p], math.log(observed) - center))

    def gradient(inverse_temperature: float) -> float:
        total = 0.0
        for values, target in logits:
            weights = [math.exp(value * inverse_temperature) for value in values]
            total += fmean(values, weights=weights) - target
        return total

    if abs(gradient(1.0)) <= 1e-12 * len(history):
        return 1.0
    low, high = 0.1, 10.0
    for _ in range(40):
        middle = (low + high) / 2
        if gradient(middle) < 0:
            low = middle
        else:
            high = middle
    return 2 / (low + high)


def decide_paper_action(prob_up: float, prob_down: float, max_single_weight: float = 0.25) -> tuple[PaperAction, float]:
    """Maps calibrated directional probabilities into a conservative virtual position size."""
    assert_paper_only(False)
    edge = prob_up - prob_down
    prob_flat = 1 - prob_up - prob_down
    if edge >= 0.08 and prob_up >= max(0.38, prob_flat):
        weight = min(max_single_weight, round(edge * 0.6, 3))
        return ("PAPER_LONG", weight)
    if edge <= -0.08 and prob_down >= max(0.38, prob_flat):
        return ("PAPER_EXIT", 0.0)
    if edge < 0.05:
        return ("PAPER_TRIM", 0.0)
    return ("HOLD_CASH", 0.0)


def classify_realized_return(return_pct: float, flat_band_pct: float = 0.35) -> OutcomeBucket:
    if return_pct > flat_band_pct:
        return "UP"
    if return_pct < -flat_band_pct:
        return "DOWN"
    return "FLAT"


def multiclass_brier_score(
    prob_up: float,
    prob_flat: float,
    prob_down: float,
    outcome: OutcomeBucket,
) -> float:
    """Computes 3-class Brier calibration score in [0.0, 2.0]; lower is better calibrated."""
    return round(brier_score(normalize_probabilities(prob_up, prob_flat, prob_down), outcome), 6)
