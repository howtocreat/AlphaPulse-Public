"""NumPy estimators for the offline interval and direction experiments."""

from dataclasses import dataclass

import numpy as np

from .volatility import T4_90TH_PERCENTILE


def t4_intervals(sigma):
    width = T4_90TH_PERCENTILE * np.asarray(sigma)
    original = np.column_stack((-width, width))
    return original, original / np.sqrt(2)


@dataclass(frozen=True)
class Standardization:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, features):
        present = np.isfinite(features)
        count = np.maximum(present.sum(axis=0), 1)
        mean = np.where(present, features, 0).sum(axis=0) / count
        centered = np.where(present, features - mean, 0)
        scale = np.sqrt(np.square(centered).sum(axis=0) / count)
        return cls(mean, np.where(scale > 1e-12, scale, 1.0))

    def transform(self, features):
        return np.where(np.isfinite(features), (features - self.mean) / self.scale, 0)

    def report(self):
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}


def empirical_interval(returns):
    return np.quantile(returns, (0.1, 0.9))


@dataclass(frozen=True)
class HARInterval:
    standardization: Standardization
    intercept: float
    weights: np.ndarray
    quantiles: np.ndarray
    scale_limit: float = 100.0

    @classmethod
    def fit(cls, features, returns, *, ridge=1.0, scale_limit=100.0):
        standardization = Standardization.fit(features)
        x = standardization.transform(features)
        # A positive log-scale model with fixed regularization and a 0.05 pp resolution floor.
        target = np.log(np.maximum(np.abs(returns), 0.05))
        intercept = float(target.mean())
        weights = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ (target - intercept))
        scale = cls._scale(x, intercept, weights, scale_limit)
        return cls(standardization, intercept, weights, empirical_interval(returns / scale), scale_limit)

    @staticmethod
    def _scale(x, intercept, weights, limit):
        return np.exp(np.clip(intercept + x @ weights, np.log(0.05), np.log(limit)))

    def predict(self, features):
        scale = self._scale(self.standardization.transform(features), self.intercept, self.weights, self.scale_limit)
        return scale[:, None] * self.quantiles

    def report(self):
        return {**self.standardization.report(), "intercept": self.intercept,
                "weights": self.weights.tolist(), "residual_quantiles": self.quantiles.tolist()}


def _ordered_terms(parameters, x):
    a = parameters[0] - x @ parameters[2:]
    gap = np.exp(parameters[1])
    b = a + gap
    log_down = -np.logaddexp(0, -a)
    log_up = -np.logaddexp(0, b)
    # sigmoid(b) - sigmoid(a), evaluated without subtracting nearly equal probabilities.
    log_flat = -np.logaddexp(0, -b) - np.logaddexp(0, a) + np.log(-np.expm1(-gap))
    return a, b, gap, np.column_stack((log_down, log_flat, log_up))


def _ordered_objective(parameters, x, labels, penalty):
    if not -35 < parameters[1] < 20:
        return float("inf"), np.zeros_like(parameters)
    a, b, gap, log_probabilities = _ordered_terms(parameters, x)
    sigmoid_a = np.exp(-np.logaddexp(0, -a))
    sigmoid_b = np.exp(-np.logaddexp(0, -b))
    down, flat, up = labels == 0, labels == 1, labels == 2
    common = down * (1 - sigmoid_a) + flat * (1 - sigmoid_b - sigmoid_a) - up * sigmoid_b
    inverse_gap = np.exp(-gap) / -np.expm1(-gap)
    separation = gap * (flat * (1 - sigmoid_b + inverse_gap) - up * sigmoid_b)
    weights = parameters[2:]
    loss = -log_probabilities[np.arange(len(labels)), labels].sum() + penalty * (weights @ weights) / 2
    gradient = np.r_[-common.sum(), -separation.sum(), x.T @ common + penalty * weights]
    return float(loss / len(labels)), gradient / len(labels)


@dataclass(frozen=True)
class OrderedLogit:
    """Proportional odds with ordered classes Down, Flat, Up and an L2 weight penalty."""

    standardization: Standardization
    parameters: np.ndarray
    iterations: int
    gradient_inf_norm: float

    @classmethod
    def fit(cls, features, labels, penalty):
        if not np.isfinite(penalty) or penalty <= 0 or set(labels) != {0, 1, 2}:
            raise ValueError("Ordered logit requires positive regularization and all three training classes.")
        standardization = Standardization.fit(features)
        x = standardization.transform(features)
        sizes = np.bincount(labels, minlength=3).cumsum()[:2] / len(labels)
        thresholds = np.log(sizes / (1 - sizes))
        parameters = np.r_[thresholds[0], np.log(thresholds[1] - thresholds[0]), np.zeros(x.shape[1])]
        inverse = np.eye(len(parameters))
        loss, gradient = _ordered_objective(parameters, x, labels, penalty)
        for iteration in range(400):
            norm = float(np.linalg.norm(gradient, ord=np.inf))
            if norm <= 1e-8:
                return cls(standardization, parameters, iteration, norm)
            direction = -(inverse @ gradient)
            slope = float(gradient @ direction)
            if slope >= 0:
                inverse = np.eye(len(parameters))
                direction = -gradient
                slope = float(gradient @ direction)
            for exponent in range(45):
                step = (0.5 ** exponent) * direction
                trial = parameters + step
                next_loss, next_gradient = _ordered_objective(trial, x, labels, penalty)
                if next_loss <= loss + 1e-4 * (0.5 ** exponent) * slope + 1e-15:
                    break
            else:
                raise ValueError("Ordered-logit line search did not converge.")
            change = next_gradient - gradient
            curvature = float(step @ change)
            if curvature > 0:
                update = np.eye(len(parameters)) - np.outer(step, change) / curvature
                inverse = update @ inverse @ update.T + np.outer(step, step) / curvature
            parameters, loss, gradient = trial, next_loss, next_gradient
        raise ValueError("Ordered logit did not reach gradient tolerance.")

    def predict(self, features):
        _, _, _, log_probabilities = _ordered_terms(self.parameters, self.standardization.transform(features))
        probabilities = np.exp(log_probabilities)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def report(self):
        a, delta, *weights = self.parameters.tolist()
        return {**self.standardization.report(), "alpha1": a, "alpha2": a + float(np.exp(delta)),
                "delta": delta, "weights": weights, "iterations": self.iterations,
                "gradient_inf_norm": self.gradient_inf_norm}
