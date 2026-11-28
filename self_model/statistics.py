"""Small reusable learner for bounded corrections to an application's baseline."""

from math import isfinite


class OnlineResidual:
    """Learn mean(actual - reference), with warmup and shrinkage toward zero.

    This estimates a mean correction, not uncertainty or a causal action effect.
    Each instance owns one fixed coordinate layout and one context group.
    """

    def __init__(self, dimensions: int, *, min_samples: int = 5,
                 prior_count: float = 20.0, max_correction: float = 0.15):
        if dimensions < 1 or min_samples < 1:
            raise ValueError("dimensions and min_samples must be positive")
        if not isfinite(prior_count) or prior_count < 0:
            raise ValueError("prior_count must be finite and non-negative")
        if not isfinite(max_correction) or max_correction <= 0:
            raise ValueError("max_correction must be finite and positive")
        self.dimensions = dimensions
        self.min_samples = min_samples
        self.prior_count = prior_count
        self.max_correction = max_correction
        self.count = 0
        self.mean = (0.0,) * dimensions

    def _validate(self, values: tuple[float, ...]) -> None:
        if len(values) != self.dimensions or not all(isfinite(v) for v in values):
            raise ValueError("residual coordinates must be finite and match dimensions")

    def predict(self, reference: tuple[float, ...]) -> tuple[float, ...]:
        self._validate(reference)
        weight = (self.count / (self.count + self.prior_count)
                  if self.count >= self.min_samples else 0.0)
        return tuple(value + max(-self.max_correction, min(self.max_correction, weight * mean))
                     for value, mean in zip(reference, self.mean))

    def observe(self, reference: tuple[float, ...], actual: tuple[float, ...]) -> None:
        self._validate(reference)
        self._validate(actual)
        count = self.count + 1
        self.mean = tuple(mean + ((outcome - baseline) - mean) / count
                          for mean, baseline, outcome in zip(self.mean, reference, actual))
        self.count = count
