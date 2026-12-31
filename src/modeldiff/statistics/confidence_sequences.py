"""Time-uniform confidence sequences for the mean of bounded observations.

Every interval here is valid simultaneously at all sample sizes, so it may be
inspected after every observation. The tuning constants are part of each
method's guarantee: changing one while a saved monitor is in use invalidates it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

NORMAL_MIXTURE_RHO = 64.0
BERNSTEIN_MAX_WEIGHT = 0.5


def hoeffding_radius(count: int, alpha: float, width: float) -> float:
    """Hoeffding radius that spends ``alpha / (n * (n + 1))`` at each count."""
    alpha_at_count = alpha / (count * (count + 1))
    return width * math.sqrt(math.log(2 / alpha_at_count) / (2 * count))


def normal_mixture_radius(count: int, alpha: float, width: float) -> float:
    """Two-sided normal-mixture radius (Howard et al., Eq. 14).

    Observations in an interval of this width are sub-Gaussian with scale
    ``width / 2``. ``NORMAL_MIXTURE_RHO`` is expressed in observations.
    """
    shifted = count + NORMAL_MIXTURE_RHO
    log_term = math.log(shifted / (alpha**2 * NORMAL_MIXTURE_RHO))
    return (width / 2) * math.sqrt(shifted * log_term) / count


@dataclass(frozen=True)
class BernsteinState:
    """Sums for the predictable empirical Bernstein sequence on ``[0, 1]`` values.

    Implements Theorem 2 of Waudby-Smith and Ramdas one observation at a time.
    Each observation's weight and predicted mean use only earlier observations,
    so results depend on row order but never on how rows are batched.
    """

    value_sum: float = 0.0
    residual_sum: float = 0.0
    weight_sum: float = 0.0
    weighted_value_sum: float = 0.0
    penalty_sum: float = 0.0

    def update(self, values: np.ndarray, count: int, alpha: float) -> BernsteinState:
        """Return the state after appending ordered values to ``count`` earlier ones."""
        if values.size == 0:
            return self
        # Entry i of each running array describes the state before observation i.
        seen = count + np.arange(values.size + 1, dtype=float)
        value_sums = _running(self.value_sum, values)
        means = (0.5 + value_sums) / (seen + 1)
        residual_sums = _running(self.residual_sum, (values - means[1:]) ** 2)
        variances = (0.25 + residual_sums) / (seen + 1)

        step = seen[1:]
        weights = np.minimum(
            BERNSTEIN_MAX_WEIGHT,
            np.sqrt(2 * math.log(2 / alpha) / (variances[:-1] * step * np.log1p(step))),
        )
        penalties = (-np.log1p(-weights) - weights) * (values - means[:-1]) ** 2
        return BernsteinState(
            value_sum=float(value_sums[-1]),
            residual_sum=float(residual_sums[-1]),
            weight_sum=float(_running(self.weight_sum, weights)[-1]),
            weighted_value_sum=float(_running(self.weighted_value_sum, weights * values)[-1]),
            penalty_sum=float(_running(self.penalty_sum, penalties)[-1]),
        )

    def interval(self, alpha: float) -> tuple[float, float]:
        """Return the unclipped interval for the mean on the ``[0, 1]`` scale."""
        center = self.weighted_value_sum / self.weight_sum
        radius = (math.log(2 / alpha) + self.penalty_sum) / self.weight_sum
        return center - radius, center + radius

    def to_dict(self) -> dict[str, float]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


def _running(start: float, increments: np.ndarray) -> np.ndarray:
    """Cumulative sums including the start, added in order so batching is exact."""
    return np.cumsum(np.concatenate(([start], increments)))
