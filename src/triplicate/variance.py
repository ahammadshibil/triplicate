"""Statistics over replicate runs.

Two questions this answers, both raised in the literature but neither yet
measured under controlled conditions:

1. How far apart are repeated runs of the same input? Wan et al.
   (arXiv:2603.05532) saw predicted affinities differ by up to ~1.5 kcal/mol
   between runs and did not explain why.
2. Does a model compress its predictions into a narrow band regardless of the
   true dynamic range? (Community observation that Boltz-2 collapses to roughly
   2 kcal/mol; see rowansci.com/blog/boltz2-benchmarks.)
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Spread:
    """Dispersion across replicates of a single input."""

    n: int
    mean: float
    stdev: float
    minimum: float
    maximum: float

    @property
    def range(self) -> float:
        return self.maximum - self.minimum

    @property
    def cv(self) -> float:
        """Coefficient of variation. Undefined at zero mean, reported as inf."""
        if self.mean == 0:
            return float("inf")
        return self.stdev / abs(self.mean)


def spread(values: Sequence[float]) -> Spread:
    """Dispersion of one input's replicate results."""
    if len(values) < 2:
        raise ValueError("spread needs at least 2 replicates")
    return Spread(
        n=len(values),
        mean=statistics.fmean(values),
        stdev=statistics.stdev(values),
        minimum=min(values),
        maximum=max(values),
    )


def unstable(values: Sequence[float], tolerance: float) -> bool:
    """True when replicates disagree by more than `tolerance`.

    Uses range rather than standard deviation deliberately: a single divergent
    run is a reproducibility failure even if the others cluster tightly.
    """
    return spread(values).range > tolerance


@dataclass(frozen=True)
class RangeCompression:
    """How much of the true dynamic range a model actually reproduces."""

    predicted_range: float
    observed_range: float

    @property
    def ratio(self) -> float:
        """<1 means the model under-spreads relative to reality."""
        if self.observed_range == 0:
            return float("inf")
        return self.predicted_range / self.observed_range


def range_compression(
    predicted: Sequence[float], observed: Sequence[float]
) -> RangeCompression:
    """Compare predicted spread against true spread.

    A model can correlate acceptably with truth while compressing everything
    toward the mean. Correlation alone hides that; this does not.
    """
    if len(predicted) != len(observed):
        raise ValueError(
            f"predicted and observed must be the same length, "
            f"got {len(predicted)} and {len(observed)}"
        )
    if len(predicted) < 2:
        raise ValueError("range compression needs at least 2 points")
    return RangeCompression(
        predicted_range=max(predicted) - min(predicted),
        observed_range=max(observed) - min(observed),
    )
