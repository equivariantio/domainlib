"""Observation transforms and request sampling."""

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np
from torch import Tensor

from domainlib.source import Source


class Measurement[R, O](ABC):
    """Abstract base measure for source results."""

    @abstractmethod
    def __call__(self, observation: R) -> O:
        raise NotImplementedError


def collect[Q, R](source: Source[Q, R], requests: Iterable[Q]) -> list[R]:
    """Evaluate explicit source requests.

    Note that involved sources are responsible for their own reproducibility
    policy, e.g., managing RNGs or internal object state.
    """
    return [source(request) for request in requests]


def summarize(values: Tensor, *, axis: int = 0) -> dict[str, np.ndarray]:
    """Compute observation mean and standard deviation along a given axis."""
    values = np.asarray(values)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Provide nonempty finite observations")

    return {"mean": values.mean(axis=axis), "std": values.std(axis=axis)}
