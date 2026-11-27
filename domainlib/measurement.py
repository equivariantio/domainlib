"""Observation transforms and request sampling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
from collections.abc import Sized, Iterable

import numpy as np

from domainlib.source import Source

if TYPE_CHECKING:
    from torch import Tensor

    from domainlib.console import ProgressDisplay


class Measurement[R, O](ABC):
    """Abstract base measure for source results."""

    @abstractmethod
    def __call__(self, observation: R) -> O:
        raise NotImplementedError


def collect[Q, R](
    source: Source[Q, R],
    requests: Iterable[Q],
    *,
    progress: ProgressDisplay | None = None,
) -> list[R]:
    """Evaluate explicit source requests.

    Note that involved sources are responsible for their own reproducibility
    policy, e.g., managing RNGs or internal object state.
    """
    if progress is None:
        return [source(request) for request in requests]

    total = len(requests) if isinstance(requests, Sized) else None
    results = []
    with progress.phase("Requests", total=total, unit="requests") as task:
        for index, request in enumerate(requests):
            progress.detail(task, f"Request {index + 1}")
            result = source(request)
            results.append(result)
            progress.advance(task)

    return results


def summarize(values: Tensor, *, axis: int = 0) -> dict[str, np.ndarray]:
    """Compute observation mean and standard deviation along a given axis."""
    values = values.numpy()
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Provide nonempty finite observations")

    return {"mean": values.mean(axis=axis), "std": values.std(axis=axis)}
