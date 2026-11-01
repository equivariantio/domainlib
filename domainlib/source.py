"""Generic observation-producing source constructs."""

from abc import ABC, abstractmethod
from typing import Protocol
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceDescription:
    name: str
    version: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    stochastic: bool = False


class Source[Q, R](ABC):
    """Produce an observation for a provided request.

    Note: randomness and mutable source state must be made explicit when a
    consumer needs replay or caching.
    """

    @abstractmethod
    def __call__(self, request: Q) -> R: ...


class Sampler[Q, R](Protocol):
    def sample(self, request: Q, *, seed: int, draws: int) -> R: ...


class Constraint[Q, R](Protocol):
    def residual(self, request: Q) -> R: ...
