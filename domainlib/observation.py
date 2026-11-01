"""Structured observation base."""

from abc import ABC, abstractmethod


class Observation(ABC):
    """Structured source result with representation validation."""

    @abstractmethod
    def validate(self) -> None:
        raise NotImplementedError
