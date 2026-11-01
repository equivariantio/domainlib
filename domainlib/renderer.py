"""Rendering base for observations."""

from abc import ABC, abstractmethod


class Renderer(ABC):
    @abstractmethod
    def render(self, observations, output):
        raise NotImplementedError
