"""Rendering observations."""

from abc import ABC, abstractmethod

from domainlib.registry import ClassRegistry


class Renderer(ABC):
    @abstractmethod
    def render(self, observations, output):
        raise NotImplementedError


renderer_map = ClassRegistry("domainlib.renderers", Renderer, {})
