"""Named collections of domain resources."""

from typing import Any
from functools import cached_property
from collections.abc import Mapping

from domainlib.domain import Domain
from domainlib.source import Source, SourceDescription
from domainlib.dataset import BatchedDataset


class Environment:
    """Base named environment that provides resources for consumers.

    This is a lightweight, holistic base class that provides access to a
    coordinated group of domain-specific resources. It's worth noting this
    isn't the same as a ``Source`` but specialized environments could inherit
    from ``Source`` if they're expected to play a more central, singular,
    active role. Recall that ``Sources`` are basically just generic callables
    (with a few typed interactions), and an ``Environment`` may ultimately want
    to embody that otherwise fairly straightforward API. Otherwise, the base
    class here is a generic accessor for other ``domainlib`` constructs that
    broadly serve environment definitions.
    """

    description: SourceDescription

    @cached_property
    def sources(self) -> Mapping[str, Source[Any, Any]]:
        return {}

    @cached_property
    def domains(self) -> Mapping[str, Domain[Any, Any]]:
        return {}

    @cached_property
    def datasets(self) -> Mapping[str, BatchedDataset]:
        return {}
