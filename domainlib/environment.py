"""Lazy discovery of installed environment plugins."""

from domainlib.source import Source, SourceDescription


class Environment(Source[dict, dict]):
    """Named setting with queryable, domain-native observations."""

    description: SourceDescription
