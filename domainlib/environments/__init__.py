"""Lazy discovery of installed environment plugins."""

from domainlib.registry import ClassRegistry
from domainlib.environment import Environment

environment_map = ClassRegistry("domainlib.environments", Environment, {})
