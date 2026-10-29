"""Lazy discovery of installed scientific environment plugins."""

from domainlib.source import Environment
from domainlib.registry import ClassRegistry

environment_map = ClassRegistry("domainlib.environments", Environment, {})
