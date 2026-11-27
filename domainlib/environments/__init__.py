"""Lazy discovery of installed environment plugins."""

from domainlib.registry import ClassRegistry
from domainlib.environment import Environment

environment_map = ClassRegistry("domainlib.environments", Environment, {})


def construct_environment(component: dict) -> Environment:
    """Construct an environment from a provided component description."""
    if component.keys() - {"name", "kwargs"}:
        raise ValueError("Environment requires name and optional kwargs")

    name = component.get("name")
    kwargs = component.get("kwargs", {})
    if not isinstance(name, str) or not isinstance(kwargs, dict):
        raise ValueError("Environment requires name and optional kwargs")

    return environment_map[name](**kwargs)
