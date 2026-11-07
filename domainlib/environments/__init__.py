"""Lazy discovery of installed environment plugins."""

from domainlib.registry import ClassRegistry
from domainlib.environment import Environment

environment_map = ClassRegistry("domainlib.environments", Environment, {})


def construct_environment(component: dict | None) -> Environment | None:
    """Construct an environment from its serializable description."""
    if component is None:
        return None

    if (
        not isinstance(component, dict)
        or component.keys() - {"name", "kwargs"}
        or not isinstance(component.get("name"), str)
        or not isinstance(component.get("kwargs", {}), dict)
    ):
        raise ValueError("Environment requires name and optional kwargs")

    return environment_map[component["name"]](**component.get("kwargs", {}))
