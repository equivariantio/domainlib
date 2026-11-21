"""Discovery of external environment classes through entry points."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from domainlib import registry
from domainlib.registry import ClassRegistry
from domainlib.environment import Environment


def test_registry_lists_plugins_lazily_and_caches_successful_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = SimpleNamespace(name="first", load=Mock(return_value=Environment))
    second = SimpleNamespace(name="second", load=Mock())
    discover = Mock(return_value=[first, second])
    monkeypatch.setattr(registry, "entry_points", discover)
    classes = ClassRegistry("domainlib.environments", Environment, {})

    discover.assert_not_called()
    assert set(classes) == {"first", "second"}
    first.load.assert_not_called()
    second.load.assert_not_called()

    loaded = classes["first"]
    assert loaded is Environment
    assert classes["first"] is loaded
    discover.assert_called_once_with(group="domainlib.environments")
    first.load.assert_called_once_with()
    second.load.assert_not_called()


def test_registry_reports_colliding_plugin_providers_before_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = [
        SimpleNamespace(
            name="shared",
            value=f"{name}:Example",
            load=Mock(),
            dist=SimpleNamespace(name=name),
        )
        for name in ("first", "second")
    ]
    monkeypatch.setattr(registry, "entry_points", Mock(return_value=entries))
    classes = ClassRegistry("domainlib.environments", Environment, {})

    with pytest.raises(ValueError, match=r"Duplicate .* 'shared'") as error:
        classes["shared"]
    for entry in entries:
        assert f"{entry.dist.name}:{entry.value}" in str(error.value)
        entry.load.assert_not_called()


def test_registry_keeps_plugin_import_failure_as_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cause = ModuleNotFoundError("optional simulator library")
    entry = SimpleNamespace(
        name="example",
        value="package:Environment",
        load=Mock(side_effect=cause),
    )
    monkeypatch.setattr(registry, "entry_points", Mock(return_value=[entry]))
    classes = ClassRegistry("domainlib.environments", Environment, {})

    with pytest.raises(
        ImportError, match=r"Cannot load .* plugin 'example'"
    ) as error:
        classes["example"]
    assert error.value.__cause__ is cause
