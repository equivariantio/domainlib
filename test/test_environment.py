"""Environment resources are optional and independent between instances."""

from domainlib.domain import SequenceDomain
from domainlib.environment import Environment


def test_environment_need_not_be_a_source():
    first, second = Environment(), Environment()
    assert not callable(first)
    first.domains["observed"] = SequenceDomain([1, 2])
    assert list(first.domains["observed"].values()) == [1, 2]
    assert second.domains == {}
    assert first.datasets == {}
    assert first.sources == {}
