"""Environment resources are optional and independent between instances."""

from domainlib.domain import SequenceDomain
from domainlib.datasets import RecordDataset
from domainlib.environment import Environment


def test_environment_resources_are_isolated_between_instances() -> None:
    first, second = Environment(), Environment()
    domain = SequenceDomain([1, 2])
    first.sources["observed"] = domain
    first.domains["observed"] = domain
    first.datasets["observed"] = RecordDataset(domain)

    assert first.sources["observed"](1) == 2
    assert list(first.datasets["observed"]) == [1, 2]
    assert second.sources == {}
    assert second.domains == {}
    assert second.datasets == {}
