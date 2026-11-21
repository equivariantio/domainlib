"""Tensor observations shared by sources and their consumers."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import torch
import pytest

from domainlib.measurement import collect, summarize
from domainlib.observations import SampledObservation
from domainlib.domains.functional import SimulatorPredictiveDomain


@pytest.fixture
def observation() -> SampledObservation:
    return SampledObservation(
        values=torch.arange(48.0, requires_grad=True).reshape(2, 3, 4, 2),
        coordinates=torch.ones((2, 3, 4, 1), requires_grad=True),
        valid=torch.zeros((2, 3, 4), dtype=torch.bool),
        parameters=torch.ones((2, 3, 5), requires_grad=True),
    )


@pytest.mark.parametrize("include_parameters", [True, False])
def test_sampled_observation_round_trip_and_tensor_lifecycle(
    observation: SampledObservation, include_parameters: bool
) -> None:
    if not include_parameters:
        observation = replace(observation, parameters=None)
    tensors = observation.as_dict()
    assert ("parameters" in tensors) == include_parameters

    restored = SampledObservation.from_dict(tensors)
    restored.validate()
    assert not restored.valid.any()
    assert restored.values.requires_grad
    detached = restored.detach()
    for name, tensor in detached.as_dict().items():
        torch.testing.assert_close(tensor, tensors[name])
        assert not tensor.requires_grad

    assert all(
        tensor.device.type == "meta"
        for tensor in detached.to("meta").as_dict().values()
    )


@pytest.mark.parametrize(
    "field, shape, error",
    [
        ("values", (2, 3, 4), "four axes"),
        ("coordinates", (2, 3, 5, 1), "different token axes"),
        ("valid", (2, 3, 4), "must be a boolean"),
        ("parameters", (2, 4, 5), "parameters must have shape"),
    ],
)
def test_sampled_observation_rejects_misaligned_tensors(
    observation: SampledObservation,
    field: str,
    shape: tuple[int, ...],
    error: str,
) -> None:
    invalid = replace(observation, **{field: torch.zeros(shape)})
    with pytest.raises(ValueError, match=error):
        invalid.validate()


def test_absent_expert_cannot_use_an_empty_draw_axis(
    observation: SampledObservation,
) -> None:
    empty = SampledObservation.from_dict(
        {name: tensor[:, :0] for name, tensor in observation.as_dict().items()}
    )
    with pytest.raises(ValueError, match="all-false validity"):
        empty.validate()


def test_predictive_domain_reuses_one_simulator_draw_per_request() -> None:
    simulator = Mock(side_effect=[7, 4])
    domain = SimulatorPredictiveDomain(
        simulator, [10, 20], [lambda value: value - 1, lambda value: value * 2]
    )
    assert list(domain) == [0, 1]
    simulator.assert_not_called()
    assert collect(domain, iter([1, 0])) == [(7, 6, 14), (4, 3, 8)]
    assert [call.args for call in simulator.call_args_list] == [(20,), (10,)]


def test_observation_summary_reduces_the_selected_axis() -> None:
    result = summarize(torch.tensor([[1.0, 3.0], [4.0, 8.0]]), axis=1)
    np.testing.assert_allclose(result["mean"], [2.0, 6.0])
    np.testing.assert_allclose(result["std"], [1.0, 2.0])


@pytest.mark.parametrize("values", [[], [float("nan")]], ids=["empty", "nan"])
def test_observation_summary_requires_nonempty_finite_values(
    values: list[float],
) -> None:
    with pytest.raises(ValueError, match="nonempty finite"):
        summarize(torch.tensor(values))
