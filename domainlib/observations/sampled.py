"""Sampled tensor observations."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

import torch
from torch import Tensor

from domainlib.observation import Observation


@dataclass
class SampledObservation(Observation):
    """Base class for observation content drawn from an expert.

    Class variables:
        values: [batch, draws, tokens, features]
        coordinates: [batch, draws, tokens, coordinate_features]
        valid: [batch, draws, tokens] bool
        parameters: optional [batch, draws, parameter_features]
    """

    values: Tensor
    coordinates: Tensor
    valid: Tensor
    parameters: Tensor | None = None

    def validate(self) -> None:
        if self.values.ndim != 4 or self.coordinates.ndim != 4:
            raise ValueError(
                "Expert values and coordinates must have four axes."
            )
        if self.values.shape[:3] != self.coordinates.shape[:3]:
            raise ValueError(
                "Expert values and coordinates have different token axes."
            )
        if (
            self.valid.shape != self.values.shape[:3]
            or self.valid.dtype != torch.bool
        ):
            raise ValueError(
                "valid must be a boolean [batch, draws, tokens] tensor."
            )
        if min(self.values.shape[:3]) < 1:
            raise ValueError(
                "Use all-false validity for an absent expert, not empty axes."
            )
        if self.parameters is not None and (
            self.parameters.ndim != 3
            or self.parameters.shape[:2] != self.values.shape[:2]
        ):
            raise ValueError(
                "parameters must have shape [batch, draws, features]."
            )

    def to(self, device: torch.device | str) -> SampledObservation:
        return SampledObservation(
            self.values.to(device),
            self.coordinates.to(device),
            self.valid.to(device),
            None if self.parameters is None else self.parameters.to(device),
        )

    def detach(self) -> SampledObservation:
        return SampledObservation(
            self.values.detach(),
            self.coordinates.detach(),
            self.valid.detach(),
            None if self.parameters is None else self.parameters.detach(),
        )

    def as_dict(self) -> dict[str, Tensor]:
        result = {
            "values": self.values,
            "coordinates": self.coordinates,
            "valid": self.valid,
        }
        if self.parameters is not None:
            result["parameters"] = self.parameters

        return result

    @classmethod
    def from_dict(cls, tensors: Mapping[str, Tensor]) -> SampledObservation:
        return cls(
            tensors["values"],
            tensors["coordinates"],
            tensors["valid"],
            tensors.get("parameters"),
        )
