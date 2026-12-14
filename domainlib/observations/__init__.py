"""Dynamic observation imports.

TODO: this logic sits here as a reference for a future revisit. This allows the
modules that require optional dependencies (torch) to still be imported like

.. code-block:: python

    from domainlib.observations import SampledObservation

rather than needing the full

.. code-block:: python

    from domainlib.observations.sampled import SampledObservation

The former is the pattern for modules sitting in subpackages that are eagerly
imported; that's the standard route, no complications. But we can't eagerly
import modules that rely on an optional dependency, and consumers can only do
that later referencing the full import chain. The logic below allows those
non-eager imports to be "looked up" as their short names and resolved properly.

Why this comment: I don't like the bulk here, but I do like the motivation. I'd
like to remove it and just require full imports when consumers need, but given
the current default to allow all the other subpackages to import from the base
module, it's somewhat odd not to try for consistency.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from domainlib.observations.sampled import SampledObservation

__all__ = ["SampledObservation"]


def __getattr__(name: str) -> type[SampledObservation]:
    """Load the tensor observation class when requested."""
    if name == "SampledObservation":
        from domainlib.observations.sampled import SampledObservation

        return SampledObservation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
