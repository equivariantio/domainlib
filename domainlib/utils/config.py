"""JSON-compatible configuration values and field summaries."""

import json
from typing import Any
from collections.abc import Mapping, Iterable


def serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return serializable(value.tolist())
    if hasattr(value, "isoformat"):
        return value.isoformat()

    return value


def field_values(
    records: Iterable[Mapping[str, Any]],
) -> dict[str, list[Any]]:
    """Collect distinct field values in the provided order."""
    fields = {}
    for record in records:
        for field, value in record.items():
            choices = fields.setdefault(field, {})
            choices[json.dumps(value, sort_keys=True)] = value

    return {field: list(choices.values()) for field, choices in fields.items()}
