"""Handlers for producing summaries of registered environments metadata."""

from copy import deepcopy
from typing import Any
from inspect import getattr_static
from dataclasses import asdict
from collections.abc import Mapping

from rich.text import Text
from rich.table import Table
from rich.console import Console

from domainlib.source import SourceDescription
from domainlib.utils.config import field_values, serializable
from domainlib.console.preview import print_paths, print_section


def _component(
    component: Any,
    registry: Mapping[str, type],
    kind: str,
) -> tuple[dict[str, Any], type]:
    if not isinstance(component, dict) or (
        component.keys() - {"name", "kwargs"}
    ):
        raise ValueError(f"{kind} requires name and optional kwargs")

    name, kwargs = component.get("name"), component.get("kwargs", {})
    if not isinstance(name, str) or not name or not isinstance(kwargs, dict):
        raise ValueError(f"{kind} requires name and optional kwargs")

    cls = registry[name]
    description = {
        "name": name,
        "kwargs": deepcopy(kwargs),
        "type": f"{cls.__module__}:{cls.__qualname__}",
    }

    return description, cls


def preview(config: Mapping[str, Any]) -> dict[str, Any]:
    """Describe configured domain inputs using the provided config."""
    from domainlib.renderers import renderer_map
    from domainlib.environments import environment_map

    if not isinstance(config, Mapping):
        raise ValueError("Domain configuration must be a mapping")

    unknown = config.keys() - {"environment", "source", "requests", "renderer"}
    if unknown:
        raise ValueError(f"Unknown domain fields: {sorted(unknown)}")

    config = serializable(deepcopy(dict(config)))
    environment = None
    if config.get("environment") is not None:
        environment, cls = _component(
            config["environment"], environment_map, "Environment"
        )
        description = getattr_static(cls, "description", None)
        environment["description"] = (
            serializable(asdict(description))
            if isinstance(description, SourceDescription)
            else None
        )

    source = config.get("source", "observations")
    if not isinstance(source, str) or not source:
        raise ValueError("Source must be a nonempty name")

    requests = config.get("requests", [])
    if not isinstance(requests, list):
        raise ValueError("Requests must be an array")

    records = (request for request in requests if isinstance(request, Mapping))
    fields = field_values(records)

    renderer = None
    if config.get("renderer"):
        renderer, _ = _component(config["renderer"], renderer_map, "Renderer")

    return {
        "environment": environment,
        "source": source,
        "renderer": renderer,
        "counts": {
            "requests": len(requests),
            "seeds": len(fields.get("seed", [])),
        },
        "request_fields": fields,
        "requests": requests,
    }


def _summary_table(summary: Mapping[str, Any]) -> Table:
    table = Table(box=None, padding=(0, 1))
    table.add_column("Item", style="bold")
    table.add_column("Value")
    environment = summary["environment"]
    renderer = summary["renderer"]
    rows = {
        "Environment": environment["name"] if environment is not None else "—",
        "Source": summary["source"],
        "Requests": str(summary["counts"]["requests"]),
        "Distinct seed values": str(summary["counts"]["seeds"]),
        "Request fields": ", ".join(summary["request_fields"]) or "—",
        "Renderer": renderer["name"] if renderer is not None else "—",
    }
    description = (
        environment["description"] if environment is not None else None
    )
    if description is not None:
        rows.update(
            {
                "Environment version": description["version"],
                "Stochastic environment": str(description["stochastic"]),
                "Declared inputs": ", ".join(description["inputs"]) or "—",
                "Declared outputs": ", ".join(description["outputs"]) or "—",
            }
        )

    for name, value in rows.items():
        table.add_row(Text(name), Text(value))

    return table


def print_preview(
    summary: Mapping[str, Any],
    *,
    details: bool = False,
    console: Console | None = None,
) -> None:
    """Print domain settings, request counts, and optional request details."""
    console = console or Console()
    console.print(Text("Domain preview", style="bold"))
    console.print()
    if "config_file" in summary:
        print_paths(console, {"config": summary["config_file"]})

    console.print(_summary_table(summary))
    if details:
        console.print()

        if summary["environment"] is not None:
            print_section(console, "Environment", summary["environment"])
        if summary["renderer"] is not None:
            print_section(console, "Renderer", summary["renderer"])

        print_section(
            console, "Request field values", summary["request_fields"]
        )
        for index, request in enumerate(summary["requests"]):
            print_section(console, f"Request {index}", request)
