"""Presentation utilities for config summaries."""

import json
from typing import Any
from argparse import ArgumentParser
from collections.abc import Mapping, Callable

from rich.text import Text
from rich.pretty import Pretty
from rich.console import Console


def add_preview_arguments(parser: ArgumentParser) -> None:
    """Add output format, detail, and width options to the preview command."""
    parser.add_argument("--format", choices=("table", "json"), default="table")
    parser.add_argument(
        "--details",
        action="store_true",
        help="Show detailed settings and input records",
    )
    parser.add_argument("--width", type=int, help="Console table width")


def write_preview(
    summary: Mapping[str, Any],
    render: Callable[..., None],
    *,
    output_format: str = "table",
    details: bool = False,
    width: int | None = None,
) -> None:
    """Preview writer entry, producing a JSON summary or rendered table."""
    if width is not None and width < 20:
        raise ValueError("Console width must be at least 20")
    if output_format not in {"table", "json"}:
        raise ValueError("Preview format must be table or json")

    if output_format == "json":
        print(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
        )
    else:
        render(summary, details=details, console=Console(width=width))


def print_paths(console: Console, paths: Mapping[str, Any]) -> None:
    """Print labeled paths using the shared preview layout."""
    console.print(Text("Paths", style="bold"))
    for label, value in paths.items():
        console.print(Text(f"├─ {label} :: {value}"))
    console.print()


def print_section(console: Console, title: str | None, value: Any) -> None:
    """Print config details with an optional section title."""
    if title is not None:
        console.print(Text(title, style="bold"))
    console.print(Pretty(value, max_length=10, max_string=120))
