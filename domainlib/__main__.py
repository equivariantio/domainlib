"""Collect named environment observations and render results."""

from __future__ import annotations

import json
import tomllib
import argparse
from io import BytesIO
from typing import Any, TYPE_CHECKING
from pathlib import Path
from dataclasses import asdict
from collections.abc import Mapping

from domainlib.renderers import renderer_map
from domainlib.utils.config import serializable
from domainlib.console.preview import write_preview, add_preview_arguments

if TYPE_CHECKING:
    from domainlib.console import ProgressDisplay


def create_parser() -> argparse.ArgumentParser:
    """Describe observation acquisition and live-output options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sample", "render", "preview"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path, help="Output directory for sample/render"
    )

    source = parser.add_mutually_exclusive_group()
    source.add_argument("--observations", type=Path)
    source.add_argument("--artifact", type=Path)
    parser.add_argument(
        "--display",
        choices=("auto", "live", "inline", "plain"),
        default="auto",
    )
    add_preview_arguments(parser)
    parser.add_argument("--preview", type=int, default=7)
    parser.add_argument("--quiet", action="store_true")

    return parser


def read_config(path: Path) -> dict[str, Any]:
    """Load the CLI's JSON or TOML domain description."""
    if path.suffix == ".toml":
        return tomllib.loads(path.read_text())
    return json.loads(path.read_text())


def sample_observations(
    config: dict[str, Any], progress: ProgressDisplay
) -> tuple[list[Any], dict[str, Any]]:
    """Evaluate requests through the configured source."""
    with progress.phase("Preparing environment"):
        from domainlib.measurement import collect
        from domainlib.environments import construct_environment

        environment = construct_environment(config["environment"])
        source = environment.sources[config.get("source", "observations")]

    observations = collect(source, config["requests"], progress=progress)
    provenance = {"source": asdict(environment.description), "config": config}

    return observations, provenance


def load_observations(
    args: argparse.Namespace, progress: ProgressDisplay
) -> tuple[list[Any], dict[str, str]]:
    """Read saved observations or prepared artifact records."""
    if args.observations:
        with progress.phase("Loading observations"):
            payload = json.loads(args.observations.read_text())
            observations = payload["observations"]
        provenance = {"observations": str(args.observations.resolve())}
        return observations, provenance

    observations = []
    with progress.phase("Loading artifact", unit="records") as task:
        import torch

        from domainlib.domains.prepared import ArtifactDomain

        domain = ArtifactDomain(args.artifact)
        for key in domain:
            value = torch.load(
                BytesIO(domain[key]), weights_only=True, map_location="cpu"
            )
            observations.append(value)
            progress.advance(task)

    provenance = {
        "artifact": str(args.artifact.resolve()),
        "digest": domain.digest,
    }

    return observations, provenance


def write_observations(
    observations: list[Any],
    provenance: Mapping[str, Any],
    output: Path,
    progress: ProgressDisplay,
) -> list[Any]:
    """Export JSON without sending observation payloads to the display."""
    with progress.phase("Writing observations"):
        result = {"provenance": provenance, "observations": observations}
        payload = serializable(result)
        path = output / "observations.json"
        path.write_text(json.dumps(payload, indent=2))

    return payload["observations"]


def render_observations(
    observations: list[Any],
    config: Mapping[str, Any],
    output: Path,
    progress: ProgressDisplay,
) -> None:
    """Run the configured scientific artifact renderer."""
    renderer = config.get("renderer")
    if not renderer:
        return

    with progress.phase("Rendering figures"):
        cls = renderer_map[renderer["name"]]
        instance = cls(**renderer.get("kwargs", {}))
        instance.render(observations, output)


def main() -> None:
    from domainlib.console import ProgressDisplay

    parser = create_parser()
    args = parser.parse_args()
    if args.command != "preview" and args.output is None:
        parser.error("sample and render require --output")

    config = read_config(args.config)
    if args.command == "preview":
        from domainlib.preview import preview, print_preview

        summary = preview(config)
        summary["config_file"] = str(args.config.resolve())
        write_preview(
            summary,
            print_preview,
            output_format=args.format,
            details=args.details,
            width=args.width,
        )

        return

    if args.command == "sample":
        if args.observations or args.artifact:
            parser.error(
                "sample takes requests from config, not cached inputs"
            )
    elif not (args.observations or args.artifact):
        parser.error("render needs --observations or --artifact")

    args.output.mkdir(parents=True, exist_ok=True)
    display = ProgressDisplay(
        title=f"Domain {args.command}",
        mode=args.display,
        enabled=not args.quiet,
        width=args.width,
        preview=args.preview,
    )
    with display:
        if args.command == "sample":
            observations, provenance = sample_observations(config, display)
        else:
            observations, provenance = load_observations(args, display)

        observations = write_observations(
            observations, provenance, args.output, display
        )
        render_observations(observations, config, args.output, display)


if __name__ == "__main__":
    main()
