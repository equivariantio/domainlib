"""Collect named environment observations and render results."""

import json
import argparse
from io import BytesIO
from pathlib import Path
from dataclasses import asdict


def serializable(value):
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


def create_parser():
    """Describe observation acquisition and live-output options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sample", "render"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)

    source = parser.add_mutually_exclusive_group()
    source.add_argument("--observations", type=Path)
    source.add_argument("--artifact", type=Path)
    parser.add_argument(
        "--display",
        choices=("auto", "live", "inline", "plain"),
        default="auto",
    )
    parser.add_argument("--width", type=int)
    parser.add_argument("--preview", type=int, default=7)
    parser.add_argument("--quiet", action="store_true")
    return parser


def read_config(path):
    """Load the CLI's JSON or TOML domain description."""
    if path.suffix == ".toml":
        import tomllib

        return tomllib.loads(path.read_text())
    return json.loads(path.read_text())


def sample_observations(config, progress):
    """Evaluate requests through the configured source."""
    with progress.phase("Preparing environment"):
        from domainlib.measurement import collect
        from domainlib.environments import construct_environment

        environment = construct_environment(config["environment"])
        source = environment.sources[config.get("source", "observations")]
    observations = collect(source, config["requests"], progress=progress)
    provenance = {"source": asdict(environment.description), "config": config}
    return observations, provenance


def load_observations(args, progress):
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


def write_observations(observations, provenance, output, progress):
    """Export JSON without sending observation payloads to the display."""
    with progress.phase("Writing observations"):
        payload = serializable(
            {"provenance": provenance, "observations": observations}
        )
        path = output / "observations.json"
        path.write_text(json.dumps(payload, indent=2))
    return payload["observations"]


def render_observations(observations, config, output, progress):
    """Run the configured scientific artifact renderer."""
    renderer = config.get("renderer")
    if not renderer:
        return
    with progress.phase("Rendering figures"):
        from domainlib.renderers import renderer_map

        cls = renderer_map[renderer["name"]]
        instance = cls(**renderer.get("kwargs", {}))
        instance.render(observations, output)


def main():
    from domainlib.console import ProgressDisplay

    parser = create_parser()
    args = parser.parse_args()
    config = read_config(args.config)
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
