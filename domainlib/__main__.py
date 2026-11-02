"""Collect named environment observations and render results."""

import json
import argparse
from io import BytesIO
from pathlib import Path
from dataclasses import asdict

from domainlib.renderers import renderer_map
from domainlib.measurement import collect
from domainlib.environments import environment_map
from domainlib.domains.prepared import ArtifactDomain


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sample", "render"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)

    source = parser.add_mutually_exclusive_group()
    source.add_argument("--observations", type=Path)
    source.add_argument("--artifact", type=Path)
    args = parser.parse_args()

    if args.config.suffix == ".toml":
        import tomllib

        config = tomllib.loads(args.config.read_text())
    else:
        config = json.loads(args.config.read_text())

    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "sample":
        if args.observations or args.artifact:
            parser.error(
                "sample takes requests from config, not cached inputs"
            )
        component = config["environment"]
        environment = environment_map[component["name"]](
            **component.get("kwargs", {})
        )

        observations = collect(environment, config["requests"])
        provenance = {
            "source": asdict(environment.description),
            "config": config,
        }
    elif args.observations:
        observations = json.loads(args.observations.read_text())[
            "observations"
        ]
        provenance = {"observations": str(args.observations.resolve())}
    elif args.artifact:
        # only load torch import if we end up needing it
        import torch

        domain = ArtifactDomain(args.artifact)
        observations = [
            torch.load(
                BytesIO(domain[key]), weights_only=True, map_location="cpu"
            )
            for key in domain
        ]
        provenance = {
            "artifact": str(args.artifact.resolve()),
            "digest": domain.digest,
        }
    else:
        parser.error("render needs --observations or --artifact")

    payload = serializable(
        {"provenance": provenance, "observations": observations}
    )
    (args.output / "observations.json").write_text(
        json.dumps(payload, indent=2)
    )

    renderer = config.get("renderer")
    if renderer:
        renderer_map[renderer["name"]](**renderer.get("kwargs", {})).render(
            payload["observations"], args.output
        )


if __name__ == "__main__":
    main()
