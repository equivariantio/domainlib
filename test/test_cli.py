"""Sample and render through the real CLI with lightweight resources."""

import json
from io import BytesIO
from pathlib import Path
from collections.abc import Iterable

import torch
import pytest

from domainlib.domain import SequenceDomain
from domainlib.source import SourceDescription
from domainlib.__main__ import main
from domainlib.renderer import Renderer
from domainlib.renderers import renderer_map
from domainlib.environment import Environment
from domainlib.environments import environment_map
from domainlib.domains.prepared import PreparedDomain


def run_cli(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    config: Path,
    output: Path,
    *options: str,
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "domainlib",
            command,
            "--config",
            str(config),
            "--output",
            str(output),
            "--quiet",
            *options,
        ],
    )
    main()


def test_sample_and_render_reuse_saved_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ExampleEnvironment(Environment):
        description = SourceDescription("numbers", "2", ("index",), ("value",))

        def __init__(self, offset: int) -> None:
            self.sources["numbers"] = SequenceDomain(
                [torch.tensor([offset]), torch.tensor([offset + 1])]
            )

    class ExampleRenderer(Renderer):
        def render(self, observations: list[list[int]], output: Path) -> None:
            (output / "rendered.json").write_text(json.dumps(observations))

    monkeypatch.setitem(
        environment_map, "cli_sample_fixture", ExampleEnvironment
    )
    monkeypatch.setitem(renderer_map, "cli_render_fixture", ExampleRenderer)
    request = {
        "environment": {"name": "cli_sample_fixture", "kwargs": {"offset": 3}},
        "source": "numbers",
        "requests": [1, 0, 1],
    }
    config = tmp_path / "sample.json"
    config.write_text(json.dumps(request))
    sample = tmp_path / "sample"
    run_cli(monkeypatch, "sample", config, sample)

    archive = sample / "observations.json"
    saved = json.loads(archive.read_text())
    assert saved["observations"] == [[4], [3], [4]]
    assert saved["provenance"]["config"] == request
    assert saved["provenance"]["source"]["version"] == "2"

    render_config = tmp_path / "render.toml"
    render_config.write_text('[renderer]\nname = "cli_render_fixture"\n')
    rendered = tmp_path / "render"
    run_cli(
        monkeypatch,
        "render",
        render_config,
        rendered,
        "--observations",
        str(archive),
    )
    assert (
        json.loads((rendered / "rendered.json").read_text())
        == saved["observations"]
    )
    assert json.loads((rendered / "observations.json").read_text()) == {
        "observations": saved["observations"],
        "provenance": {"observations": str(archive.resolve())},
    }
    assert json.loads(archive.read_text()) == saved


def test_render_exports_verified_artifact_records_and_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TensorArtifact(PreparedDomain):
        def prepare(self, preparation: dict) -> Iterable[bytes]:
            for index in range(preparation["length"]):
                data = BytesIO()
                torch.save({"index": torch.tensor(index)}, data)
                yield data.getvalue()

    artifact = TensorArtifact(tmp_path / "cache", {"length": 2})
    config = tmp_path / "render.json"
    config.write_text("{}")
    output = tmp_path / "render"
    run_cli(
        monkeypatch, "render", config, output, "--artifact", str(artifact.path)
    )

    assert json.loads((output / "observations.json").read_text()) == {
        "observations": [{"index": 0}, {"index": 1}],
        "provenance": {
            "artifact": str(artifact.path.resolve()),
            "digest": artifact.digest,
        },
    }

    (artifact.path / "00000001.bin").write_bytes(b"corrupt record")
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="resource digest mismatch"):
        run_cli(
            monkeypatch,
            "render",
            config,
            rejected,
            "--artifact",
            str(artifact.path),
        )
    assert not (rejected / "observations.json").exists()
