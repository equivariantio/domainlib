"""Domain previews read configuration and class metadata without generation."""

import json
from io import StringIO
from copy import deepcopy
from datetime import date

import pytest
from rich.console import Console

from domainlib.source import SourceDescription
from domainlib.preview import preview, print_preview
from domainlib.__main__ import main, create_parser
from domainlib.renderer import Renderer
from domainlib.renderers import renderer_map
from domainlib.environment import Environment
from domainlib.environments import environment_map
from domainlib.utils.config import field_values
from domainlib.console.preview import write_preview


class PreviewEnvironment(Environment):
    description = SourceDescription(
        "preview", "1", ("seed",), ("value",), stochastic=True
    )

    def __init__(self, **kwargs):
        raise AssertionError("Preview constructed an environment")


class PreviewRenderer(Renderer):
    def __init__(self, **kwargs):
        raise AssertionError("Preview constructed a renderer")

    def render(self, observations, output):
        raise AssertionError("Preview generated artifacts")


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setitem(environment_map, "preview_env", PreviewEnvironment)
    monkeypatch.setitem(renderer_map, "preview_renderer", PreviewRenderer)
    return {
        "environment": {"name": "preview_env", "kwargs": {"draws": 8}},
        "renderer": {"name": "preview_renderer"},
        "requests": [
            {"seed": 7, "draws": 2, "regime": "first"},
            {"seed": 7, "draws": 5, "regime": "second"},
            {"seed": 9, "draws": 2, "regime": "first"},
        ],
    }


def test_preview_summarizes_requests_and_declared_metadata(config):
    original = deepcopy(config)
    result = preview(config)
    assert result["counts"] == {"requests": 3, "seeds": 2}
    assert result["source"] == "observations"
    assert result["request_fields"] == {
        "seed": [7, 9],
        "draws": [2, 5],
        "regime": ["first", "second"],
    }
    assert result["environment"]["kwargs"] == {"draws": 8}
    assert result["environment"]["description"]["inputs"] == ["seed"]
    assert result["environment"]["description"]["stochastic"] is True
    assert result["renderer"]["kwargs"] == {}
    assert config == original
    result["requests"][0]["seed"] = 1
    assert config == original


def test_preview_supports_scalar_requests_and_normalizes_dates(config):
    config["requests"] = [1, "query", [1, 2], {"time": date(2026, 1, 1)}]
    result = preview(config)
    assert result["counts"] == {"requests": 4, "seeds": 0}
    assert result["request_fields"] == {"time": ["2026-01-01"]}
    assert result["requests"][-1]["time"] == "2026-01-01"
    assert isinstance(config["requests"][-1]["time"], date)


def test_preview_handles_instance_metadata_and_missing_requests(monkeypatch):
    class InstanceMetadata(Environment):
        @property
        def description(self):
            raise AssertionError("Preview accessed instance metadata")

    monkeypatch.setitem(environment_map, "instance_metadata", InstanceMetadata)
    result = preview({"environment": {"name": "instance_metadata"}})
    assert result["environment"]["description"] is None
    assert result["counts"] == {"requests": 0, "seeds": 0}
    assert result["renderer"] is None


def test_preview_supports_render_only_config(config):
    result = preview({"renderer": config["renderer"]})
    assert result["environment"] is None
    assert result["renderer"]["name"] == "preview_renderer"
    assert result["counts"]["requests"] == 0
    stream = StringIO()
    print_preview(result, details=True, console=Console(file=stream))
    assert "preview_renderer" in stream.getvalue()


@pytest.mark.parametrize("extension", ["json", "toml"])
def test_preview_cli_needs_no_output_and_prints_json(
    config, tmp_path, monkeypatch, capsys, extension
):
    path = tmp_path / f"domain.{extension}"
    text = json.dumps(config)
    if extension == "toml":
        text = (
            '[environment]\nname = "preview_env"\n'
            '[[requests]]\nseed = 7\nregime = "first"\n'
        )
    path.write_text(text)
    original = path.read_bytes()
    monkeypatch.setattr(
        "sys.argv",
        [
            "domainlib",
            "preview",
            "--config",
            str(path),
            "--format",
            "json",
        ],
    )
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["config_file"] == str(path.resolve())
    assert result["counts"]["requests"] == (3 if extension == "json" else 1)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_preview_details_respect_terminal_width(config):
    result = preview(config)
    for width in (20, 40, 100):
        stream = StringIO()
        print_preview(
            result, details=True, console=Console(file=stream, width=width)
        )
        text = stream.getvalue()
        assert all(len(line) <= width for line in text.splitlines())
        assert "preview" in text
    assert "Request 2" in text and "draws" in text


@pytest.mark.parametrize(
    "override",
    [
        {"requests": {}},
        {"source": ""},
        {"environment": {"name": "preview_env", "kwargs": []}},
        {"renderer": {"name": "preview_renderer", "kwargs": []}},
        {"unrecognized": {}},
    ],
)
def test_preview_rejects_invalid_domain_settings(config, override):
    with pytest.raises(ValueError):
        preview({**config, **override})


def test_shared_field_values_keep_numeric_and_boolean_values_distinct():
    result = field_values([{"choice": 1}, {"choice": True}, {"choice": 1}])
    assert json.dumps(result["choice"]) == "[1, true]"


def test_json_preview_bypasses_table_rendering(config, capsys):
    def render(*args, **kwargs):
        raise AssertionError("JSON output entered table rendering")

    write_preview(preview(config), render, output_format="json")
    assert json.loads(capsys.readouterr().out)["counts"]["requests"] == 3
    args = create_parser().parse_args(["preview", "--config", "domain.toml"])
    assert args.output is None
